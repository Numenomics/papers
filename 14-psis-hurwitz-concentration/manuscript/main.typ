#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling",
  subtitle: "Exact Order-Statistic Moments, Two-Sided Tail Bounds, and Non-Regressing Debiasing",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Pareto-Smoothed Importance Sampling (PSIS) stabilizes heavy-tailed weights in Bayesian computation, yet its finite-sample moments, concentration, clipping behavior, and debiasing tradeoffs remain open. We develop a finite-sample theory for uncapped and sample-maximum-clipped Pareto oracle PSIS and derive Regime-Gated Hurwitz-Zeta Debiased PSIS (Gated HZ-PSIS). For power-tail weights ($k in (0, 1)$), an order-statistic identity and Euler-Maclaurin expansion give an $M$-invariant midpoint bias $a (2^k - 1) zeta(k) S^(-(1 - k)) < 0$ and Beta-integrated variance $Theta(S^(2k - 2) M^(1 - 2k))$ for $k > 1 / 2$, while sample-maximum clipping adds $Theta(S^(2k - 2))$ Fréchet variance that keeps the squared-bias share strictly below $1$. We sharpen the near-pole bias frontier, prove two-sided finite-sample concentration around $g(u_0)$, and specialize the GPD-MLE second-order bias law to Hall's class. Against PSIS and Truncated IS (TIS) on Monte Carlo and Bayesian benchmarks, Gated HZ-PSIS eliminates light-tail ($k <= 0.60$) and sign-changing regressions while preserving $1.16 times$ to $1.42 times$ heavy-tail gains and $1.24 times$ on High-Leverage Eight Schools LOO (where TIS degrades twofold). Finally, a negative diagnostic result shows that a composite second-order $khat$ heuristic does not beat re-thresholded $khat_"std"$.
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

Importance sampling (IS) estimates normalizing constants $Z = integral ptilde(theta) dif theta$ and posterior expectations $mu = EE_p [h(theta)]$ from draws $theta_1, dots, theta_S tilde.op g$ weighted by $W_s = ptilde(theta_s) / g(theta_s)$ @geweke1989bayesian @tokdar2010importance @owen2013monte. In Bayesian computation, IS underpins leave-one-out cross-validation (LOO-CV) @gelfand1992model @vehtari2017practical @magnusson2019bayesian, variational inference (VI) assessment and polishing @yao2018yes @dhaka2021challenges, importance-weighted autoencoders @burda2016importance, and sequential Monte Carlo @kong1994sequential @chopin2020introduction. When the proposal $g$ has thinner tails than the target $p$, the weight distribution develops a regularly varying right tail $overline(F)(w) = PP(W > w) = L(w) w^(-1 / k)$ with tail index $k > 0$. For $k > 1 / 2$ (and depending on $L$ at $k = 1 / 2$), weight variance diverges, the classical CLT fails, and raw IS suffers single-draw spikes @nagaev1979large @peruggia1997variability @epifani2008case @koopman2009testing.

Pareto-Smoothed Importance Sampling (PSIS) @vehtari2024psis stabilizes heavy-tailed weights by fitting a Generalized Pareto Distribution (GPD) @pickands1975statistical @balkema1974residual to the $M = min(floor(S / 5), floor(3 sqrt(S)))$ largest exceedances via empirical Bayes @zhang2009new, replacing those $M$ upper order statistics with deterministic GPD midpoint quantiles at $p_j = (j - 1 / 2) / M$, and clipping smoothed weights at $W_((S))$. Deployed across Stan @carpenter2017stan, ArviZ @kumar2019arviz, and _loo_ @vehtari2017practical alongside diagnostics such as rank-normalized split-$Rhat$ @vehtari2021rank, PSIS reports the fitted shape $khat$ as a reliability diagnostic. Vehtari et al. @vehtari2024psis proved asymptotic consistency for $k < 1$, derived $S^(k - 1)$ bias scaling from a truncated-Pareto approximation (Section 3.2.3), and calibrated $k^*(S) = min(1 - 1 / log_10 S, 0.7)$. Meanwhile, non-asymptotic IS theory @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance characterized sample-size requirements for *unsmoothed* IS, leaving exact finite-sample moments, concentration, clipping laws, and debiasing tradeoffs of Pareto smoothing open.

This paper separates uncapped Pareto oracle PSIS, sample-maximum-clipped PSIS, fitted uncapped midpoint PSIS, and Hurwitz-debiased variants, making four contributions:

1. _Exact Hurwitz-zeta bias law and $M$-cancellation (Theorem 1, Proposition 1)._ Using $P = (W_((S - M)) / a)^(-1 / k) tilde.op op("Beta")(M + 1, S - M)$ and Euler-Maclaurin summation @apostol1976introduction @olver2010nist, we show that midpoint PSIS incurs an $M$-invariant negative bias $a (2^k - 1) zeta(k) S^(-(1 - k))$, eliminated by the unique Hurwitz zero $delta^*(k)$ (and zeroed exactly at finite $M$ by $delta_M^*(k)$).
2. _Beta-integrated variance and Fréchet clipping law (Theorem 2, Remark 1)._ We derive exact uncapped oracle variance $Theta(S^(2k - 2) M^(1 - 2k))$ ($k > 1 / 2$), showing $op("Bias")^2 / op("MSE") -> 1$, whereas sample-maximum clipping adds $Theta(S^(2k - 2))$ Fréchet variance that keeps the clipped squared-bias share strictly below $1$.
3. _Near-pole bias frontier and two-sided concentration (Theorem 3)._ We sharpen the near-pole relative-bias frontier and prove non-asymptotic two-sided concentration around $g(u_0)$ with $O(t^(-(M + 1) / k))$ upper decay and exact lower support floor $g(1)$.
4. _Second-order GPD-MLE bias, Regime-Gated HZ-PSIS, and negative diagnostic result (Theorem 4, Algorithm 1)._ We specialize the GPD-MLE bias law @drees2004maximum to Hall's class, introduce SE-calibrated smooth-gated Hurwitz debiasing (Algorithm 1), benchmark against PSIS and Ionides TIS @ionides2008truncated on Monte Carlo, Eight Schools LOO @rubin1981estimation, and Bayesian polishing @gelman2007data, and show that a composite second-order $khat$ heuristic does not beat re-thresholded $khat_"std"$.

= Related Work

*Importance sampling concentration and weight modification.* Classical IS diagnostics rely on effective sample size $ESS = (sum W_s)^2 / sum W_s^2$ @kong1994sequential @martino2017effective, which misleads under infinite weight variance @elvira2022rethinking. Non-asymptotic raw-IS analyses connect sample size to $KL(p || g)$ and $chi^2$ divergence @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance. Defensive mixtures @hesterberg1995weighted @owen2000safe and adaptive proposals @bugallo2017adaptive @paananen2021implicitly prevent heavy tails by modifying $g$; when $g$ is fixed, weight modification is needed. Ionides @ionides2008truncated analyzed truncated IS (TIS), clipping weights above a threshold to trade negative bias for finite variance; Koopman et al. @koopman2009testing, Peruggia @peruggia1997variability, and Epifani et al. @epifani2008case studied tail-index testing and case-deletion tails; and Vehtari et al. @vehtari2017practical @vehtari2024psis replaced hard clipping with GPD tail smoothing.

*Extreme value theory and second-order regular variation.* Peaks-over-threshold modeling rests on Pickands-Balkema-de Haan @balkema1974residual @pickands1975statistical and regular variation @bingham1987regular @embrechts1997modelling, with GPD fitting via probability-weighted moments @hosking1987parameter, MLE @smith1987estimating @davison1990models @grimshaw1993computing @drees2004maximum, and empirical Bayes @zhang2009new. Hill @hill1975simple, Hall @hall1982simple, and de Haan and Stadtmuller @dehaan1996generalized formalized second-order regular variation governing finite-sample tail-index bias, motivating second-order and reduced-bias estimators @fragaalves2003new @peng1998asymptotically @caeiro2005direct @dehaan2006extreme @gomes2015extreme. We apply the normalized-excess GPD-MLE asymptotics of Drees, Ferreira, and de Haan @drees2004maximum directly to Bayesian ratio families.

= Estimator Taxonomy and Exact Hurwitz-Zeta Bias Law

Let $W_1, dots, W_S tilde.op^"i.i.d." F$ be positive weights with survival function $overline(F)(w) = PP(W > w)$, finite mean $Z = EE[W] < infinity$, and order statistics $W_((1)) <= dots <= W_((S))$. Fix tail length $M in {1, dots, S - 1}$ with $p_0 = M / S$, threshold $u = W_((S - M))$, lower sum $B_(S, M) = S^(-1) sum_(i=1)^(S - M) W_((i))$, and exceedances $X_j = W_((S - M + j)) - u >= 0$. For offset $delta in (0, 1)$, define
$
  p_j(delta) = (j - delta) / M, quad 1 - p_j(delta) = (M - j + delta) / M, quad j = 1, dots, M.
$ <eq:plotting-pos>
We distinguish five estimators:
1. *Uncapped Pareto Oracle PSIS*, $Zhat_"PSIS"^"oracle"(delta)$: on exact $"Pareto"(a, k)$ weights ($overline(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, $k in (0, 1)$, $Z = a / (1 - k)$), replaces the top $M$ weights by $tilde(W)_((S - M + j)) = u (1 - p_j(delta))^(-k)$ with no cap:
   $
     Zhat_"PSIS"^"oracle"(delta) = B_(S, M) + M / S Q_M(k; delta) u, quad Q_M(k; delta) := 1 / M sum_(m=0)^(M - 1) ((m + delta) / M)^(-k).
   $ <eq:oracle-psis>
2. *Sample-Maximum-Clipped PSIS*, $Zhat_"PSIS"^"cap"(delta)$: caps smoothed weights at $W_((S))$, separating the *clipped oracle* $Zhat_"PSIS"^"oracle, cap"(1 / 2)$ from *standard fitted Vehtari PSIS* $Zhat_"PSIS"^"cap"(1 / 2)$ (Zhang-Stephens fit with WIP shrinkage).
3. *Fitted Uncapped Midpoint PSIS*, $Zhat_"PSIS"^"uncap"(1 / 2)$: identical Zhang-Stephens fit at $delta = 1 / 2$ without the upper cap.
4. *Hurwitz-Zeta Debiased PSIS (HZ-PSIS Offset)*: replaces $delta = 1 / 2$ with the SE-regularized offset $delta_"reg"(khat, M)$ (Algorithm 1), evaluated uncapped and capped; we also include *HZ-PSIS (Analytic)* and the scalar *Direct GPD Mean* baseline (Appendix B).

Recall that $zeta(s, a) = sum_(n=0)^infinity (n + a)^(-s)$ admits meromorphic continuation to $bb(C) without {1}$ with a simple pole of residue $1$ at $s = 1$, and satisfies $zeta(s, 1 / 2) = (2^s - 1) zeta(s) < 0$ for $s in (0, 1)$ @apostol1976introduction @olver2010nist.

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

_Proof sketch._ Conditional on $u = W_((S - M))$, the $M$ upper order statistics have mean $u / (1 - k)$, giving @eq:exact-bias-id directly via $P = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$. Applying Euler-Maclaurin to $sum_(m=0)^(M-1) (m + delta)^(-k) = zeta(k, delta) - zeta(k, M + delta)$ yields @eq:em-expansion, and Stirling's expansion of the gamma ratio cancels $M$ identically at $delta = 1 / 2$ (full proof in Appendix A). Geometrically, the midpoint rule evaluates the largest quantile at unconditional probability $p_0 / (2 M) = 1 / (2 S)$, explaining why $M$ drops out. Note that Theorem 1 requires an exact $"Pareto"(a, k)$ tail rather than merely $L(w) -> c$: on a shifted Pareto $W = b + Y$, oracle replacement $u Q_M$ adds bias $b (M / S)(Q_M - 1)$, which exceeds $S^(k - 1)$ whenever $M = S^gamma$ with $k < gamma < 1$.

#proposition(title: "Unique Hurwitz-Zeta Zero and Exact Oracle Debiasing")[
  For every $k in (0, 1)$, the map $delta mapsto zeta(k, delta)$ is strictly decreasing on $(0, 1)$ with $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$ and $zeta(k, 1 / 2) < 0$. Consequently, on $"Pareto"(a, k)$ weights:
  1. There exists a unique asymptotic zero $delta^*(k) in (0, 1 / 2)$ solving $zeta(k, delta^*(k)) = 0$, satisfying $lim_(k arrow.b 0) delta^*(k) = 1 / 2$ and $lim_(k arrow.t 1) delta^*(k) / (1 - k) = 1$.
  2. Setting $delta = delta^*(k)$ cancels the $M^(k - 1)$ term in @eq:em-expansion, reducing uncapped oracle bias from $Theta(S^(-(1 - k)))$ to the nonzero remainder
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(delta^*(k))) = a (delta^*(k) - 1 / 2) S^(-(1 - k)) M^(-k) (1 + O(M^(-1))) quad ("for fixed " k).
     $ <eq:hz-zero-bias>
     Under $M = 3 sqrt(S)$, this remainder decays as $O(S^(-(1 - k / 2)))$, faster than the $Theta(S^(-(3 / 4 - k / 2)))$ uncapped oracle SD of Theorem 2 by $S^(-1 / 4)$ for every $k in (1 / 2, 1)$ (and $o(S^(-1 / 2))$ for $k <= 1 / 2$).
  3. For every finite $M >= 1$, there exists a unique finite-$M$ root $delta_M^*(k) in (0, 1 / 2)$ solving $Q_M(k; delta_M^*(k)) = (1 - k)^(-1)$, satisfying $delta_M^*(k) = delta^*(k) + O(M^(-k))$ and achieving $op("Bias")(Zhat_"PSIS"^"oracle"(delta_M^*(k))) = 0$.
]

_Proof sketch._ Strict monotonicity follows from $partial_delta zeta(k, delta) = -k zeta(k + 1, delta) < 0$, and the endpoint limits follow from $zeta(0, delta) = 1 / 2 - delta$ and the pole expansion at $k = 1$ (full proof in Appendix A).

= Exact Beta-Integrated Variance, Clipping Law, and Tail-Length Tradeoff

We now establish exact finite-sample uncapped oracle variance, contrast it with sample-maximum clipping via a Fréchet clipping law, and delimit Hall's tail-length tradeoff.

#theorem(title: "Exact Oracle Variance, Sample-Maximum Clipping Variance, and Bias Dominance")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $1 <= M < S$, $n = S - M - 1$, and $P = u^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$. Let $mu_<(u) = EE[W | W < u] = (1 - P^(1 - k)) / ((1 - k)(1 - P))$, $v(u) = Var(W | W < u)$, and $g(u) = (n mu_<(u) + (1 + M Q_M(k; delta)) u) / S$. Then:
  1. *(Exact Finite-Sample Uncapped Oracle Variance)* For every finite $S >= 2$ and $1 <= M < S$,
     $
       Var(Zhat_"PSIS"^"oracle"(delta)) = n / S^2 EE[v(u)] + Var(g(u)),
     $ <eq:oracle-var-exact>
     integrated over $P tilde.op op("Beta")(M + 1, S - M)$. As $M -> infinity$ with $M = c_M S^gamma$ ($0 < gamma < 1$),
     $
       Var(Zhat_"PSIS"^"oracle"(delta)) tilde.op cases(
         k^2 / ((1 - k)^2 (1 - 2k)) S^(-1) & "if " k in (0, 1 / 2),
         (log(S / M)) / S & "if " k = 1 / 2,
         ( 1 / (2k - 1) + 1 / (1 - k)^2 ) S^(2k - 2) M^(1 - 2k) & "if " k in (1 / 2, 1),
       )
     $ <eq:oracle-var-asym>
     with relative correction $O(M^(-(1 - k)))$ for $k in (1 / 2, 1)$ (slow near $k = 1$: exact/asymptotic is 0.32, 0.45, 0.55 at $k = 0.90$, $S = 10^4, 10^6, 10^8$).
  2. *(Uncapped Plug-In Fisher Contraction and Bias Dominance)* For a scale-equivariant fit $(khat, hat(sigma))$ on an exact Pareto tail, let $H = M^(-1) sum_(j=1)^M tilde(W)_((S - M + j)) / u$. Whenever $EE[H^2] < infinity$,
     $
       Var(Zhat_"PSIS"^"fit") = n / S^2 EE[v(u)] + p_0^2 EE[u^2] Var(H) + Var(g(u) + p_0 u (EE[H] - Q_M)).
     $ <eq:exact-fitted-var>
     Linearizing the integrated-mean functional $u + hat(sigma) / (1 - khat)$ via the GPD MLE Fisher covariance yields the asymptotic plug-in variance
     $
       V_"plug" = (k^2 (1 + k) (1 - k + 2 k^2)) / (1 - k)^4 S^(2k - 2) M^(1 - 2k), quad k in (1 / 2, 1),
     $ <eq:v-plug>
     sharing the $S^(2k - 2) M^(1 - 2k)$ scaling of @eq:oracle-var-asym (for midpoint PSIS, @eq:v-plug applies only once $M^(1 - k) >> log M$). Under $M = 3 sqrt(S)$, uncapped oracle SD decays as $Theta(S^(-(3 / 4 - k / 2)))$ for $k in (1 / 2, 1)$, so uncapped oracle midpoint PSIS is asymptotically bias-dominated: $op("Bias")^2 / op("MSE") -> 1$.
  3. *(Sample-Maximum Clipping Variance Law)* For clipped oracle PSIS $Zhat_"PSIS"^"oracle, cap"(1 / 2) = Zhat_"PSIS"^"oracle"(1 / 2) - L_(S, M)$, write $Y_M := W_((S)) / (u M^k) arrow.r^d Y tilde.op op("Fréchet")(1 / k)$ conditional on $u$, and define
     $
       Phi_k(y) := sum_(m=0)^infinity ((m + 1 / 2)^(-k) - y)_+.
     $ <eq:clip-phi>
     Then $0 < EE[Phi_k(Y)], Var(Phi_k(Y)) < infinity$, and as $M, S / M -> infinity$: for every $k in (0, 1)$,
     $
       op("Bias")(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = ( (2^k - 1) zeta(k) - EE[Phi_k(Y)] ) S^(k - 1) (1 + o(1)),
     $
     and for every $k in (1 / 2, 1)$,
     $
       Var(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = Var(Phi_k(Y)) S^(2k - 2) (1 + o(1))
     $ <eq:clipped-var-law>
     (while body variance remains leading for $k <= 1 / 2$). Thus clipping inflates variance by $M^(2k - 1) -> infinity$ for $k in (1 / 2, 1)$, keeping $op("Bias")^2 / op("MSE")$ strictly below $1$:
     $
       F_"cap"(k) = ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 ) / ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 + Var(Phi_k(Y)) ) < 1.
     $ <eq:clipped-share-limit>
]

_Proof sketch._ Parts 1 and 2 follow from the Law of Total Variance conditioning on $u = P^(-k)$, noting that the $n$ unordered lower draws are i.i.d. truncated Pareto and independent of scale-equivariant exceedances. Part 3 writes $L_(S, M) = (u M^k / S) Phi_(k, M)(Y_M)$ and applies uniform integrability of $Phi_(k, M)(Y_M)^2$ under the exponential bound $PP(T_M > x | u) <= e^(-x)$ (full proof in Appendix A). Evaluating @eq:clip-phi numerically via $Y = E^(-k)$ gives $F_"cap"(k) = 0.902, 0.945, 0.976, 0.987, 0.994$ at $k = 0.60, 0.70, 0.80, 0.85, 0.90$.

*Remark 1 (Hall's Optimal Tail-Length Order).* On a shifted Pareto $W = a + Y$ ($rho = k$), free-scale GPD fitting absorbs $a$ identically with zero excess-GPD bias. On the non-degenerate Hall subclass @hall1982simple @dehaan1996generalized,
$
  overline(F)(w) = c w^(-1 / k) (1 + d w^(-rho / k) + o(w^(-rho / k))), quad k in (1 / 2, 1), quad rho > 0, quad rho != k, quad d != 0,
$ <eq:hall-class>
equating squared excess-mean misspecification bias $Theta((M / S)^(2(1 - k + rho)))$ to variance $Theta(S^(2k - 2) M^(1 - 2k))$ cancels $k$ and recovers Hall's order $M_"opt"(S) asymp S^((2 rho) / (1 + 2 rho))$, yielding RMSE $Theta(S^(-(1 - k + rho) / (1 + 2 rho)))$ (exponent gain $rho (2k - 1) / (1 + 2 rho) > 0$ over $S^(-(1 - k))$).

= Oracle Bias Frontier and Two-Sided Non-Asymptotic Concentration

Theorem 3 sharpens the truncated-Pareto scaling of Vehtari et al. (@vehtari2024psis, Section 3.2.3) into the near-pole Hurwitz-zeta expansion and establishes two-sided finite-sample concentration around $g(u_0)$.

#theorem(title: "Uniform Near-Pole Oracle Bias Frontier and Two-Sided Concentration")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $Z = (1 - k)^(-1)$, and $M = c_M S^gamma$ ($0 < gamma < 1$).
  1. *(Near-Pole Oracle Relative-Bias Frontier)* Put $h = 1 - k$. As $h arrow.b 0$,
     $
       h (2^(1 - h) - 1) zeta(1 - h) = -1 + (2 log 2 + gamma_E) h + O(h^2),
     $ <eq:pole-expansion>
     where $gamma_E approx 0.5772$. Assuming existence and uniqueness of $k^*(S; epsilon) = 1 - h^*(S; epsilon)$ solving $|op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))| / Z = epsilon$, for any compact range of $epsilon in (0, 1)$ and $c_M > 0$ it satisfies uniformly as $S -> infinity$:
     $
       h^*(S; epsilon) = (log(1 / epsilon)) / (log S + 2 log 2 + gamma_E) + O((log S)^(-3)) = (log_10(1 / epsilon)) / (log_10 S) + O((log S)^(-2)).
     $ <eq:kstar-derivation>
     At $epsilon = 0.10$, the leading term $1 - 1 / log_10 S$ matches the uncapped formula of Vehtari et al. @vehtari2024psis (capped at $0.7$ in practice). Neither this oracle frontier nor a fitted RMSE crossing is a risk guarantee conditional on observed $khat$.
  2. *(Non-Asymptotic Two-Sided Concentration around $g(u_0)$)* Write $g(u) = EE[Zhat_"PSIS"^"oracle"(delta) | u]$, $u_0 = (S / M)^k$, $p_0 = M / S$, $p_1 = (M + 1) / S$, and $D_"KL"(q || p) = q log(q / p) + (1 - q) log((1 - q) / (1 - p))$.
     - *(Upper Tail)* For any $t > 0$ and $theta in (0, 1)$, let $u^* > u_0$ solve $g(u^*) - g(u_0) = theta t$, with $p^* = (u^*)^(-1 / k) < p_0 < p_1$. Then
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= exp(-S D_"KL"(p_1 || p^*)) + exp( - (S^2 (1 - theta)^2 t^2) / (2 n v(u^*) + (2 / 3) S (u^* - 1) (1 - theta) t) ).
       $ <eq:psis-concentration>
       Moreover, the deterministic order-statistic sandwich
       $
         n / S + (1 + M Q_M) / S u <= Zhat_"PSIS"^"oracle"(delta) <= (S - M + M Q_M) / S u
       $ <eq:order-sandwich>
       yields the extreme upper-tail bound
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= PP(op("Bin")(S, u_"sand"^(-1 / k)) >= M + 1) <= binom(S, M + 1) u_"sand"^(-(M + 1) / k) = O(t^(-(M + 1) / k)),
       $ <eq:extreme-sandwich>
       where $u_"sand" = S (g(u_0) + t) / (S - M + M Q_M)$.
     - *(Lower Tail)* Deterministically $Zhat_"PSIS"^"oracle"(delta) >= g(1) = (S - M + M Q_M) / S$, so $PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) < -t) = 0$ for all $t >= g(u_0) - g(1)$. For $0 < t < g(u_0) - g(1)$, any $theta in (0, 1)$, and any $u_"hi" > u_0$ ($p_"hi" = u_"hi"^(-1 / k) < p_0$), let $u_* in (1, u_0)$ solve $g(u_0) - g(u_*) = theta t$, with $p_* = u_*^(-1 / k) in (p_0, 1)$. Then
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) < -t) <= exp(-S D_"KL"(p_0 || p_*)) + exp(-S D_"KL"(p_1 || p_"hi")) + exp( - (S^2 (1 - theta)^2 t^2) / (2 n v(u_"hi") + (2 / 3) S (mu_<(u_"hi") - 1) (1 - theta) t) ),
       $ <eq:psis-lower-concentration>
       and @eq:order-sandwich yields the lower order-statistic bound $PP(op("Bin")(S, u_"sand,lo"^(-1 / k)) <= M)$ for $u_"sand,lo" := (S(g(u_0) - t) - n) / (1 + M Q_M) in (1, u_0)$.
     - *(Two-Sided Moderate-Deviation Decay)* Setting $u_"hi" = u^*$ avoids double-counting $\{u > u^*\}$, giving $PP(|Zhat_"PSIS"^"oracle"(delta) - g(u_0)| > t) <= 4 exp(-c t^2 / V_"oracle")$ when $t / sqrt(V_"oracle") -> infinity$ and $t = o(p_0 u_0)$. In contrast, raw IS on $k in (1 / 2, 1)$ obeys Nagaev's big-jump tail $PP(Zhat_"IS" - Z > t) tilde.op S^(1 - 1 / k) t^(-1 / k)$ @nagaev1979large.
]

_Proof sketch._ Part 1 multiplies the Laurent expansion $zeta(1 - h) = -h^(-1) + gamma_E + O(h)$ by $2^(1 - h) - 1$ and inverts the uniform relative-bias identity. Part 2 splits $Zhat - g(u_0)$ into the threshold fluctuation $g(u) - g(u_0)$ (bounded via exact Binomial rank-$(M + 1)$ Sanov-Chernoff bounds) and the conditional lower sum $B_(S, M) - EE[B_(S, M) | u]$ (bounded via conditional Bernstein inequalities using monotonicity of $v(u)$ and $mu_<(u)$ and one-sided upper-boundedness $mu_<(u) - Y_i <= mu_<(u_"hi") - 1$; full proof in Appendix A).

Theorems 1 through 3 partition $k in (0, 1)$ into three regimes: (I) *Sub-critical CLT* ($0 < k < 1 / 2$, both raw IS and PSIS $O(S^(-1 / 2))$), (II) *PSIS variance-stabilized* ($1 / 2 <= k < k^*(S)$, finite oracle MSE and two-sided sub-Gaussian concentration around $g(u_0)$ while raw IS has infinite MSE), and (III) *Bias-threshold* ($k^*(S) <= k < 1$, midpoint bias exceeds $epsilon Z$).

= Second-Order Bias of $khat$ and Debiased Algorithms

We next specialize the normalized-excess GPD-MLE bias theorem of Drees, Ferreira, and de Haan @drees2004maximum to Hall's class and present Regime-Gated HZ-PSIS.

#theorem(title: "Second-Order Bias of GPD Maximum Likelihood (Specialization to Hall's Class)")[
  Let $U(t) = F^(-1)(1 - 1 / t)$ satisfy Hall's second-order quantile condition @hall1982simple @dehaan1996generalized
  $
    U(t) = c_0 t^k (1 + A(t) / rho + o(|A(t)|)), quad A(t) = plus.minus b t^(-rho) quad (b > 0), quad k > 0, quad rho > 0,
  $ <eq:u-hall>
  with scale normalization $a(t) = c_0 k t^k$. Let $khat_"MLE"$ be the regular local GPD-MLE root (@drees2004maximum, Theorem 2.1; @dehaan2006extreme, Theorem 3.4.2) fitted with free scale to the top $M$ exceedances above $u = W_((S - M))$ as $M -> infinity$, $M / S -> 0$, and $sqrt(M) A(S / M) -> lambda in RR$. Then:
  1. *(Normalized-Excess Asymptotic Bias)* Specializing @drees2004maximum with $rho' = -rho$ and $Psi(x) = (x^(rho - k) - 1) / (k rho)$ ($rho != k$),
     $
       sqrt(M)(khat_"MLE" - k) arrow.r^d Normal( -lambda (k - rho) / k dot (1 + k) / ((1 + rho)(1 + k + rho)), (1 + k)^2 ).
     $ <eq:gpd-2nd-bias>
     When $A(t) > 0$, $khat_"MLE"$ is asymptotically biased downward if $k > rho$ and upward if $rho > k$; for shifted Pareto ($rho = k$), subtracting $u$ eliminates the shift sample-by-sample, giving zero asymptotic bias. (@eq:gpd-2nd-bias is a weak-convergence limit for GPD-MLE and does not directly expand $EE[khat]$ for Zhang-Stephens with WIP shrinkage.)
  2. *(Asymptotic Tail Structure of Canonical Ratio Families)*
     - *Student-$t$ ratio* ($g = t_n$, $p = t_m$, $m = n(1 - k)$): satisfies @eq:u-hall with $rho = 2 / n$ and $A(t) > 0$, giving negative asymptotic bias whenever $k > 2 / n$.
     - *Shifted and scale-mismatched Gaussian ratio* ($g = Normal(0, 1)$, $p = Normal(mu_p, (1 - k)^(-1))$, $b = mu_p (1 - k)$): carries slowly varying factors outside Hall's class, with local reciprocal hazard slope ($L = log w -> infinity$)
       $
         k_"eff"(w) := -(dif log w) / (dif log overline(F)(w)) = k + (|b| k) / sqrt(2 k L) + (b^2 - k^2) / (2 L) + O(L^(-3 / 2)),
       $ <eq:gauss-keff>
       consistent heuristically with finite-threshold upward bias at $k = 0.50$ transitioning to downward bias at $k in [0.70, 0.80]$ as $|b| = |mu_p|(1 - k)$ shrinks and $-k^2 / (2 L)$ plus WIP shrinkage pull downward.
]

_Proof sketch._ Part 1 substitutes $Psi(x) = (x^(rho - k) - 1) / (k rho)$ into the GPD-MLE shape projection of @drees2004maximum (eq. 10) and handles $rho = k$ by coupling exceedances to exact Pareto. Part 2 expands the Student-$t$ quantile and Gaussian Mills ratio (full proof in Appendix A). Under Vehtari's $M asymp sqrt(S)$, Student-$t$ with $n = 10$ ($rho = 0.2$) has $sqrt(M) A(S / M) asymp S^(0.15) -> infinity$, outside Theorem 4's finite-$lambda$ regime; our Student-$t$ experiments are therefore finite-threshold observations rather than quantitative checks of @eq:gpd-2nd-bias.

== Practical Corollary: Regime-Gated HZ-PSIS (Algorithm 1)

Theorems 1 and 2 show that Hurwitz debiasing helps in heavy tails ($k >= 0.75$) where squared midpoint bias dominates variance, whereas in light/moderate tails ($k <= 0.60$) uncapping or shifting $delta < 1 / 2$ inflates variance. *Regime-Gated HZ-PSIS* (Algorithm 1) combines scale-normalized Zhang-Stephens fitting ($tilde(x)_j = x_j / x_M$) with two safeguards: (i) an SE-regularized Hurwitz offset shrinking $delta_"reg"$ toward $1 / 2$ near $k = 1$ via $op("SE")(khat) = (1 + khat) / sqrt(M)$, $op("SNR") = max(1 - khat, 0) / (1.5 op("SE")(khat))$, and $lambda = op("SNR")^2 / (1 + op("SNR")^2)$:
$
  delta_"reg"(khat, M) = (1 - lambda) dot 1 / 2 + lambda dot hat(delta)_"Cheb"(max(0, min(khat, 1 - 0.5 op("SE")(khat)))),
$ <eq:delta-reg>
evaluated at $k_"eval" = min(khat, 0.96)$ (Chebyshev approximation accurate to $7.5 times 10^(-5)$ on $[0, 0.995]$; Appendix B); and (ii) a smoothstep gate on $k_"lcb" = khat - 0.5 op("SE")(khat)$ with $(k_"gate", w_"gate") = (0.68, 0.12)$:
$
  alpha(khat, M) = cases(
    0 & "if " khat <= 0 " or " khat >= 1 " or " k_"lcb" <= k_"gate",
    3 u^2 - 2 u^3 & "with " u = min((k_"lcb" - k_"gate") / w_"gate", 1) " otherwise,"
  )
$ <eq:gate-alpha>
blending capped PSIS and uncapped Hurwitz weights:
$
  tilde(w)_"gated" = (1 - alpha(khat, M)) tilde(w)_"PSIS"^"cap" + alpha(khat, M) tilde(w)_"HZ".
$ <eq:gated-blend>
This convex combination preserves positivity, monotonicity, and scale equivariance, while shifting activation upward automatically at smaller $S$ ($khat approx 0.71$ at $S = 50,000$ vs. $0.76$ at $S = 2,000$). For sign-changing SNIS integrands ($min h < 0 < max h$), Algorithm 1 sets $alpha = 0$ (or applies Vehtari's @vehtari2024psis integrand-specific split). We also compare against Ionides (2008) TIS @ionides2008truncated ($tilde(w)_i = min(w_i, sqrt(S) overline(w))$).

#algorithm(title: "Regime-Gated Hurwitz-Zeta Debiased PSIS (Gated HZ-PSIS)")[
  *Input:* Positive weights $w_1, dots, w_S$; $c_"reg" = 1.5$; $k_"cap" = 0.96$; $(k_"gate", w_"gate") = (0.68, 0.12)$; _signed-integrand_ flag.
  1. Set $M = min(floor(0.2 S), floor(3 sqrt(S)))$. If $S < 5$, $M < 5$, or $x_M <= 0$: return $w$ and $khat = 0$.
  2. Sort stably to obtain $u = w_((S - M))$ and $x_j = w_((S - M + j)) - u$. Fit $(khat, tilde(sigma))$ on $tilde(x)_j = x_j / x_M$ via Zhang-Stephens with WIP shrinkage; set $hat(sigma) = tilde(sigma) x_M$.
  3. Compute capped PSIS tail weights $tilde(w)_((S - M + j))^"cap" = min(u + F_"GPD"^(-1)((j - 0.5) / M; khat, hat(sigma)), w_((S)))$.
  4. Compute $alpha = 0$ if _signed-integrand_, else @eq:gate-alpha. If $alpha = 0$: return $tilde(w)^"cap"$ and $khat$.
  5. Else compute $delta_"reg"$ via @eq:delta-reg, $tilde(w)_((S - M + j))^"HZ" = u + F_"GPD"^(-1)((j - delta_"reg") / M; min(khat, k_"cap"), hat(sigma))$, and blend via @eq:gated-blend. Return $tilde(w)$ in original draw order and $khat$.
]

== Diagnostic Discussion: Why Composite Univariate $khat$ Heuristics Fail

To test whether second-order downward bias in $khat_"std"$ can be corrected from univariate weights alone, we benchmarked a shift-invariant composite diagnostic $khat_"safe"(z) = khat_"GMR" + max(0, 0.5 Delta_"in") + z (1 + max(khat_"GMR", 0)) / sqrt(M)$ (combining a GPD log-spacing moment ratio $khat_"GMR"$ and a nested half-tail shift $Delta_"in"$) against the monotonic Fisher re-thresholding
$
  khat_"Fisher"(z) = khat_"std" + z (1 + max(khat_"std", 0)) / sqrt(M),
$ <eq:k-fisher>
whose level sets $khat_"Fisher"(z) >= 0.7$ trace the exact ROC curve of standard $khat_"std"$. As shown in Section 7.4 and Appendix C, $khat_"safe"$ fails to beat re-thresholded $khat_"std"$ at matched false-alarm rates because shared-sample dependence and inner-tail variance outweigh its bias correction. Moreover, univariate weight tails cannot detect silent high-dimensional tail failures where $khat_"pilot" < 0.60$ masks asymptotic $k_0 approx 0.99$; such settings require score-based diagnostics such as Kernelized Stein Discrepancy.

= Empirical Verification and Bayesian Benchmarks

A 19-test numerical verification suite validating all analytical identities and edge cases is summarized in Appendix B.

== Experiment 1: Exact Oracle Laws, Sample-Maximum Clipping, and $M$-Cancellation

We simulate $"Pareto"(1, k)$ weights across $k in [0.30, 0.90]$ and $S in [100, 200000]$ ($R = 400$ to $2,000$). In @tab:exp1, uncapped oracle bias matches @eq:exact-bias-id to ratios 0.981 to 1.018 for $k in [0.70, 0.90]$, and empirical variance matches Beta-integrated @eq:oracle-var-exact to ratios 0.917 to 1.058 across all $k$. Log-log slopes over $S in [500, 200000]$ confirm the $S^(-(1 - k))$ midpoint-bias rate (0.297, 0.201, 0.150, 0.100 vs. theory 0.30, 0.20, 0.15, 0.10), while plug-in HZ-PSIS steepens the RMSE slope at $k = 0.80, 0.85, 0.90$ from 0.211, 0.154, 0.103 (capped PSIS) to 0.269, 0.226, 0.140.

#figure(
  include "../results/tables/tab1_hurwitz_verification.typ",
  caption: [Exact $"Pareto"(1, k)$ verification of Theorems 1 and 2 across $S in [500, 200000]$. Each cell reports B / V / F for *uncapped oracle PSIS*: empirical-to-exact bias ratio B, empirical-to-exact Beta-integrated variance ratio V, and oracle $op("Bias")^2 / op("MSE")$ F. Rightmost columns compare fitted uncapped midpoint (Fit Uncap F) and fitted max-clipped (Fit Cap F) squared-bias shares.],
) <tab:exp1>

@fig:exp1 verifies both $M$-cancellation and Theorem 2, Part 3. Across a 20-fold sweep of $M in [100, 2000]$ at $S = 10,000$ (@fig:exp1 a; full table in @tab:exp1b, Appendix C), uncapped oracle bias stays flat within 0.955 to 1.016 of @eq:hurwitz-bias-law while SD declines as $M^(1 / 2 - k)$. In @fig:exp1 b, uncapped oracle $op("Bias")^2 / op("MSE")$ climbs toward $1$ (0.978 at $k = 0.80$, 0.998 at $k = 0.90$), whereas max-clipped oracle PSIS stays below the Fréchet limit $F_"cap"(k)$ ($0.963 < 0.976$ at $k = 0.80$; $0.992 < 0.994$ at $k = 0.90$). At $S = 200,000$, finite-$M$ clipping variance still retains an $M^(1 - 2k)$ correction (empirical/asymptotic ratio 9.23 at $k = 0.60$ down to 1.33 at $k = 0.90$), and @eq:v-plug overstates finite-$M$ midpoint plug-in variance (ratio 0.232 at $k = 0.80$, 0.039 at $k = 0.90$) because $Q_M(khat; 1 / 2)$ truncates the $1 / (1 - khat)$ pole.

#figure(
  image("../results/figures/fig1_hurwitz_bias_variance.svg", width: 100%),
  caption: [Exact $M$-cancellation and uncapped vs. max-clipped squared-bias shares on $"Pareto"(1, k)$. (a) At $S = 10,000$, uncapped oracle $|op("Bias")| / Z$ tracks the horizontal $M$-invariant prediction across a $20 times$ sweep of $M$, while Beta-integrated $op("SD") / Z$ declines as $M^(1 / 2 - k)$. (b) Squared-bias share $op("Bias")^2 / op("MSE")$ comparing uncapped oracle, max-clipped oracle, fitted uncapped midpoint, and fitted max-clipped PSIS.],
) <fig:exp1>

== Experiment 2: Phase Boundary $k^*(S; epsilon)$ and Two-Sided Oracle Concentration

Sweeping $k in [0.30, 0.94]$ across $S in [100, 100000]$ and $epsilon in {0.05, 0.10, 0.20}$ (@fig:exp2 a, @tab:exp2a), theoretical oracle RMSE crossings match empirical crossings within 0.0016 at $epsilon = 0.10$. Ungated HZ-PSIS pushes the 10% crossing outward by +0.0225 to +0.0371 over capped PSIS, but reverses below PSIS at $epsilon = 0.05, S <= 2,000$ (up to $-0.0267$). Gated HZ-PSIS removes the $S = 100$ reversal (0.0000) and cuts the $S = 500$ gap fivefold ($-0.0049$) while keeping +0.0228 ($S = 50,000$) and +0.0332 ($S = 100,000$) frontier gains at $epsilon = 0.10$.

#figure(
  image("../results/figures/fig2_phase_diagram_concentration.svg", width: 100%),
  caption: [(a) Reliability frontier $k^*(S; epsilon)$ across $epsilon in {5\%, 10\%, 20\%}$ comparing $1 - log_10(1 / epsilon) / log_10 S$, oracle RMSE root, fitted capped PSIS, and HZ-PSIS. (b) Theorem 3 two-sided oracle concentration around $g(u_0)$ at $S = 2,000, R = 5,000$ for $k in {0.70, 0.85}$: zero violations across all non-trivial tests (0/40 upper, 0/33 lower, 0/24 two-sided), contrasted with Raw IS (centered on $Z$).],
) <fig:exp2>

#figure(
  include "../results/tables/tab3_phase_boundary.typ",
  caption: [Critical tail index $k^*(S; 0.10)$ where relative RMSE crosses 10% (0.02 $k$-grid, $R = 250$--$600$). Oracle theory matches empirical oracle within 0.0016; Gated HZ-PSIS matches capped PSIS at small $S$ while pushing the 10% crossing outward by +0.0228 ($S = 50,000$) and +0.0332 ($S = 100,000$).],
) <tab:exp2a>

In @fig:exp2 b ($S = 2,000, R = 5,000$, $k in {0.30, 0.50, 0.70, 0.85}$), Theorem 3's two-sided inequalities record zero violations across all non-trivial tests (0/40 upper, 0/33 lower, 0/24 two-sided), remaining conservative by $5.9 times$ to $374.2 times$ (median $22.0 times$ upper, $25.7 times$ lower). For fitted estimators' two-sided relative error $|Zhat - Z| / Z$ (@tab:exp2b, Appendix C), PSIS and HZ-PSIS cut 99.5th-percentile error by $5.1 times$ to $10.5 times$ at $k in {0.70, 0.85}$.

== Experiment 3: Regime-Gated HZ-PSIS, Ionides TIS, and Integrand-Specific Splitting

We benchmark all smoothing methods alongside Ionides (2008) TIS @ionides2008truncated across Exact Pareto, Shifted Gaussian ($g = Normal(0, 1)$, $p = Normal(0.5, (1 - k)^(-1))$, evaluating $Z$, $theta^2$, and $tanh(theta)$), and Student-$t$ ($g = t_10, p = t_(10(1 - k))$, evaluating $Z$ and $PP_p(|theta| > 1)$) over $k in [0.30, 0.90]$ and $S in [500, 50000]$ (plus $100,000$ on Pareto).

#figure(
  image("../results/figures/fig3_hz_psis_benchmark.svg", width: 100%),
  caption: [Regime-Gated HZ-PSIS vs. standard capped PSIS, Ionides (2008) TIS, and ungated HZ-PSIS for $Zhat$ across Exact Pareto, Shifted Gaussian, and Student-$t$ at $k = 0.60$ and $k = 0.80$. Gated HZ-PSIS eliminates light-tail penalties while outperforming both PSIS and TIS in heavy tails.],
) <fig:exp3>

#figure(
  include "../results/tables/tab4_hz_psis_head_to_head.typ",
  caption: [Matched relative RMSE at $S = 50,000$ ($R = 400$). For scalar $Z$ at $k >= 0.50$, Raw IS values are finite-replicate summaries where population MSE is infinite. The rightmost column reports direct integrated-GPD tail mean for scalar $Z$ and Vehtari's integrand-specific split ($dagger$) for $tanh(theta)$.],
) <tab:exp3>

@fig:exp3 and @tab:exp3 establish a sharp regime separation:
- _Light/moderate tails ($k <= 0.60$, 39 scalar-$Z$ cells):_ Ungated HZ-PSIS worsens RMSE in 36/39 cells (21/39 by $> 5\%$, up to +18.8%). Gated HZ-PSIS eliminates every $> 5\%$ penalty (0/39 $> 1.05 times$, max +4.2%, median +0.6%). TIS is competitive here (median +0.9%, max +22.3% on Student-$t$ at $S = 500$).
- _Heavy tails ($k >= 0.80$, scalar $Z$):_ Gated HZ-PSIS achieves $1.17 times$ to $1.31 times$ RMSE reductions on Pareto at $S = 50,000$ ($1.21 times$ to $1.42 times$ at $S = 100,000$), $1.21 times$ to $1.24 times$ on Shifted Gaussian, and $1.16 times$ on Student-$t$, whereas TIS degrades sharply (39.13% vs. 25.35% on Pareto $k = 0.90$) and direct GPD Mean suffers pole inflation. Near $k = 0.70$, smooth gating incurs a minor selection-variance bump (e.g., 3.80% vs. 3.46% on Pareto).
- _Self-normalized expectations:_ On $h(theta) = theta^2$, Gated HZ-PSIS improves over PSIS and TIS at $k = 0.80$ (21.96% vs. 24.19%) and $k = 0.90$ (43.92% vs. 48.85%). On sign-changing $tanh(theta)$, ungated HZ-PSIS loses in 28/28 cells (up to +40%); Gated HZ-PSIS removes all 28/28 losses via the signed-integrand fallback, while Vehtari's integrand-specific split beats weight-only PSIS in all 28/28 cells.

== Experiment 4: Diagnostic Calibration and Bayesian Benchmarks

*Negative diagnostic result (Appendix C).* Evaluating $khat_"std"$, $khat_"safe"$, and $khat_"Fisher"(z)$ across Pareto, Shifted Gaussian, and Student-$t$ ($S = 10,000, R = 1,000$; @fig:exp4 in Appendix C) confirms severe finite-threshold downward bias of $khat_"std"$ on Student-$t$ (84.9% false-safe at $k = 0.70$; 93.6% even at $S = 50,000$). However, matching false-alarm rates at $k = 0.50$ shows that the composite heuristic $khat_"safe"$ never systematically beats re-thresholded $khat_"std"$ (losing by 3.6 to 6.9 pp at 5% false alarms on Pareto and Gaussian and tying on Student-$t$, while inflating SD from 0.094 to 0.105).

*Bayesian benchmarks.* We evaluate all matched estimators at $S = 10,000$ on Rubin's Eight Schools @rubin1981estimation (standard normalized PSIS-LOO against 200×160 quadrature, $R = 200$, standard and high-leverage outlier $y_1 = 48, sigma_1 = 9$) and three simulated marginal-likelihood polishing benchmarks ($R = 150$: 6D logistic regression with diagonal-Hessian and $0.85^2 H^(-1)$ Laplace proposals, and a 22D hierarchical Student-$t_4$ Radon-style model @gelman2007data; @fig:exp5, @tab:exp5).

#figure(
  image("../results/figures/fig5_real_bayesian.svg", width: 100%),
  caption: [Bayesian validation at $S = 10,000$ across Rubin's Eight Schools (standard normalized PSIS-LOO, $R = 200$) and three simulated marginal-likelihood polishing benchmarks ($R = 150$: Logistic Regression $d = 6$ and Radon-style $t_4$ model $d = 22$).],
) <fig:exp5>

#figure(
  include "../results/tables/tab5_real_bayesian.typ",
  caption: [Bayesian benchmark RMSE summary at $S = 10,000$ (units: nats; $R = 200$ for Eight Schools, $R = 150$ for polishing). Gated-PSIS (SE) reports the paired RMSE difference HZ (Gated) $-$ PSIS (Cap) and its SE (propagating MC reference SE for LogReg and Radon).],
) <tab:exp5>

On Standard Eight Schools ($EE[khat_"std"] in [0.460, 0.564]$), ungated HZ-PSIS worsens four individual schools by 1.9 to 2.6 paired SEs, whereas Gated HZ-PSIS eliminates every per-school regression and matches PSIS (0.0296 vs. 0.0297). On High-Leverage Eight Schools ($EE[khat_"std"] = 1.012$ on School 1, capped fallback in 56.0% of replicates), Ionides TIS degrades twofold (0.9633 vs. 0.4719), while Gated HZ-PSIS achieves a $1.24 times$ total LOO reduction (0.3793 vs. 0.4719, diff $-0.0926 plus.minus 0.0080$) and $1.23 times$ on School 1. On the polishing benchmarks, pilot fits ($khat_"pilot" in [0.419, 0.585]$) silently mask asymptotic $k_0 approx 0.99$ (LogReg) or infinite variance (Radon $t_4$). Gated HZ-PSIS matches PSIS on Radon $t_4$ (0.01090 vs. 0.01090) and $0.85^2 H^(-1)$ LogReg (0.01808 vs. 0.01795), leaving only a mild transition-zone bump on Diag-Hess LogReg ($EE[khat_"std"] = 0.612$, diff $+0.00312 plus.minus 0.00108$).

= Discussion and Limitations

Theorems 1 through 3 explain both how PSIS stabilizes infinite-variance weights and why Hurwitz debiasing must be regime-gated: unconditional debiasing degrades light-tail and sign-changing settings, whereas SE-calibrated smooth gating (Algorithm 1) preserves heavy-tail and High-Leverage LOO gains without light-tail regressions. Benchmarking Ionides (2008) TIS confirms that hard truncation works well in light tails or symmetric cancellation ($tanh$) but degrades severely when $k >= 0.80$. Experiment 4 further establishes that univariate composite $khat$ heuristics do not outperform re-thresholded $khat_"std"$, and cannot catch silent high-dimensional tail failures without score-based checks.

Four limitations remain:
1. _Oracle vs. plug-in theory._ Theorems 1 through 3 cover uncapped (and, for variance, clipped) oracle PSIS on Pareto weights; finite-sample bounds for plug-in Zhang-Stephens estimation under general second-order regular variation remain open.
2. _Approximation and cap scope._ Algorithm 1's default degree-10 Chebyshev polynomial and fixed $k_"eval" <= 0.96$ cap suffice for $k <= 0.90$; asymptotic debiasing across all $k in (0, 1)$ requires exact Newton evaluation and $k_"eval" arrow.t 1$.
3. _Proposal breakdown._ Neither Hurwitz debiasing nor weight smoothing rescues $k >= 1$ or slow second-order decay, where proposal adaptation @paananen2021implicitly or refitting is required.
4. _Concentration constants._ Theorem 3's two-sided bounds center on $g(u_0)$ and remain $5.9 times$ to $374 times$ conservative in finite samples, leaving sharper constants open.

= Conclusion

We established a finite-sample theory for PSIS on power-tail weights: an $M$-invariant negative Hurwitz-zeta bias law (Theorem 1), Beta-integrated uncapped variance alongside the Fréchet sample-maximum clipping variance law (Theorem 2), two-sided non-asymptotic concentration around $g(u_0)$ (Theorem 3), and Hall-class GPD-MLE second-order bias (Theorem 4). As a practical corollary, Regime-Gated HZ-PSIS (Algorithm 1) eliminates light-tail and sign-changing regressions while preserving heavy-tail and High-Leverage LOO gains over PSIS and Ionides TIS, while our diagnostic study shows that composite univariate second-order $khat$ heuristics do not improve on re-thresholded $khat_"std"$.

#pagebreak()

#heading(level: 1, numbering: none)[Appendix A: Proofs of Theoretical Results]

*Proof of Theorem 1.*
_Part 1._ Conditional on $u = W_((S - M))$, the $M$ upper order statistics have the joint law of order statistics of $M$ i.i.d. draws from $"Pareto"(u, k)$, whose conditional mean is $u / (1 - k)$. Hence $EE[B_(S, M)] + (M / S) EE[u] / (1 - k) = Z$ identically for all finite $(S, M)$. Subtracting $Z$ from $EE[Zhat_"PSIS"^"oracle"(delta)] = EE[B_(S, M)] + (M / S) Q_M(k; delta) EE[u]$ gives @eq:exact-bias-id. Since $U_i := (W_i / a)^(-1 / k) tilde.op^"i.i.d." op("Uniform")(0, 1)$ is strictly decreasing in $W_i$, $P = (u / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$, so $EE[W_((S - M))] = a EE[P^(-k)] = a B(M + 1 - k, S - M) / B(M + 1, S - M)$ gives the stated gamma ratio.
_Part 2._ For $"Re"(s) > 1$, $sum_(m=0)^(M - 1) (m + delta)^(-s) = zeta(s, delta) - zeta(s, M + delta)$. By the Euler-Maclaurin expansion of $zeta(s, M + delta)$ (@olver2010nist, eq. 25.11.43, extended by analytic continuation),
$
  zeta(k, M + delta) = (M + delta)^(1 - k) / (k - 1) + 1 / 2 (M + delta)^(-k) + k / 12 (M + delta)^(-k - 1) + O(M^(-k - 3)).
$
Expanding in powers of $M^(-1)$, negating, adding $zeta(k, delta)$, and multiplying by $M^(k - 1)$ yields @eq:em-expansion. By Jensen's inequality for strictly convex $v mapsto v^(-k)$ on each $[m / M, (m + 1) / M]$, $Q_M(k; 1 / 2) < (1 - k)^(-1)$ for all $M >= 1$.
_Part 3._ By Stirling's ratio expansion, $EE[W_((S - M))] = a (S / M)^k (1 + O(M^(-1)))$. Substituting $delta = 1 / 2$ ($zeta(k, 1 / 2) = (2^k - 1) zeta(k) < 0$) into @eq:exact-bias-id gives @eq:hurwitz-bias-law, and dividing by $Z = a / (1 - k)$ gives @eq:hurwitz-rel-bias. #h(1fr) $square$

*Proof of Proposition 1.* Differentiating gives $partial_delta zeta(k, delta) = -k zeta(k + 1, delta) < 0$ ($k + 1 > 1$). From $zeta(k, delta) = delta^(-k) + zeta(k, 1 + delta)$, $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$ while $zeta(k, 1 / 2) < 0$, establishing uniqueness of $delta^*(k) in (0, 1 / 2)$. Since $zeta(0, delta) = 1 / 2 - delta$, $lim_(k arrow.b 0) delta^*(k) = 1 / 2$; near $k = 1$, $zeta(k, 1 + delta) = (k - 1)^(-1) - psi(1 + delta) + O(1 - k)$ gives $delta^*(k) = (1 - k)(1 + O((1 - k) log(1 - k)))$. Substituting $zeta(k, delta^*(k)) = 0$ into @eq:em-expansion and @eq:exact-bias-id gives @eq:hz-zero-bias. For Part 3, $Q_M(k; delta)$ is continuous and strictly decreasing from $+infinity$ to $Q_M(k; 1 / 2) < (1 - k)^(-1)$, yielding a unique root $delta_M^*(k) in (0, 1 / 2)$ with zero oracle bias. #h(1fr) $square$

*Proof of Theorem 2.*
_Part 1._ Conditional on $u = W_((S - M))$, the $n = S - M - 1$ unordered lower draws are i.i.d. $"Pareto"(1, k)$ truncated to $[1, u]$, while $u$ and $(M / S) Q_M u$ are deterministic functions of $u$. The Law of Total Variance gives @eq:oracle-var-exact identically. Writing $u = p^(-k)$ with $P tilde.op op("Beta")(M + 1, S - M)$, we have $EE[P] = p_0 + O(S^(-1))$, $Var(P) = (p_0(1 - p_0) / S)(1 + O(M^(-1) + S^(-1)))$, and
$
  g'(p) = -(n / S) (p^(-k) - mu_<(p)) / (1 - p) - k ((1 + M Q_M) / S) p^(-k - 1).
$
Standard Beta moment bounds control the delta-method remainder to $o(1)$ relative error. For $k in (1 / 2, 1)$, $v(u_0) tilde.op (S / M)^(2k - 1) / (2k - 1)$ and $g'(p_0) tilde.op -(1 - k)^(-1) u_0$ yield @eq:oracle-var-asym. At $k = 1 / 2$, $v(u_0) = log(S / M) - 4 + o(1)$ and $S dot Var(g(u)) = 4 + o(1)$, cancelling $\pm 4$ to leave $log(S / M) / S$. For $k in (0, 1 / 2)$, $v(u_0) -> Var(W)$ and $Var(g(u)) = o(S^(-1))$.
_Part 2._ On exact Pareto weights, $(W_((S - M + j)) - u) / u$ is independent of $(u, B_(S, M))$, so $H$ is independent of $(u, B_(S, M))$, yielding @eq:exact-fitted-var by conditioning on $u$. Contracting $(M u_0 / S)(k / (1 - k)^2, k / (1 - k))$ against the GPD MLE Fisher covariance @smith1987estimating gives @eq:v-plug. Substituting $M = 3 sqrt(S)$ into @eq:oracle-var-asym yields uncapped bias dominance for $k in (1 / 2, 1)$.
_Part 3._ Put $T_M := Y_M^(-1 / k) = M (W_((S)) / u)^(-1 / k)$. Conditional on $u$, $PP(T_M > x | u) = (1 - x / M)_+^M <= e^(-x)$ uniformly in $M$, so $Y_M arrow.r^d Y = E^(-k)$ ($E tilde.op op("Exp")(1)$). Write $L_(S, M) = (u M^k / S) Phi_(k, M)(Y_M)$ where $Phi_k(y) = 0$ for $y >= 2^k$ (clipping occurs with limiting probability $e^(-1 / 2) approx 0.607$). Comparing the finite sum with $integral_0^(T_M) x^(-k) dif x = T_M^(1 - k) / (1 - k)$ gives $0 <= Phi_(k, M)(Y_M) <= C_k (1 + T_M^(1 - k))$, ensuring uniform integrability of $Phi_(k, M)(Y_M)$ and $Phi_(k, M)(Y_M)^2$. Since $u M^k / S = S^(k - 1)(P / p_0)^(-k)$ has second moment $S^(2k - 2)(1 + O(M^(-1)))$, conditioning on $u$ yields $EE[L_(S, M)] = EE[Phi_k(Y)] S^(k - 1)(1 + o(1))$ and $Var(L_(S, M)) = Var(Phi_k(Y)) S^(2k - 2)(1 + o(1))$. For $k in (1 / 2, 1)$, $Var(Zhat_"PSIS"^"oracle"(1 / 2)) = o(S^(2k - 2))$, so Cauchy-Schwarz bounds the covariance term to $o(S^(2k - 2))$, establishing @eq:clipped-var-law and @eq:clipped-share-limit. For $k <= 1 / 2$, body variance remains leading. #h(1fr) $square$

*Proof of Theorem 3.*
_Part 1._ Multiplying $zeta(1 - h) = -h^(-1) + gamma_E + O(h)$ by $2^(1 - h) - 1 = 1 - 2 h log 2 + O(h^2)$ gives @eq:pole-expansion. Uniform Stirling and Euler-Maclaurin remainders are $O(M^(-1)) = o((log S)^(-3))$, so taking logarithms of $(1 - (2 log 2 + gamma_E) h + O(h^2)) e^(-h log S) = epsilon$ yields @eq:kstar-derivation.
_Part 2 (Upper Tail)._ Splitting $Zhat - g(u_0) = (B_(S, M) - EE[B_(S, M) | u]) + (g(u) - g(u_0))$ at $theta in (0, 1)$, strict monotonicity of $g$ gives $\{g(u) - g(u_0) > theta t\} = \{op("Bin")(S, p^*) >= M + 1\}$, bounded by $exp(-S D_"KL"(p_1 || p^*))$ via Sanov-Chernoff @boucheron2013concentration. For $u <= u^*$, $v'(u) = (f(u) / F(u))[(u - mu_<(u))^2 - v(u)] > 0$ (since a decreasing density on $[1, u]$ implies $u - mu_<(u) > (u - 1) / 2 >= op("SD")_<(u)$ by Popoviciu), so $v(u) <= v(u^*)$ and conditional Bernstein gives @eq:psis-concentration. Deterministic bounds $1 <= W_((i)) <= u$ give @eq:order-sandwich and @eq:extreme-sandwich.
_Part 2 (Lower Tail and Two-Sided)._ From @eq:order-sandwich, $Zhat >= g(1)$, so the lower tail vanishes for $t >= g(u_0) - g(1)$. For $0 < t < g(u_0) - g(1)$, partitioning into $\{u < u_*\}$, $\{u > u_"hi"\}$, and $\{u_* <= u <= u_"hi"\}$ bounds the first two events by $exp(-S D_"KL"(p_0 || p_*)) + exp(-S D_"KL"(p_1 || p_"hi"))$. On $[u_*, u_"hi"]$, $X_i = mu_<(u) - Y_i <= mu_<(u_"hi") - 1$ a.s. (since $mu'_<(u) > 0$) and $v(u) <= v(u_"hi")$, so one-sided Bernstein (@boucheron2013concentration, Theorem 2.9) yields @eq:psis-lower-concentration. Setting $u_"hi" = u^*$ combines both tails without double-counting $\{u > u^*\}$; in the moderate-deviation regime $t / sqrt(V_"oracle") -> infinity$, $t = o(p_0 u_0)$, both KL and Bernstein exponents scale as $-c t^2 / V_"oracle"$, yielding $4 exp(-c t^2 / V_"oracle")$. #h(1fr) $square$

*Proof of Theorem 4.*
_Part 1._ With $a(t) = c_0 k t^k$, $(U(t y) - U(t)) / a(t) - (y^k - 1) / k = A(t)(y^(k - rho) - 1) / (k rho) + o(|A(t)|)$. In $x = 1 / y$, substituting $Psi(x) = (x^(rho - k) - 1) / (k rho)$ into the GPD-MLE shape projection (@drees2004maximum, eq. 10) gives
$
  (1 + k)^2 / k integral_0^1 [x^k - (2k + 1) x^(2k)] Psi(x) dif x = -(k - rho) / k dot (1 + k) / ((1 + rho)(1 + k + rho)),
$
yielding @eq:gpd-2nd-bias for $rho != k$. For shifted Pareto $W = b + Y$, subtracting $u$ cancels $b$ identically; for $U(t) = c_0 t^k + b + o(1)$ with bounded $sqrt(M) / (S / M)^k$, coupling exceedances to $Y$ leaves $o_p(M^(-1 / 2))$ normalized score perturbation, preserving the centered $Normal(0, (1 + k)^2)$ limit.
_Part 2._ For $X tilde.op t_n$, inverting $PP(|X| > x) = C x^(-n)(1 - n^2(n + 1) x^(-2) / (2(n + 2)) + O(x^(-4)))$ and substituting into $W(x) prop x^(n - m)[1 + (n(n + 1) - m(m + 1)) x^(-2) / 2 + O(x^(-4))]$ yields positive $x_0^(-2)$ coefficient $(n - m)(m + 2(n + 1) / (n + 2)) / 2 > 0$ with $rho = 2 / n$ and $A(t) > 0$. For the shifted Gaussian ratio, $L = c_0 + (k / 2) theta^2 + b theta$ and Mills ratio $-dif log overline(F)(w) / dif theta = theta + theta^(-1) + O(theta^(-3))$ give $k_"eff"(w) = k + b / theta - k / theta^2 + O(theta^(-3))$; substituting $theta^(-1) = sqrt(k / (2 L))(1 + b / sqrt(2 k L) + O(L^(-1)))$ yields @eq:gauss-keff. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Implementation Details and Numerical Verification]

*Chebyshev approximation, auxiliary baselines, and asymptotic scope.* We precompute a degree-10 Chebyshev polynomial for $g(k) = delta^*(k) / (1 - k)$ on $[0, 0.995]$ with coefficients $c_(0..10) = (+0.65752321, +0.20234519, +0.06225501, +0.02542046, +0.01206707, +0.00632740, +0.00355059, +0.00207678, +0.00122682, +0.00069100, +0.00031244)$. On a 50,000-point grid over $[0, 0.995]$, $|hat(delta)_"Cheb"(k) - delta^*(k)| <= 7.5 times 10^(-5)$ (max $7.426 times 10^(-5)$ near $k = 0.0201$), leaving a relative residual below $10^(-3)$ of midpoint bias for $k <= 0.90$ (residual coefficients $7.9 times 10^(-4)$ at $k = 0.70$, $4.9 times 10^(-3)$ at $k = 0.90$, $1.5 times 10^(-2)$ at $k = 0.96$). Inputs above $0.995$ fall back to Newton root finding; asymptotic debiasing across all $k in (0, 1)$ requires exact Newton evaluation and an $M$-dependent cap $k_"eval" arrow.t 1$. In Experiment 3, *HZ-PSIS (Analytic)* rescales midpoint exceedances toward $(1 - lambda) overline(q)_"mid" + lambda hat(sigma) / (1 - k_"eval")$, while the scalar *Direct GPD Mean* baseline replaces the tail sum by $M(u + hat(sigma) / (1 - k_"eval"))$ ($k_"eval" = min(khat, 0.96)$).

*19-test numerical verification suite.* All analytical identities and edge cases are verified by a 19-test suite covering: Rényi spacing-moment oracle variance (2.589125 at $S = 2, M = 1, k = 0.75$ and 283.7771 / 2983.36 at $S = 3, M = 1, k = 0.99, 0.999$), Law of Total Variance at $n = 1$ ($S = 200,000, M = 199,998, k = 0.002$), small-$k$ Gamma lower bound ($k = 10^(-11)$), Fréchet clipping variance and $k <= 1 / 2$ zero share limit, log-shape frontier bracketing ($epsilon = 10^(-30)$), shifted-Pareto translation invariance, $10^(plus.minus 18)$ scale equivariance (including Gated HZ-PSIS and TIS), standard normalized PSIS-LOO, two-sided oracle concentration events including $n = 0$ and the lower floor $g(1)$, Vehtari integrand-specific splitting, continuous endpoint limits, and degenerate-input handling. Single-pass grid reuse evaluates both unshrunk $khat_"raw"$ and WIP-shrunk $khat_"wip"$ from one Zhang-Stephens pass.

#heading(level: 1, numbering: none)[Appendix C: Auxiliary Sweeps and Diagnostic Calibration]

*Twenty-fold $M$-cancellation sweep and fitted tail quantiles.* @tab:exp1b reports the full $M in {100, 300, 1000, 2000}$ sweep at $S = 10,000$ ($R = 1,200$) underlying @fig:exp1 a: uncapped oracle bias matches @eq:hurwitz-bias-law to 0.955 to 1.016 and Beta-integrated variance to 0.929 to 1.072; finite-$M$ oracle debiasing cuts RMSE up to $20.0 times$ at $k = 0.90, M = 2,000$, while ungated fitted HZ-PSIS cuts RMSE $1.44 times$ there but worsens $k = 0.60$ for $M >= 300$. @tab:exp2b reports empirical two-sided relative-error quantiles $|Zhat - Z| / Z$ at $S = 2,000$ ($R = 5,000$), showing $5.1 times$ to $10.5 times$ 99.5th-percentile tail compression for PSIS and HZ-PSIS at $k in {0.70, 0.85}$.

#figure(
  include "../results/tables/tab2_m_cancellation.typ",
  caption: [Twenty-fold tail-length sweep at $S = 10,000$ ($R = 1,200$) for uncapped oracle PSIS verifying $M$-cancellation in @eq:hurwitz-bias-law (B Ratio) and Beta-integrated variance (V Ratio). Finite-$M$ root HZ-Ora reduces oracle RMSE up to $20.0 times$ at $k = 0.90, M = 2,000$; fitted HZ-PSIS achieves $1.44 times$ there while worsening $k = 0.60$ at $M >= 300$.],
) <tab:exp1b>

#figure(
  include "../results/tables/tab3b_tail_quantiles.typ",
  caption: [Empirical operating characteristics for fitted-estimator two-sided relative error $|Zhat - Z| / Z$ at $S = 2,000$ ($R = 5,000$) on $"Pareto"(1, k)$, distinct from Theorem 3's oracle bound in @fig:exp2 b.],
) <tab:exp2b>

*Diagnostic calibration and matched-false-alarm ROC comparison.* @fig:exp4 details the Experiment 4 diagnostic comparison at $S = 10,000$ ($R = 1,000$). Standard $khat_"std"$ is nearly unbiased on Exact Pareto (0.500, 0.688, 0.786 at $k = 0.50, 0.70, 0.80$), transitions from upward to downward bias on Shifted Gaussian (0.534 at $k = 0.50$; 0.671 with 62.3% false-safe at $k = 0.70$; 0.743 with 31.7% false-safe at $k = 0.80$), and underestimates Student-$t$ (0.604 with 84.9% false-safe at $k = 0.70$; 93.6% even at $S = 50,000$). Sweeping $z$ in @eq:k-fisher with paired bootstrap SEs ($B = 2,000$), re-thresholded $khat_"std"$ beats $khat_"safe"$ at 5% false alarms on Pareto ($27.70\%$ vs. $34.56\%$, $-6.86 plus.minus 1.96$ pp) and Gaussian ($51.84\%$ vs. $55.48\%$, $-3.64 plus.minus 1.97$ pp), ties on Student-$t$ ($48.40\%$ vs. $48.26\%$, $+0.14 plus.minus 2.23$ pp), and wins on all three families at 10% false alarms (by 1.04 to 4.18 pp), 1% false alarms, and near the boundary ($k = 0.65$ vs. $0.75$).

#figure(
  image("../results/figures/fig4_second_order_diagnostics.svg", width: 100%),
  caption: [Diagnostic evaluation at $S = 10,000$ ($R = 1,000$). (a) Expected diagnostic values showing finite-threshold downward bias on Student-$t$ and sign transition on Shifted Gaussian. (b) Matched-false-alarm ROC sweeping $z in [-2.0, 2.5]$: false-safe rate at $k = 0.70$ (solid) and $k = 0.80$ (dashed) vs. false-alarm rate at $k = 0.50$, comparing re-thresholded $khat_"std"$ (Fisher) against the composite GMR/inner-tail heuristic.],
) <fig:exp4>

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
