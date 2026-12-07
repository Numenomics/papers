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

#show table: set text(size: 7.4pt)
#show table: set par(justify: false)
#set table(inset: (x: 3.5pt, y: 2.3pt))
#show figure: set block(spacing: 0.7em)

= Introduction

Importance sampling (IS) estimates $Z = integral ptilde(theta) dif theta$ and $mu = EE_p [h(theta)]$ from draws $theta_1, dots, theta_S tilde.op g$ with weights $W_s = ptilde(theta_s) / g(theta_s)$ @geweke1989bayesian @tokdar2010importance @owen2013monte, underpinning leave-one-out cross-validation (LOO-CV) @gelfand1992model @vehtari2017practical @magnusson2019bayesian, variational inference polishing @yao2018yes @dhaka2021challenges, importance-weighted autoencoders @burda2016importance, and SMC @kong1994sequential @chopin2020introduction. When $g$ has thinner tails than $p$, $overline(F)(w) = PP(W > w) = L(w) w^(-1 / k)$ develops tail index $k > 0$; for $k > 1 / 2$ (and depending on $L$ at $k = 1 / 2$), weight variance diverges and raw IS suffers single-draw spikes @nagaev1979large @peruggia1997variability @epifani2008case @koopman2009testing.

Pareto-Smoothed Importance Sampling (PSIS) @vehtari2024psis fits a Generalized Pareto Distribution (GPD) @pickands1975statistical @balkema1974residual to the $M = min(floor(S / 5), floor(3 sqrt(S)))$ largest exceedances via empirical Bayes @zhang2009new, replaces them with midpoint GPD quantiles at $p_j = (j - 1 / 2) / M$, and caps smoothed weights at $W_((S))$. Deployed across Stan @carpenter2017stan, ArviZ @kumar2019arviz, and _loo_ @vehtari2017practical alongside split-$Rhat$ @vehtari2021rank, PSIS reports $khat$ as a reliability diagnostic. Vehtari et al. @vehtari2024psis proved consistency for $k < 1$, derived $S^(k - 1)$ bias scaling (Section 3.2.3), and calibrated $k^*(S) = min(1 - 1 / log_10 S, 0.7)$, while non-asymptotic IS theory @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance addressed only *unsmoothed* IS.

Separating uncapped Pareto oracle PSIS, sample-maximum-clipped PSIS, fitted uncapped midpoint PSIS, and Hurwitz-debiased variants, we make four contributions:
1. _Exact Hurwitz-zeta bias law and $M$-cancellation (Theorem 1, Proposition 1)._ Via $P = (W_((S - M)) / a)^(-1 / k) tilde.op op("Beta")(M + 1, S - M)$ and Euler-Maclaurin summation @apostol1976introduction @olver2010nist, midpoint PSIS incurs an $M$-invariant bias $a (2^k - 1) zeta(k) S^(-(1 - k)) < 0$, eliminated by the unique Hurwitz zero $delta^*(k)$ (and zeroed at finite $M$ by $delta_M^*(k)$).
2. _Beta-integrated variance and Fréchet clipping law (Theorem 2, Remark 1)._ Uncapped oracle variance scales as $Theta(S^(2k - 2) M^(1 - 2k))$ ($k > 1 / 2$) with $op("Bias")^2 / op("MSE") -> 1$, whereas sample-maximum clipping adds $Theta(S^(2k - 2))$ Fréchet variance that keeps the squared-bias share strictly below $1$.
3. _Near-pole bias frontier and two-sided concentration (Theorem 3)._ We sharpen the near-pole relative-bias frontier and prove non-asymptotic two-sided concentration around $g(u_0)$ with $O(t^(-(M + 1) / k))$ upper decay and exact lower floor $g(1)$.
4. _Second-order GPD-MLE bias, Regime-Gated HZ-PSIS, and negative diagnostic result (Theorem 4, Algorithm 1)._ We specialize @drees2004maximum to Hall's class, introduce SE-calibrated smooth-gated Hurwitz debiasing (Algorithm 1), benchmark against PSIS and Ionides TIS @ionides2008truncated on Monte Carlo, Eight Schools LOO @rubin1981estimation, and Bayesian polishing @gelman2007data, and show a composite second-order $khat$ heuristic does not beat re-thresholded $khat_"std"$.

= Related Work

*IS diagnostics and weight modification.* Classical $ESS = (sum W_s)^2 / sum W_s^2$ @kong1994sequential @martino2017effective fails under infinite weight variance @elvira2022rethinking; non-asymptotic raw-IS bounds tie sample size to $KL(p || g)$ and $chi^2$ divergence @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance. Defensive mixtures @hesterberg1995weighted @owen2000safe and adaptive proposals @bugallo2017adaptive @paananen2021implicitly alter $g$. When $g$ is fixed, Ionides @ionides2008truncated analyzed hard truncation (TIS), Koopman et al. @koopman2009testing, Peruggia @peruggia1997variability, and Epifani et al. @epifani2008case studied tail-index testing, and Vehtari et al. @vehtari2017practical @vehtari2024psis introduced GPD tail smoothing.

*Extreme value theory and second-order regular variation.* Peaks-over-threshold inference rests on Pickands-Balkema-de Haan @balkema1974residual @pickands1975statistical and regular variation @bingham1987regular @embrechts1997modelling, with GPD fitting via PWM @hosking1987parameter, MLE @smith1987estimating @davison1990models @grimshaw1993computing @drees2004maximum, and empirical Bayes @zhang2009new. Second-order regular variation @hill1975simple @hall1982simple @dehaan1996generalized motivates reduced-bias estimators @fragaalves2003new @peng1998asymptotically @caeiro2005direct @dehaan2006extreme @gomes2015extreme; we apply the normalized-excess GPD-MLE asymptotics of Drees, Ferreira, and de Haan @drees2004maximum directly to Bayesian ratio families.

= Estimator Taxonomy and Exact Hurwitz-Zeta Bias Law

Let $W_1, dots, W_S tilde.op^"i.i.d." F$ be positive weights with finite mean $Z = EE[W]$ and order statistics $W_((1)) <= dots <= W_((S))$. Fix $M in {1, dots, S - 1}$, $p_0 = M / S$, threshold $u = W_((S - M))$, lower sum $B_(S, M) = S^(-1) sum_(i=1)^(S - M) W_((i))$, and exceedances $X_j = W_((S - M + j)) - u >= 0$. For $delta in (0, 1)$, set $p_j(delta) = (j - delta) / M$ ($1 - p_j(delta) = (M - j + delta) / M$, $j = 1, dots, M$). We distinguish:
1. *Uncapped Pareto Oracle PSIS*, $Zhat_"PSIS"^"oracle"(delta)$: on exact $"Pareto"(a, k)$ weights ($overline(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, $k in (0, 1)$, $Z = a / (1 - k)$), sets $tilde(W)_((S - M + j)) = u (1 - p_j(delta))^(-k)$ uncapped:
   $
     Zhat_"PSIS"^"oracle"(delta) = B_(S, M) + M / S Q_M(k; delta) u, quad Q_M(k; delta) := 1 / M sum_(m=0)^(M - 1) ((m + delta) / M)^(-k).
   $ <eq:oracle-psis>
2. *Sample-Maximum-Clipped PSIS*, $Zhat_"PSIS"^"cap"(delta)$: caps smoothed weights at $W_((S))$, separating *clipped oracle* $Zhat_"PSIS"^"oracle, cap"(1 / 2)$ from *standard fitted PSIS* $Zhat_"PSIS"^"cap"(1 / 2)$ (Zhang-Stephens fit with WIP shrinkage).
3. *Fitted Uncapped Midpoint PSIS*, $Zhat_"PSIS"^"uncap"(1 / 2)$: identical fit at $delta = 1 / 2$ without capping.
4. *Hurwitz-Zeta Debiased PSIS (HZ-PSIS)*: uses SE-regularized $delta_"reg"(khat, M)$ (Algorithm 1), uncapped or capped, alongside *HZ-PSIS (Analytic)* and *Direct GPD Mean* (Appendix B).

Recall $zeta(s, a) = sum_(n=0)^infinity (n + a)^(-s)$ continues meromorphically to $bb(C) without {1}$ with residue $1$ at $s = 1$ and satisfies $zeta(s, 1 / 2) = (2^s - 1) zeta(s) < 0$ for $s in (0, 1)$ @apostol1976introduction @olver2010nist.

#theorem(title: "Exact Finite-Sample Hurwitz-Zeta Bias Law for Uncapped Oracle PSIS")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(a, k)$ ($overline(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, equivalently $c w^(-1 / k)$ with $a = c^k > 0$) with $k in (0, 1)$, $1 <= M < S$, and $delta in (0, 1)$. Then:
  1. *(Exact Finite-Sample Identity)* For every finite $S >= 2$ and $1 <= M < S$,
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(delta)) = M / S EE[W_((S - M))] ( Q_M(k; delta) - 1 / (1 - k) ),
     $ <eq:exact-bias-id>
     where $P := (W_((S - M)) / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$ yields $EE[W_((S - M))] = a (Gamma(S + 1) Gamma(M + 1 - k)) / (Gamma(M + 1) Gamma(S + 1 - k))$.
  2. *(Euler-Maclaurin Expansion)* As $M -> infinity$,
     $
       Q_M(k; delta) - 1 / (1 - k) = zeta(k, delta) M^(k - 1) + (delta - 1 / 2) M^(-1) - k / 2 (delta^2 - delta + 1 / 6) M^(-2) + O(M^(-3)).
     $ <eq:em-expansion>
     At $delta = 1 / 2$, the $M^(-1)$ term vanishes and the $M^(-2)$ coefficient is $+k / 24$; by strict convexity of $x mapsto x^(-k)$, $Q_M(k; 1 / 2) < (1 - k)^(-1)$ for all $M >= 1$.
  3. *(Exact $M$-Cancellation at $delta = 1 / 2$)* For fixed $k in (0, 1)$, as $M -> infinity$ with $M / S -> 0$, the factors $M^1 dot M^(-k) dot M^(k - 1) = 1$ cancel identically, yielding
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2)) = a (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0,
     $ <eq:hurwitz-bias-law>
     $
       (op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))) / Z = (1 - k) (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0.
     $ <eq:hurwitz-rel-bias>
]

Geometrically, midpoint smoothing evaluates the largest quantile at unconditional probability $p_0 / (2 M) = 1 / (2 S)$, so $M$ cancels. Theorem 1 requires an exact $"Pareto"(a, k)$ tail: on shifted Pareto $W = b + Y$, oracle replacement $u Q_M$ adds bias $b (M / S)(Q_M - 1)$, exceeding $S^(k - 1)$ when $M = S^gamma$ ($k < gamma < 1$).

#proposition(title: "Unique Hurwitz-Zeta Zero and Exact Oracle Debiasing")[
  For every $k in (0, 1)$, $delta mapsto zeta(k, delta)$ is strictly decreasing on $(0, 1)$ with $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$ and $zeta(k, 1 / 2) < 0$. Consequently, on $"Pareto"(a, k)$ weights:
  1. There exists a unique asymptotic zero $delta^*(k) in (0, 1 / 2)$ solving $zeta(k, delta^*(k)) = 0$, with $lim_(k arrow.b 0) delta^*(k) = 1 / 2$ and $lim_(k arrow.t 1) delta^*(k) / (1 - k) = 1$.
  2. Setting $delta = delta^*(k)$ cancels the $M^(k - 1)$ term in @eq:em-expansion, reducing uncapped oracle bias from $Theta(S^(-(1 - k)))$ to
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(delta^*(k))) = a (delta^*(k) - 1 / 2) S^(-(1 - k)) M^(-k) (1 + O(M^(-1))) quad ("fixed " k).
     $ <eq:hz-zero-bias>
     Under $M = 3 sqrt(S)$, this decays as $O(S^(-(1 - k / 2)))$, faster than Theorem 2's $Theta(S^(-(3 / 4 - k / 2)))$ SD by $S^(-1 / 4)$ for $k in (1 / 2, 1)$ (and $o(S^(-1 / 2))$ for $k <= 1 / 2$).
  3. For every finite $M >= 1$, a unique root $delta_M^*(k) in (0, 1 / 2)$ solves $Q_M(k; delta_M^*(k)) = (1 - k)^(-1)$, with $delta_M^*(k) = delta^*(k) + O(M^(-k))$ and $op("Bias")(Zhat_"PSIS"^"oracle"(delta_M^*(k))) = 0$.
]

Proofs of Theorem 1 and Proposition 1 appear in Appendix A.

= Exact Beta-Integrated Variance, Clipping Law, and Tail-Length Tradeoff

#theorem(title: "Exact Oracle Variance, Sample-Maximum Clipping Variance, and Bias Dominance")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $1 <= M < S$, $n = S - M - 1$, and $P = u^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$. Let $mu_<(u) = EE[W | W < u] = (1 - P^(1 - k)) / ((1 - k)(1 - P))$, $v(u) = Var(W | W < u)$, and $g(u) = (n mu_<(u) + (1 + M Q_M(k; delta)) u) / S$. Then:
  1. *(Exact Uncapped Oracle Variance)* For every finite $S >= 2$ and $1 <= M < S$,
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
     with relative error $O(M^(-(1 - k)))$ for $k in (1 / 2, 1)$ (exact/asymptotic is 0.32, 0.45, 0.55 at $k = 0.90$, $S = 10^4, 10^6, 10^8$).
  2. *(Plug-In Fisher Contraction & Bias Dominance)* For scale-equivariant $(khat, hat(sigma))$ on an exact Pareto tail with $H = M^(-1) sum_(j=1)^M tilde(W)_((S - M + j)) / u$ and $EE[H^2] < infinity$,
     $
       Var(Zhat_"PSIS"^"fit") = n / S^2 EE[v(u)] + p_0^2 EE[u^2] Var(H) + Var(g(u) + p_0 u (EE[H] - Q_M)).
     $ <eq:exact-fitted-var>
     Linearizing $u + hat(sigma) / (1 - khat)$ via GPD-MLE Fisher covariance yields
     $
       V_"plug" = (k^2 (1 + k) (1 - k + 2 k^2)) / (1 - k)^4 S^(2k - 2) M^(1 - 2k), quad k in (1 / 2, 1),
     $ <eq:v-plug>
     matching @eq:oracle-var-asym's scaling (applicable to midpoint PSIS only once $M^(1 - k) >> log M$). Under $M = 3 sqrt(S)$, uncapped oracle SD decays as $Theta(S^(-(3 / 4 - k / 2)))$ for $k in (1 / 2, 1)$, so $op("Bias")^2 / op("MSE") -> 1$.
  3. *(Sample-Maximum Clipping Variance Law)* For $Zhat_"PSIS"^"oracle, cap"(1 / 2) = Zhat_"PSIS"^"oracle"(1 / 2) - L_(S, M)$, write $Y_M := W_((S)) / (u M^k) arrow.r^d Y tilde.op op("Fréchet")(1 / k)$ given $u$, and set $Phi_k(y) := sum_(m=0)^infinity ((m + 1 / 2)^(-k) - y)_+$. Then $0 < EE[Phi_k(Y)], Var(Phi_k(Y)) < infinity$, and as $M, S / M -> infinity$: for $k in (0, 1)$,
     $
       op("Bias")(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = ( (2^k - 1) zeta(k) - EE[Phi_k(Y)] ) S^(k - 1) (1 + o(1)),
     $
     and for $k in (1 / 2, 1)$,
     $
       Var(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = Var(Phi_k(Y)) S^(2k - 2) (1 + o(1))
     $ <eq:clipped-var-law>
     (body variance leads for $k <= 1 / 2$). Clipping thus inflates variance by $M^(2k - 1) -> infinity$ for $k in (1 / 2, 1)$, keeping $op("Bias")^2 / op("MSE")$ strictly below $1$:
     $
       F_"cap"(k) = ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 ) / ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 + Var(Phi_k(Y)) ) < 1.
     $ <eq:clipped-share-limit>
]

Evaluating @eq:clipped-share-limit via $Y = E^(-k)$ gives $F_"cap"(k) = 0.902, 0.945, 0.976, 0.987, 0.994$ at $k = 0.60, 0.70, 0.80, 0.85, 0.90$ (proof in Appendix A).

*Remark 1 (Hall's Optimal Tail-Length Order).* On shifted Pareto $W = a + Y$ ($rho = k$), free-scale GPD absorbs $a$ with zero excess bias. On the non-degenerate Hall subclass @hall1982simple @dehaan1996generalized,
$
  overline(F)(w) = c w^(-1 / k) (1 + d w^(-rho / k) + o(w^(-rho / k))), quad k in (1 / 2, 1), quad rho > 0, quad rho != k, quad d != 0,
$ <eq:hall-class>
equating squared misspecification bias $Theta((M / S)^(2(1 - k + rho)))$ to variance $Theta(S^(2k - 2) M^(1 - 2k))$ cancels $k$, recovering $M_"opt"(S) asymp S^((2 rho) / (1 + 2 rho))$ and RMSE $Theta(S^(-(1 - k + rho) / (1 + 2 rho)))$ (exponent gain $rho (2k - 1) / (1 + 2 rho) > 0$ over $S^(-(1 - k))$).

= Oracle Bias Frontier and Two-Sided Non-Asymptotic Concentration

#theorem(title: "Uniform Near-Pole Oracle Bias Frontier and Two-Sided Concentration")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $Z = (1 - k)^(-1)$, and $M = c_M S^gamma$ ($0 < gamma < 1$).
  1. *(Near-Pole Relative-Bias Frontier)* Put $h = 1 - k$. As $h arrow.b 0$,
     $
       h (2^(1 - h) - 1) zeta(1 - h) = -1 + (2 log 2 + gamma_E) h + O(h^2), quad gamma_E approx 0.5772.
     $ <eq:pole-expansion>
     Assuming existence and uniqueness of $k^*(S; epsilon) = 1 - h^*(S; epsilon)$ solving $|op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))| / Z = epsilon$, uniformly on any compact $epsilon in (0, 1)$ and $c_M > 0$ as $S -> infinity$:
     $
       h^*(S; epsilon) = (log(1 / epsilon)) / (log S + 2 log 2 + gamma_E) + O((log S)^(-3)) = (log_10(1 / epsilon)) / (log_10 S) + O((log S)^(-2)).
     $ <eq:kstar-derivation>
     At $epsilon = 0.10$, $1 - 1 / log_10 S$ matches the uncapped formula of @vehtari2024psis (capped at $0.7$ in practice). Neither this oracle frontier nor a fitted RMSE crossing is a conditional risk guarantee given $khat$.
  2. *(Two-Sided Concentration around $g(u_0)$)* Write $g(u) = EE[Zhat_"PSIS"^"oracle"(delta) | u]$, $u_0 = (S / M)^k$, $p_0 = M / S$, $p_1 = (M + 1) / S$, and $D_"KL"(q || p) = q log(q / p) + (1 - q) log((1 - q) / (1 - p))$.
     - *(Upper Tail)* For $t > 0, theta in (0, 1)$, let $u^* > u_0$ solve $g(u^*) - g(u_0) = theta t$ ($p^* = (u^*)^(-1 / k) < p_0 < p_1$). Then
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= exp(-S D_"KL"(p_1 || p^*)) + exp( - (S^2 (1 - theta)^2 t^2) / (2 n v(u^*) + (2 / 3) S (u^* - 1) (1 - theta) t) ).
       $ <eq:psis-concentration>
       Moreover, the deterministic order-statistic sandwich $n / S + (1 + M Q_M) u / S <= Zhat_"PSIS"^"oracle"(delta) <= (S - M + M Q_M) u / S$ gives
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= PP(op("Bin")(S, u_"sand"^(-1 / k)) >= M + 1) <= binom(S, M + 1) u_"sand"^(-(M + 1) / k) = O(t^(-(M + 1) / k)),
       $ <eq:extreme-sandwich>
       where $u_"sand" = S (g(u_0) + t) / (S - M + M Q_M)$.
     - *(Lower Tail)* Deterministically $Zhat_"PSIS"^"oracle"(delta) >= g(1) = (S - M + M Q_M) / S$, so $PP(Zhat - g(u_0) < -t) = 0$ for $t >= g(u_0) - g(1)$. For $0 < t < g(u_0) - g(1)$, $theta in (0, 1)$, $u_"hi" > u_0$ ($p_"hi" = u_"hi"^(-1 / k) < p_0$), and $u_* in (1, u_0)$ solving $g(u_0) - g(u_*) = theta t$ ($p_* = u_*^(-1 / k)$),
       $
         PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) < -t) <= exp(-S D_"KL"(p_0 || p_*)) + exp(-S D_"KL"(p_1 || p_"hi")) + exp( - (S^2 (1 - theta)^2 t^2) / (2 n v(u_"hi") + (2 / 3) S (mu_<(u_"hi") - 1) (1 - theta) t) ),
       $ <eq:psis-lower-concentration>
       alongside the lower sandwich bound $PP(op("Bin")(S, u_"sand,lo"^(-1 / k)) <= M)$ for $u_"sand,lo" := (S(g(u_0) - t) - n) / (1 + M Q_M)$.
     - *(Moderate Deviations)* Setting $u_"hi" = u^*$ yields $PP(|Zhat_"PSIS"^"oracle"(delta) - g(u_0)| > t) <= 4 exp(-c t^2 / V_"oracle")$ for $t / sqrt(V_"oracle") -> infinity, t = o(p_0 u_0)$, versus raw IS's big-jump tail $S^(1 - 1 / k) t^(-1 / k)$ @nagaev1979large.
]

Theorems 1--3 partition $k in (0, 1)$ into three regimes: (I) *Sub-critical CLT* ($k < 1 / 2$), (II) *PSIS variance-stabilized* ($1 / 2 <= k < k^*(S)$, finite oracle MSE and two-sided sub-Gaussian concentration while raw IS has infinite MSE), and (III) *Bias-threshold* ($k^*(S) <= k < 1$; proof in Appendix A).

= Second-Order Bias of $khat$ and Regime-Gated HZ-PSIS

#theorem(title: "Second-Order Bias of GPD Maximum Likelihood (Hall's Class)")[
  Let $U(t) = F^(-1)(1 - 1 / t)$ satisfy Hall's second-order quantile condition @hall1982simple @dehaan1996generalized
  $
    U(t) = c_0 t^k (1 + A(t) / rho + o(|A(t)|)), quad A(t) = plus.minus b t^(-rho) quad (b > 0), quad k > 0, quad rho > 0,
  $ <eq:u-hall>
  with $a(t) = c_0 k t^k$. Let $khat_"MLE"$ be the regular local GPD-MLE root (@drees2004maximum, Theorem 2.1; @dehaan2006extreme, Theorem 3.4.2) fitted to the top $M$ exceedances above $u = W_((S - M))$ as $M -> infinity$, $M / S -> 0$, and $sqrt(M) A(S / M) -> lambda in RR$. Then:
  1. *(Asymptotic Bias)* Specializing @drees2004maximum with $rho' = -rho$ and $Psi(x) = (x^(rho - k) - 1) / (k rho)$ ($rho != k$),
     $
       sqrt(M)(khat_"MLE" - k) arrow.r^d Normal( -lambda (k - rho) / k dot (1 + k) / ((1 + rho)(1 + k + rho)), (1 + k)^2 ).
     $ <eq:gpd-2nd-bias>
     For $A(t) > 0$, $khat_"MLE"$ is biased downward if $k > rho$ and upward if $rho > k$; for shifted Pareto ($rho = k$), subtracting $u$ eliminates the shift identically (zero bias). (@eq:gpd-2nd-bias is a weak limit for GPD-MLE, not an expansion of $EE[khat]$ for Zhang-Stephens with WIP shrinkage.)
  2. *(Canonical Ratio Families)*
     - *Student-$t$ ratio* ($g = t_n, p = t_m, m = n(1 - k)$): satisfies @eq:u-hall with $rho = 2 / n$ and $A(t) > 0$ (negative asymptotic bias for $k > 2 / n$).
     - *Shifted/scaled Gaussian ratio* ($g = Normal(0, 1), p = Normal(mu_p, (1 - k)^(-1)), b = mu_p (1 - k)$): outside Hall's class, with local reciprocal hazard slope ($L = log w -> infinity$)
       $
         k_"eff"(w) := -(dif log w) / (dif log overline(F)(w)) = k + (|b| k) / sqrt(2 k L) + (b^2 - k^2) / (2 L) + O(L^(-3 / 2)),
       $ <eq:gauss-keff>
       consistent with finite-threshold upward bias at $k = 0.50$ transitioning to downward bias at $k in [0.70, 0.80]$.
]

Proof in Appendix A. Under $M asymp sqrt(S)$, Student-$t$ ($n = 10, rho = 0.2$) has $sqrt(M) A(S / M) asymp S^(0.15) -> infinity$, outside Theorem 4's finite-$lambda$ regime, so our Student-$t$ experiments are finite-threshold observations.

== Regime-Gated HZ-PSIS (Algorithm 1) and Negative Diagnostic Result

Because Hurwitz debiasing helps in heavy tails ($k >= 0.75$) where squared bias dominates variance but inflates variance for $k <= 0.60$, *Regime-Gated HZ-PSIS* (Algorithm 1) pairs scale-normalized Zhang-Stephens fitting ($tilde(x)_j = x_j / x_M$) with: (i) an SE-regularized offset using $op("SE")(khat) = (1 + khat) / sqrt(M)$, $op("SNR") = max(1 - khat, 0) / (1.5 op("SE")(khat))$, $lambda = op("SNR")^2 / (1 + op("SNR")^2)$:
$
  delta_"reg"(khat, M) = (1 - lambda) dot 1 / 2 + lambda dot hat(delta)_"Cheb"(max(0, min(khat, 1 - 0.5 op("SE")(khat)))),
$ <eq:delta-reg>
at $k_"eval" = min(khat, 0.96)$ (Chebyshev accuracy $7.5 times 10^(-5)$ on $[0, 0.995]$, Appendix B); and (ii) a smoothstep gate on $k_"lcb" = khat - 0.5 op("SE")(khat)$ with $(k_"gate", w_"gate") = (0.68, 0.12)$:
$
  alpha(khat, M) = cases(
    0 & "if " khat <= 0 " or " khat >= 1 " or " k_"lcb" <= k_"gate",
    3 u^2 - 2 u^3 & "with " u = min((k_"lcb" - k_"gate") / w_"gate", 1) " otherwise,"
  )
$ <eq:gate-alpha>
blending $tilde(w)_"gated" = (1 - alpha) tilde(w)_"PSIS"^"cap" + alpha tilde(w)_"HZ"$. This convex blend preserves positivity, monotonicity, and scale equivariance, shifting activation from $khat approx 0.71$ ($S = 50,000$) to $0.76$ ($S = 2,000$). For sign-changing integrands ($min h < 0 < max h$), Algorithm 1 sets $alpha = 0$ (or uses Vehtari's @vehtari2024psis integrand-specific split). We also compare against Ionides TIS @ionides2008truncated ($tilde(w)_i = min(w_i, sqrt(S) overline(w))$).

#algorithm(title: "Regime-Gated Hurwitz-Zeta Debiased PSIS (Gated HZ-PSIS)")[
  *Input:* Positive weights $w_1, dots, w_S$; $c_"reg" = 1.5$; $k_"cap" = 0.96$; $(k_"gate", w_"gate") = (0.68, 0.12)$; _signed-integrand_ flag.
  1. Set $M = min(floor(0.2 S), floor(3 sqrt(S)))$. If $S < 5, M < 5$, or $x_M <= 0$: return $w, khat = 0$.
  2. Sort stably to get $u = w_((S - M))$ and $x_j = w_((S - M + j)) - u$. Fit $(khat, tilde(sigma))$ on $tilde(x)_j = x_j / x_M$ via Zhang-Stephens with WIP shrinkage; set $hat(sigma) = tilde(sigma) x_M$.
  3. Compute $tilde(w)_((S - M + j))^"cap" = min(u + F_"GPD"^(-1)((j - 0.5) / M; khat, hat(sigma)), w_((S)))$. Set $alpha = 0$ if _signed-integrand_, else @eq:gate-alpha. If $alpha = 0$, return $tilde(w)^"cap", khat$.
  4. Else compute $delta_"reg"$ via @eq:delta-reg, $tilde(w)_((S - M + j))^"HZ" = u + F_"GPD"^(-1)((j - delta_"reg") / M; min(khat, k_"cap"), hat(sigma))$, and return $(1 - alpha) tilde(w)^"cap" + alpha tilde(w)^"HZ"$ in original order with $khat$.
]

*Negative diagnostic remark ($khat_"safe"$ vs. $khat_"std"$).* To test whether second-order downward bias in $khat_"std"$ can be corrected from univariate weights alone, we benchmarked a composite diagnostic $khat_"safe"(z) = khat_"GMR" + max(0, 0.5 Delta_"in") + z (1 + max(khat_"GMR", 0)) / sqrt(M)$ (GPD log-spacing moment ratio plus nested half-tail shift) against Fisher re-thresholding $khat_"Fisher"(z) = khat_"std" + z (1 + max(khat_"std", 0)) / sqrt(M)$ (tracing the exact ROC of $khat_"std"$). As detailed in Section 6.4 and Appendix C, $khat_"safe"$ never systematically beats re-thresholded $khat_"std"$ at matched false-alarm rates because inner-tail variance outweighs bias correction, and univariate weight tails cannot detect silent high-dimensional failures ($khat_"pilot" < 0.60$ masking $k_0 approx 0.99$) without score-based checks such as KSD.

= Empirical Verification and Bayesian Benchmarks

A 19-test numerical verification suite confirming all analytical identities and edge cases is summarized in Appendix B.

== Experiment 1: Exact Oracle Laws, Clipping, and $M$-Cancellation

Across $"Pareto"(1, k)$ weights ($k in [0.30, 0.90]$, $S in [100, 200000]$, $R = 400$ to $2,000$; @tab:exp1), uncapped oracle bias matches @eq:exact-bias-id to ratios 0.981--1.018 ($k in [0.70, 0.90]$) and empirical variance matches @eq:oracle-var-exact to 0.917--1.058 across all $k$. Log-log slopes over $S in [500, 200000]$ confirm $S^(-(1 - k))$ midpoint-bias decay (0.297, 0.201, 0.150, 0.100 vs. 0.30, 0.20, 0.15, 0.10), while plug-in HZ-PSIS steepens RMSE slopes at $k = 0.80, 0.85, 0.90$ from 0.211, 0.154, 0.103 (capped PSIS) to 0.269, 0.226, 0.140.

#figure(
  include "../results/tables/tab1_hurwitz_verification.typ",
  caption: [Exact $"Pareto"(1, k)$ verification of Theorems 1 and 2 across $S in [500, 200000]$. Cells report B / V / F for *uncapped oracle PSIS* (empirical/exact bias ratio B, variance ratio V, $op("Bias")^2 / op("MSE")$ F); rightmost columns show fitted uncapped and max-clipped squared-bias shares.],
) <tab:exp1>

@fig:exp1 verifies $M$-cancellation and Theorem 2, Part 3. Across a 20-fold sweep $M in [100, 2000]$ at $S = 10,000$ (@fig:exp1 a; Appendix C), uncapped oracle bias stays within 0.955--1.016 of @eq:hurwitz-bias-law while SD declines as $M^(1 / 2 - k)$. In @fig:exp1 b, uncapped oracle $op("Bias")^2 / op("MSE")$ approaches $1$ (0.978 at $k = 0.80$, 0.998 at $k = 0.90$), whereas max-clipped oracle PSIS stays below $F_"cap"(k)$ ($0.963 < 0.976$ at $k = 0.80$; $0.992 < 0.994$ at $k = 0.90$). At $S = 200,000$, finite-$M$ clipping retains an $M^(1 - 2k)$ correction (ratio 9.23 at $k = 0.60$ down to 1.33 at $k = 0.90$), and @eq:v-plug overstates midpoint plug-in variance (0.232 at $k = 0.80$, 0.039 at $k = 0.90$) since $Q_M(khat; 1 / 2)$ truncates the $1 / (1 - khat)$ pole.

#figure(
  image("../results/figures/fig1_hurwitz_bias_variance.svg", width: 82%),
  caption: [(a) $M$-cancellation at $S = 10,000$: uncapped oracle $|op("Bias")| / Z$ tracks the horizontal $M$-invariant law across $20 times$ $M$, while SD declines as $M^(1 / 2 - k)$. (b) Squared-bias shares comparing uncapped oracle, max-clipped oracle, fitted uncapped midpoint, and fitted max-clipped PSIS.],
) <fig:exp1>

== Experiment 2: Phase Boundary $k^*(S; epsilon)$ and Two-Sided Concentration

Sweeping $k in [0.30, 0.94]$ across $S in [100, 100000]$ and $epsilon in {0.05, 0.10, 0.20}$ (@fig:exp2 a, @tab:exp2a), oracle RMSE crossings match theory within 0.0016 at $epsilon = 0.10$. Ungated HZ-PSIS shifts the 10% crossing outward by +0.0225 to +0.0371 over capped PSIS, but reverses at $epsilon = 0.05, S <= 2,000$ (up to $-0.0267$). Gated HZ-PSIS removes the $S = 100$ reversal (0.0000) and cuts the $S = 500$ gap fivefold ($-0.0049$) while keeping +0.0228 ($S = 50,000$) and +0.0332 ($S = 100,000$) gains at $epsilon = 0.10$. In @fig:exp2 b ($S = 2,000, R = 5,000$, $k in {0.30, 0.50, 0.70, 0.85}$), Theorem 3 records zero violations (0/40 upper, 0/33 lower, 0/24 two-sided; conservative by $5.9 times$ to $374.2 times$, median $22.0 times$ upper, $25.7 times$ lower). For fitted $|Zhat - Z| / Z$ (Appendix C), PSIS and HZ-PSIS compress 99.5th-percentile error by $5.1 times$ to $10.5 times$ at $k in {0.70, 0.85}$.

#figure(
  image("../results/figures/fig2_phase_diagram_concentration.svg", width: 82%),
  caption: [(a) Reliability frontier $k^*(S; epsilon)$ across $epsilon in {5\%, 10\%, 20\%}$. (b) Theorem 3 two-sided oracle concentration around $g(u_0)$ ($S = 2,000, R = 5,000, k in {0.70, 0.85}$): 0/40 upper, 0/33 lower, 0/24 two-sided violations, contrasted with Raw IS.],
) <fig:exp2>

#figure(
  include "../results/tables/tab3_phase_boundary.typ",
  caption: [Critical tail index $k^*(S; 0.10)$ where relative RMSE crosses 10% (0.02 $k$-grid, $R = 250$--$600$). Oracle theory matches empirical oracle within 0.0016; Gated HZ-PSIS matches capped PSIS at small $S$ and gains +0.0228 ($S = 50,000$) and +0.0332 ($S = 100,000$).],
) <tab:exp2a>

== Experiment 3: Regime-Gated HZ-PSIS, Ionides TIS, and Integrand Splitting

We benchmark all smoothers and Ionides TIS @ionides2008truncated across Exact Pareto, Shifted Gaussian ($g = Normal(0, 1)$, $p = Normal(0.5, (1 - k)^(-1))$, evaluating $Z, theta^2, tanh(theta)$), and Student-$t$ ($g = t_10, p = t_(10(1 - k))$, evaluating $Z$ and $PP_p(|theta| > 1)$) over $k in [0.30, 0.90]$ and $S in [500, 50000]$ (plus $100,000$ on Pareto; @fig:exp3, @tab:exp3):
- _Light/moderate tails ($k <= 0.60$, 39 scalar-$Z$ cells):_ Ungated HZ-PSIS worsens 36/39 cells (21/39 by $> 5\%$, up to +18.8%). Gated HZ-PSIS eliminates all $> 5\%$ penalties (0/39 $> 1.05 times$, max +4.2%, median +0.6%). TIS is competitive (median +0.9%, max +22.3% on Student-$t$ at $S = 500$).
- _Heavy tails ($k >= 0.80$, scalar $Z$):_ Gated HZ-PSIS reduces RMSE by $1.17 times$--$1.31 times$ on Pareto at $S = 50,000$ ($1.21 times$--$1.42 times$ at $S = 100,000$), $1.21 times$--$1.24 times$ on Shifted Gaussian, and $1.16 times$ on Student-$t$, whereas TIS degrades sharply (39.13% vs. 25.35% on Pareto $k = 0.90$) and Direct GPD Mean suffers pole inflation. Near $k = 0.70$, smooth gating adds a minor transition bump (3.80% vs. 3.46% on Pareto).
- _Self-normalized expectations:_ On $theta^2$, Gated HZ-PSIS beats PSIS and TIS at $k = 0.80$ (21.96% vs. 24.19%) and $k = 0.90$ (43.92% vs. 48.85%). On sign-changing $tanh(theta)$, ungated HZ-PSIS loses 28/28 cells (up to +40%); Gated HZ-PSIS removes all 28/28 losses via signed fallback, while Vehtari's integrand-specific split (`PSIS_Split`) beats weight-only PSIS in 28/28 cells.

#figure(
  image("../results/figures/fig3_hz_psis_benchmark.svg", width: 82%),
  caption: [Regime-Gated HZ-PSIS vs. capped PSIS, Ionides TIS, and ungated HZ-PSIS for $Zhat$ across Exact Pareto, Shifted Gaussian, and Student-$t$ at $k = 0.60$ and $k = 0.80$.],
) <fig:exp3>

#figure(
  include "../results/tables/tab4_hz_psis_head_to_head.typ",
  caption: [Matched relative RMSE at $S = 50,000$ ($R = 400$). For scalar $Z$ at $k >= 0.50$, Raw IS is a finite-replicate summary where population MSE is infinite. Rightmost column: Direct GPD Mean for $Z$ and Vehtari's integrand-specific split ($dagger$) for $tanh(theta)$.],
) <tab:exp3>

== Experiment 4: Diagnostic Calibration and Bayesian Benchmarks

*Negative diagnostic result (Appendix C).* At $S = 10,000, R = 1,000$, $khat_"std"$ exhibits strong finite-threshold downward bias on Student-$t$ (84.9% false-safe at $k = 0.70$; 93.6% at $S = 50,000$), yet at matched 5% false-alarm rates ($k = 0.50$), composite $khat_"safe"$ loses to re-thresholded $khat_"std"$ by 3.6--6.9 pp on Pareto and Gaussian and ties on Student-$t$, while inflating SD (0.094 to 0.105).

*Bayesian benchmarks (@fig:exp5, @tab:exp5).* At $S = 10,000$, we evaluate Rubin's Eight Schools @rubin1981estimation (standard normalized PSIS-LOO vs. 200×160 quadrature, $R = 200$, standard and high-leverage $y_1 = 48, sigma_1 = 9$) and three marginal-likelihood polishing tasks ($R = 150$: 6D logistic regression with diagonal-Hessian and $0.85^2 H^(-1)$ Laplace proposals, and 22D hierarchical Student-$t_4$ Radon @gelman2007data). On Standard Eight Schools ($EE[khat_"std"] in [0.460, 0.564]$), ungated HZ-PSIS worsens four schools by 1.9--2.6 paired SEs, while Gated HZ-PSIS eliminates every regression and matches PSIS (0.0296 vs. 0.0297). On High-Leverage Eight Schools ($EE[khat_"std"] = 1.012$ on School 1, capped fallback in 56.0% of runs), Ionides TIS degrades twofold (0.9633 vs. 0.4719), whereas Gated HZ-PSIS achieves a $1.24 times$ total LOO reduction (0.3793 vs. 0.4719, diff $-0.0926 plus.minus 0.0080$) and $1.23 times$ on School 1. On the polishing benchmarks, pilot fits ($khat_"pilot" in [0.419, 0.585]$) silently mask asymptotic $k_0 approx 0.99$ (LogReg) or infinite variance (Radon $t_4$); Gated HZ-PSIS matches PSIS on Radon $t_4$ (0.01090 vs. 0.01090) and $0.85^2 H^(-1)$ LogReg (0.01808 vs. 0.01795), with a small transition bump on Diag-Hess LogReg ($EE[khat_"std"] = 0.612$, $+0.00312 plus.minus 0.00108$).

#figure(
  image("../results/figures/fig5_real_bayesian.svg", width: 82%),
  caption: [Bayesian validation at $S = 10,000$: Rubin's Eight Schools (normalized PSIS-LOO, $R = 200$) and three marginal-likelihood polishing benchmarks ($R = 150$: 6D LogReg and 22D Radon $t_4$).],
) <fig:exp5>

#figure(
  include "../results/tables/tab5_real_bayesian.typ",
  caption: [Bayesian benchmark RMSE (nats, $S = 10,000$; $R = 200$ Eight Schools, $R = 150$ polishing). Gated-PSIS (SE) is paired HZ (Gated) $-$ PSIS (Cap) (propagating MC reference SE for LogReg/Radon).],
) <tab:exp5>

= Discussion and Conclusion

Theorems 1--4 establish a finite-sample theory for Pareto-smoothed importance sampling: an $M$-invariant negative Hurwitz-zeta bias law (Theorem 1), Beta-integrated uncapped variance and the $M^(2k - 1)$ Fréchet clipping variance law (Theorem 2), two-sided non-asymptotic concentration around $g(u_0)$ (Theorem 3), and Hall-class GPD-MLE second-order bias (Theorem 4). Regime-Gated HZ-PSIS (Algorithm 1) resolves the light-tail and sign-changing regressions of ungated debiasing while preserving heavy-tail ($1.16 times$--$1.42 times$) and High-Leverage Eight Schools LOO ($1.24 times$) gains over PSIS and Ionides TIS, while our diagnostic study shows composite univariate second-order $khat$ heuristics do not beat re-thresholded $khat_"std"$.

Four limitations remain: (1) _Oracle vs. plug-in theory:_ Theorems 1--3 address oracle PSIS on Pareto weights, leaving finite-sample plug-in Zhang-Stephens bounds under general second-order regular variation open; (2) _Approximation scope:_ Algorithm 1's degree-10 Chebyshev polynomial and $k_"eval" <= 0.96$ cap suffice for $k <= 0.90$, whereas asymptotic debiasing across all $k in (0, 1)$ needs exact Newton evaluation and $k_"eval" arrow.t 1$; (3) _Proposal breakdown:_ weight smoothing cannot rescue $k >= 1$ or slow second-order decay, where proposal adaptation @paananen2021implicitly or refitting is required; and (4) _Concentration constants:_ Theorem 3 centers on $g(u_0)$ and remains $5.9 times$--$374 times$ conservative in finite samples.

#heading(level: 1, numbering: none)[Appendix A: Proofs of Theoretical Results]

*Theorem 1.* (1) Given $u = W_((S - M))$, the $M$ upper order statistics behave as i.i.d. $"Pareto"(u, k)$ with conditional mean $u / (1 - k)$, so $EE[B_(S, M)] + (M / S) EE[u] / (1 - k) = Z$; subtracting from $EE[Zhat_"PSIS"^"oracle"(delta)]$ gives @eq:exact-bias-id. Since $P = (u / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$, $EE[u] = a EE[P^(-k)] = a B(M + 1 - k, S - M) / B(M + 1, S - M)$. (2) Analytic continuation of $sum_(m=0)^(M - 1) (m + delta)^(-s) = zeta(s, delta) - zeta(s, M + delta)$ with Euler-Maclaurin (@olver2010nist, eq. 25.11.43) gives @eq:em-expansion; strict convexity of $v mapsto v^(-k)$ gives $Q_M(k; 1 / 2) < (1 - k)^(-1)$. (3) Stirling's ratio $EE[u] = a (S / M)^k (1 + O(M^(-1)))$ and $zeta(k, 1 / 2) = (2^k - 1) zeta(k)$ yield @eq:hurwitz-bias-law and @eq:hurwitz-rel-bias. #h(1fr) $square$

*Proposition 1.* $partial_delta zeta(k, delta) = -k zeta(k + 1, delta) < 0$, $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$, and $zeta(k, 1 / 2) < 0$ yield unique $delta^*(k) in (0, 1 / 2)$, with limits from $zeta(0, delta) = 1 / 2 - delta$ and $zeta(k, 1 + delta) = (k - 1)^(-1) - psi(1 + delta) + O(1 - k)$. Substituting $zeta(k, delta^*(k)) = 0$ into @eq:em-expansion gives @eq:hz-zero-bias; strict monotonicity of $Q_M(k; delta)$ yields unique $delta_M^*(k) in (0, 1 / 2)$. #h(1fr) $square$

*Theorem 2.* (1) Conditioning on $u = P^(-k)$ gives @eq:oracle-var-exact by the Law of Total Variance. Writing $g'(p) = -(n / S)(p^(-k) - mu_<(p)) / (1 - p) - k((1 + M Q_M) / S) p^(-k - 1)$ with Beta moments $EE[P] = p_0 + O(S^(-1))$, $Var(P) = (p_0(1 - p_0) / S)(1 + O(M^(-1) + S^(-1)))$ yields @eq:oracle-var-asym (for $k = 1 / 2$, $v(u_0) = log(S / M) - 4 + o(1)$ and $S Var(g(u)) = 4 + o(1)$ cancel $\pm 4$). (2) Independence of $(W_((S - M + j)) - u) / u$ from $(u, B_(S, M))$ yields @eq:exact-fitted-var; contracting $(M u_0 / S)(k / (1 - k)^2, k / (1 - k))$ against GPD-MLE Fisher covariance @smith1987estimating gives @eq:v-plug. (3) For $T_M := Y_M^(-1 / k) = M(W_((S)) / u)^(-1 / k)$, $PP(T_M > x | u) = (1 - x / M)_+^M <= e^(-x)$, so $Y_M arrow.r^d Y = E^(-k)$ ($E tilde.op op("Exp")(1)$). Writing $L_(S, M) = (u M^k / S) Phi_(k, M)(Y_M)$ with $0 <= Phi_(k, M)(Y_M) <= C_k(1 + T_M^(1 - k))$ gives uniform integrability of $Phi_(k, M)^2$; conditioning on $u$ ($EE[(u M^k / S)^2] = S^(2k - 2)(1 + O(M^(-1)))$) and bounding the covariance via Cauchy-Schwarz (since $Var(Zhat_"PSIS"^"oracle") = o(S^(2k - 2))$ for $k > 1 / 2$) proves @eq:clipped-var-law and @eq:clipped-share-limit. #h(1fr) $square$

*Theorem 3.* (1) Multiplying $zeta(1 - h) = -h^(-1) + gamma_E + O(h)$ by $2^(1 - h) - 1 = 1 - 2 h log 2 + O(h^2)$ yields @eq:pole-expansion; taking logs of $(1 - (2 log 2 + gamma_E) h + O(h^2)) e^(-h log S) = epsilon$ (remainders $O(M^(-1)) = o((log S)^(-3))$) gives @eq:kstar-derivation. (2) Splitting $Zhat - g(u_0) = (B_(S, M) - EE[B_(S, M) | u]) + (g(u) - g(u_0))$ at $theta in (0, 1)$, Sanov-Chernoff @boucheron2013concentration bounds $\{g(u) - g(u_0) > theta t\} = \{op("Bin")(S, p^*) >= M + 1\}$ by $exp(-S D_"KL"(p_1 || p^*))$. Since decreasing density on $[1, u]$ implies $u - mu_<(u) > (u - 1) / 2 >= op("SD")_<(u)$ (Popoviciu), $v'(u) > 0$, so $v(u) <= v(u^*)$ and conditional Bernstein yields @eq:psis-concentration; $1 <= W_((i)) <= u$ yields @eq:extreme-sandwich. For the lower tail, $Zhat >= g(1)$; partitioning $\{u < u_*\}, \{u > u_"hi"\}, \{u_* <= u <= u_"hi"\}$ and applying one-sided Bernstein (@boucheron2013concentration, Theorem 2.9) with $mu_<(u) - Y_i <= mu_<(u_"hi") - 1$ gives @eq:psis-lower-concentration. Setting $u_"hi" = u^*$ combines both tails to $4 exp(-c t^2 / V_"oracle")$. #h(1fr) $square$

*Theorem 4.* (1) Substituting $Psi(x) = (x^(rho - k) - 1) / (k rho)$ into @drees2004maximum (eq. 10) evaluates $(1 + k)^2 k^(-1) integral_0^1 [x^k - (2k + 1) x^(2k)] Psi(x) dif x = -(k - rho)(1 + k) / (k(1 + rho)(1 + k + rho))$, proving @eq:gpd-2nd-bias for $rho != k$; for $rho = k$, subtracting $u$ cancels the shift (or leaves $o_p(M^(-1 / 2))$ score perturbation). (2) Expanding $PP(|X| > x)$ for $X tilde.op t_n$ in $W(x) prop x^(n - m)[1 + (n(n + 1) - m(m + 1)) x^(-2) / 2 + O(x^(-4))]$ gives positive $x_0^(-2)$ coefficient $(n - m)(m + 2(n + 1) / (n + 2)) / 2$ with $rho = 2 / n, A(t) > 0$. For shifted Gaussian, $L = c_0 + (k / 2) theta^2 + b theta$ and Mills ratio $-dif log overline(F) / dif theta = theta + theta^(-1) + O(theta^(-3))$ yield @eq:gauss-keff. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Implementation Details and Numerical Verification]

*Chebyshev approximation and baselines.* A degree-10 Chebyshev polynomial for $g(k) = delta^*(k) / (1 - k)$ on $[0, 0.995]$ ($c_(0..10) = (+0.65752321, +0.20234519, +0.06225501, +0.02542046, +0.01206707, +0.00632740, +0.00355059, +0.00207678, +0.00122682, +0.00069100, +0.00031244)$) achieves $|hat(delta)_"Cheb"(k) - delta^*(k)| <= 7.5 times 10^(-5)$ over 50,000 grid points (max $7.426 times 10^(-5)$ near $k = 0.0201$), leaving $< 10^(-3)$ relative bias residual for $k <= 0.90$ ($7.9 times 10^(-4)$ at $k = 0.70$, $4.9 times 10^(-3)$ at $k = 0.90$, $1.5 times 10^(-2)$ at $k = 0.96$), with Newton fallback above $0.995$. In Experiment 3, *HZ-PSIS (Analytic)* rescales midpoint exceedances toward $(1 - lambda) overline(q)_"mid" + lambda hat(sigma) / (1 - k_"eval")$, and *Direct GPD Mean* replaces the tail sum by $M(u + hat(sigma) / (1 - k_"eval"))$ ($k_"eval" = min(khat, 0.96)$).

*19-test verification suite.* All identities and edge cases pass 19 tests: Rényi spacing-moment variance (2.589125 at $S = 2, M = 1, k = 0.75$; 283.7771 / 2983.36 at $S = 3, M = 1, k = 0.99, 0.999$), Law of Total Variance at $n = 1$ ($S = 200,000, M = 199,998, k = 0.002$), small-$k$ Gamma lower bound ($k = 10^(-11)$), Fréchet clipping variance and $k <= 1 / 2$ zero share limit, log-shape frontier ($epsilon = 10^(-30)$), shifted-Pareto translation invariance, $10^(plus.minus 18)$ scale equivariance, normalized PSIS-LOO, two-sided concentration ($n = 0$ and floor $g(1)$), Vehtari integrand splitting, single-pass Zhang-Stephens grid reuse, and degenerate inputs.

#heading(level: 1, numbering: none)[Appendix C: Auxiliary Sweeps and Diagnostic Calibration]

*Twenty-fold $M$-cancellation sweep and fitted tail quantiles.* Across $M in {100, 300, 1000, 2000}$ at $S = 10,000$ ($R = 1,200$; @fig:exp1 a), uncapped oracle bias matches @eq:hurwitz-bias-law to 0.955--1.016 and Beta-integrated variance to 0.929--1.072; finite-$M$ oracle debiasing cuts RMSE up to $20.0 times$ at $k = 0.90, M = 2,000$, while ungated fitted HZ-PSIS cuts RMSE $1.44 times$ there but worsens $k = 0.60$ for $M >= 300$. For fitted-estimator two-sided relative error $|Zhat - Z| / Z$ at $S = 2,000$ ($R = 5,000$), PSIS and HZ-PSIS compress the 99.5th-percentile tail by $5.1 times$ to $10.5 times$ over Raw IS at $k in {0.70, 0.85}$.

*Diagnostic calibration and matched-false-alarm ROC ($S = 10,000, R = 1,000$).* Standard $khat_"std"$ is nearly unbiased on Exact Pareto (0.500, 0.688, 0.786 at $k = 0.50, 0.70, 0.80$), shifts from upward to downward bias on Shifted Gaussian (0.534 at $k = 0.50$; 0.671 with 62.3% false-safe at $k = 0.70$; 0.743 with 31.7% false-safe at $k = 0.80$), and underestimates Student-$t$ (0.604 with 84.9% false-safe at $k = 0.70$; 93.6% at $S = 50,000$). Sweeping $z in [-2.0, 2.5]$ in $khat_"Fisher"(z)$ with paired bootstrap SEs ($B = 2,000$), re-thresholded $khat_"std"$ beats composite $khat_"safe"$ at 5% false alarms ($k = 0.50$) on Pareto ($27.70\%$ vs. $34.56\%$, $-6.86 plus.minus 1.96$ pp) and Gaussian ($51.84\%$ vs. $55.48\%$, $-3.64 plus.minus 1.97$ pp), ties on Student-$t$ ($48.40\%$ vs. $48.26\%$, $+0.14 plus.minus 2.23$ pp), and wins on all three families at 10% false alarms (by 1.04--4.18 pp), 1% false alarms, and near the boundary ($k = 0.65$ vs. $0.75$).

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
