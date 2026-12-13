#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling",
  subtitle: "How the tail length and sample maximum affect bias and variance",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Pareto-smoothed importance sampling (PSIS) replaces the largest $M$ of $S$ weights with fitted quantiles. How much does increasing $M$ help? For independent Pareto weights with scale $a$ and known shape $0 < k < 1$, uncapped midpoint smoothing has leading bias $a (2^k - 1) zeta(k) S^(k - 1) < 0$, independent of $M$. For $k > 1 / 2$, its variance falls as $Theta(S^(2k - 2) M^(1 - 2k))$. Capping at the sample maximum introduces Fréchet fluctuations of variance order $S^(2k - 2)$. We derive two-sided bounds around a conditional mean and use a zero of the Hurwitz zeta function to correct the oracle bias.

    With fitted tails, the correction raised RMSE in 36 of 39 light-tail evidence comparisons, all 28 signed-integrand comparisons and three simulated polishing tasks at $S = 10,000$. A gate limits these losses. It reduced RMSE by a factor of up to $1.42$ on heavy Pareto tails and $1.24$ on high-leverage Eight Schools leave-one-out prediction. At $k = 0.70$ it sometimes raised RMSE by over 10%. A second-order diagnostic showed no consistent advantage over changing the cutoff for the standard shape estimate.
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

Importance sampling (IS) estimates $Z = integral ptilde(theta) dif theta$ and $mu = EE_p [h(theta)]$ from draws $theta_1, dots, theta_S tilde.op g$ with weights $W_s = ptilde(theta_s) / g(theta_s)$ @geweke1989bayesian @tokdar2010importance @owen2013monte. Applications include leave-one-out cross-validation (LOO-CV) @gelfand1992model @vehtari2017practical @magnusson2019bayesian, variational inference polishing @yao2018yes @dhaka2021challenges, importance-weighted autoencoders @burda2016importance, and SMC @kong1994sequential @chopin2020introduction. Suppose the weight tail is regularly varying, with $macron(F)(w) = PP(W > w) = L(w) w^(-1 / k)$ for $k > 0$ and slowly varying $L$. For $k > 1 / 2$ (and depending on $L$ at $k = 1 / 2$), weight variance diverges and raw IS suffers single-draw spikes @nagaev1979large @peruggia1997variability @epifani2008case @koopman2009testing.

Pareto-Smoothed Importance Sampling (PSIS) @vehtari2024psis fits a generalized Pareto distribution (GPD) @pickands1975statistical @balkema1974residual to the largest $M$ exceedances via empirical Bayes @zhang2009new, replaces them with midpoint GPD quantiles at $p_j = (j - 1 / 2) / M$, and caps smoothed weights at $W_((S))$. We use $M = min(floor(S / 5), floor(3 sqrt(S)))$. In Bayesian workflows using Stan @carpenter2017stan, ArviZ @kumar2019arviz and _loo_ @vehtari2017practical, $khat$ measures tail behavior while split-$Rhat$ @vehtari2021rank measures chain convergence. Vehtari et al. @vehtari2024psis proved consistency for $k < 1$, derived $S^(k - 1)$ bias scaling (Section 3.2.3), and calibrated $k^*(S) = min(1 - 1 / log_10 S, 0.7)$, while non-asymptotic IS theory @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance addressed only *unsmoothed* IS.

The choice of plotting position and the cap affect different parts of the error. For an exact Pareto law, Theorem 1 identifies the coefficient of the midpoint bias. Proposition 1 gives two offsets. One cancels the leading term and the other removes the entire oracle bias at finite $M$. Theorem 2 quantifies the variance cost of clipping. Theorem 3 bounds both tails around $g(u_0)$ and gives the oracle bias frontier near $k = 1$.

For fitted tails we specialize the likelihood limit of @drees2004maximum to Hall's class. We then compare a gated correction with capped PSIS and Ionides truncation @ionides2008truncated in simulations, Eight Schools @rubin1981estimation and Bayesian evidence estimation @gelman2007data.

= Related Work

*IS diagnostics and weight modification.* Classical $ESS = (sum W_s)^2 / sum W_s^2$ @kong1994sequential @martino2017effective can give a misleading measure of precision under infinite weight variance @elvira2022rethinking. Non-asymptotic raw-IS bounds tie sample size to $KL(p || g)$ and $chi^2$ divergence @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance. Defensive mixtures @hesterberg1995weighted @owen2000safe and adaptive proposals @bugallo2017adaptive @paananen2021implicitly alter $g$. When $g$ is fixed, Ionides @ionides2008truncated analyzed hard truncation (TIS), Koopman et al. @koopman2009testing, Peruggia @peruggia1997variability, and Epifani et al. @epifani2008case studied tail-index testing, and Vehtari et al. @vehtari2017practical @vehtari2024psis introduced GPD tail smoothing.

*Extreme value theory and second-order regular variation.* Peaks-over-threshold inference rests on Pickands-Balkema-de Haan @balkema1974residual @pickands1975statistical and regular variation @bingham1987regular @embrechts1997modelling, with GPD fitting via PWM @hosking1987parameter, MLE @smith1987estimating @davison1990models @grimshaw1993computing @drees2004maximum, and empirical Bayes @zhang2009new. Second-order regular variation @hill1975simple @hall1982simple @dehaan1996generalized motivates reduced-bias estimators @fragaalves2003new @peng1998asymptotically @caeiro2005direct @dehaan2006extreme @gomes2015extreme. We apply the normalized-excess GPD-MLE asymptotics of Drees, Ferreira, and de Haan @drees2004maximum directly to Bayesian ratio families.

= Estimator Taxonomy and Exact Hurwitz-Zeta Bias Law

Let $W_1, dots, W_S tilde.op^"i.i.d." F$ be positive weights with finite mean $Z = EE[W]$ and order statistics $W_((1)) <= dots <= W_((S))$. Fix $M in {1, dots, S - 1}$, $p_0 = M / S$, threshold $u = W_((S - M))$, lower sum $B_(S, M) = S^(-1) sum_(i=1)^(S - M) W_((i))$, and exceedances $X_j = W_((S - M + j)) - u >= 0$. For $delta in (0, 1)$, set $p_j(delta) = (j - delta) / M$ ($1 - p_j(delta) = (M - j + delta) / M$, $j = 1, dots, M$). We distinguish:
1. *Uncapped Pareto Oracle PSIS*, $Zhat_"PSIS"^"oracle"(delta)$: on exact $"Pareto"(a, k)$ weights ($macron(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, $k in (0, 1)$, $Z = a / (1 - k)$), sets $tilde(W)_((S - M + j)) = u (1 - p_j(delta))^(-k)$ uncapped:
   $
     Zhat_"PSIS"^"oracle"(delta) = B_(S, M) + M / S Q_M(k; delta) u, quad Q_M(k; delta) := 1 / M sum_(m=0)^(M - 1) ((m + delta) / M)^(-k).
   $ <eq:oracle-psis>
2. *Sample-Maximum-Clipped PSIS*, $Zhat_"PSIS"^"cap"(delta)$: caps smoothed weights at $W_((S))$, separating *clipped oracle* $Zhat_"PSIS"^"oracle, cap"(1 / 2)$ from *standard fitted PSIS* $Zhat_"PSIS"^"cap"(1 / 2)$ (Zhang-Stephens fit with weakly informative prior shrinkage).
3. *Fitted Uncapped Midpoint PSIS*, $Zhat_"PSIS"^"uncap"(1 / 2)$: identical fit at $delta = 1 / 2$ without capping.
4. *Hurwitz-Zeta Debiased PSIS (HZ-PSIS)*: uses SE-regularized $delta_"reg"(khat, M)$ (Algorithm 1), uncapped or capped, with two additional comparisons in Appendix B, rescaling midpoint excesses and integrating the fitted tail mean.

Recall $zeta(s, a) = sum_(n=0)^infinity (n + a)^(-s)$ continues meromorphically to $bb(C) without {1}$ with residue $1$ at $s = 1$ and satisfies $zeta(s, 1 / 2) = (2^s - 1) zeta(s) < 0$ for $s in (0, 1)$ @apostol1976introduction @olver2010nist.

#theorem(title: "Exact Finite-Sample Hurwitz-Zeta Bias Law for Uncapped Oracle PSIS")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(a, k)$ ($macron(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, equivalently $c w^(-1 / k)$ with $a = c^k > 0$) with $k in (0, 1)$, $1 <= M < S$, and $delta in (0, 1)$. Then:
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
  3. *(Leading-order $M$-cancellation at $delta = 1 / 2$)* For fixed $k in (0, 1)$, as $M -> infinity$ with $M / S -> 0$, the factors $M^1 dot M^(-k) dot M^(k - 1) = 1$ cancel, yielding
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2)) = a (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0,
     $ <eq:hurwitz-bias-law>
     $
       (op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))) / Z = (1 - k) (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0.
     $ <eq:hurwitz-rel-bias>
]

Replacing the random threshold probability by $p_0$ puts the largest midpoint at survival probability $p_0 / (2 M) = 1 / (2 S)$, so $M$ cancels. Theorem 1 requires an exact $"Pareto"(a, k)$ tail. On shifted Pareto $W = b + Y$, oracle replacement $u Q_M$ adds bias $b (M / S)(Q_M - 1)$, exceeding $S^(k - 1)$ when $M = S^gamma$ ($k < gamma < 1$).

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
     with a quadrature correction of relative order $O(M^(-(1 - k)))$ and a body correction of order $O((M / S)^(2k - 1))$ for $k in (1 / 2, 1)$ (exact/asymptotic is 0.32, 0.45, 0.55 at $k = 0.90$, $S = 10^4, 10^6, 10^8$).
  2. *(Plug-In Fisher Contraction & Bias Dominance)* For a scale-equivariant tail rule based only on the threshold and exceedances on an exact Pareto tail with $H = M^(-1) sum_(j=1)^M tilde(W)_((S - M + j)) / u$ and $EE[H^2] < infinity$,
     $
       Var(Zhat_"PSIS"^"fit") = n / S^2 EE[v(u)] + p_0^2 EE[u^2] Var(H) + Var(g(u) + p_0 u (EE[H] - Q_M)).
     $ <eq:exact-fitted-var>
     For the integrated GPD mean, linearizing $u + hat(sigma) / (1 - khat)$ via GPD-MLE Fisher covariance yields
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

Evaluating @eq:clipped-share-limit via $Y = E^(-k)$ gives $F_"cap"(k) = 0.902, 0.945, 0.976, 0.987, 0.994$ at $k = 0.60, 0.70, 0.80, 0.85, 0.90$ (proof in Appendix A). *Remark 1 (Hall's Optimal Tail-Length Order).* On shifted Pareto $W = a + Y$ ($rho = k$), subtracting the threshold removes the shift $a$. On the non-degenerate Hall subclass @hall1982simple @dehaan1996generalized,
$
  macron(F)(w) = c w^(-1 / k) (1 + d w^(-rho / k) + o(w^(-rho / k))), quad k in (1 / 2, 1), quad rho > 0, quad rho != k, quad d != 0,
$ <eq:hall-class>
if the residual squared misspecification bias is $Theta((M / S)^(2(1 - k + rho)))$ and the variance is $Theta(S^(2k - 2) M^(1 - 2k))$, balancing them gives $M_"opt"(S) asymp S^((2 rho) / (1 + 2 rho))$ and RMSE $Theta(S^(-(1 - k + rho) / (1 + 2 rho)))$ (exponent gain $rho (2k - 1) / (1 + 2 rho) > 0$ over $S^(-(1 - k))$). This calculation assumes both rates. It does not establish optimality for a fitted smoother.

= Oracle Bias Frontier and Two-Sided Non-Asymptotic Concentration

#theorem(title: "Uniform Near-Pole Oracle Bias Frontier and Two-Sided Concentration")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $Z = (1 - k)^(-1)$, $n = S - M - 1$ and $M = c_M S^gamma$ ($0 < gamma < 1$, rounded to an integer with $1 <= M < S$).
  1. *(Near-Pole Relative-Bias Frontier)* Put $h = 1 - k$. As $h arrow.b 0$,
     $
       h (2^(1 - h) - 1) zeta(1 - h) = -1 + (2 log 2 + gamma_E) h + O(h^2), quad gamma_E approx 0.5772.
     $ <eq:pole-expansion>
     Assume there is a unique solution $k^*(S; epsilon) = 1 - h^*(S; epsilon)$ to $|op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))| / Z = epsilon$. As $S -> infinity$, uniformly for $(epsilon, c_M)$ in compact subsets of $(0, 1) times (0, infinity)$,
     $
       h^*(S; epsilon) = (log(1 / epsilon)) / (log S + 2 log 2 + gamma_E) + O((log S)^(-3)) = (log_10(1 / epsilon)) / (log_10 S) + O((log S)^(-2)).
     $ <eq:kstar-derivation>
     At $epsilon = 0.10$, $1 - 1 / log_10 S$ is the first-order approximation corresponding to the uncapped rule of @vehtari2024psis (capped at $0.7$ in practice). Neither this oracle frontier nor a fitted RMSE crossing is a conditional risk guarantee given $khat$.
  2. *(Two-Sided Concentration around $g(u_0)$)* Write $g(u) = EE[Zhat_"PSIS"^"oracle"(delta) | u]$, $u_0 = (S / M)^k$, $p_0 = M / S$, $p_1 = (M + 1) / S$, and $D_"KL"(q || p) = q log(q / p) + (1 - q) log((1 - q) / (1 - p))$ with the continuous endpoint convention $0 log 0 = 0$.
     - *(Upper Tail)* Put $D = Zhat_"PSIS"^"oracle"(delta) - g(u_0)$ and $b = S (1 - theta) t$. For $t > 0, theta in (0, 1)$, let $u^* > u_0$ solve $g(u^*) - g(u_0) = theta t$ ($p^* = (u^*)^(-1 / k) < p_0 < p_1$). Then
       $
         PP(D > t) <= exp(-S D_"KL"(p_1 || p^*)) + exp( - (b^2) / (2 n v(u^*) + (2 / 3) b (u^* - 1)) ).
       $ <eq:psis-concentration>
       Moreover, the deterministic order-statistic sandwich $n / S + (1 + M Q_M) u / S <= Zhat_"PSIS"^"oracle"(delta) <= (S - M + M Q_M) u / S$ gives
       $
         PP(D > t) <= PP(op("Bin")(S, u_"sand"^(-1 / k)) >= M + 1) <= binom(S, M + 1) u_"sand"^(-(M + 1) / k) = O(t^(-(M + 1) / k)),
       $ <eq:extreme-sandwich>
       where $u_"sand" = S (g(u_0) + t) / (S - M + M Q_M)$.
     - *(Lower Tail)* Deterministically $Zhat_"PSIS"^"oracle"(delta) >= g(1) = (S - M + M Q_M) / S$, so $PP(Zhat - g(u_0) < -t) = 0$ for $t >= g(u_0) - g(1)$. For $0 < t < g(u_0) - g(1)$, $theta in (0, 1)$, $u_"hi" > u_0$ ($p_"hi" = u_"hi"^(-1 / k) < p_0$), and $u_* in (1, u_0)$ solving $g(u_0) - g(u_*) = theta t$ ($p_* = u_*^(-1 / k)$),
       $
         PP(D < -t) &<= exp(-S D_"KL"(p_0 || p_*)) + exp(-S D_"KL"(p_1 || p_"hi")) \
         &quad + exp( - (b^2) / (2 n v(u_"hi") + (2 / 3) b (mu_<(u_"hi") - 1)) ),
       $ <eq:psis-lower-concentration>
       The same lower-tail probability is also bounded above by $PP(op("Bin")(S, u_"sand,lo"^(-1 / k)) <= M)$ for $u_"sand,lo" := (S(g(u_0) - t) - n) / (1 + M Q_M)$.
     - *(Moderate Deviations)* Setting $u_"hi" = u^*$ yields $PP(|Zhat_"PSIS"^"oracle"(delta) - g(u_0)| > t) <= 4 exp(-c t^2 / V_"oracle")$ for $t / sqrt(V_"oracle") -> infinity, t = o(p_0 u_0)$. Here $V_"oracle"$ is @eq:oracle-var-exact and $c > 0$ depends on fixed $k, delta, theta$. For $1 / 2 < k < 1$ and $t / S^(k - 1) -> infinity$, the raw mean has upper-tail probability asymptotic to $S^(1 - 1 / k) t^(-1 / k)$ around $Z$ @nagaev1979large.
]

The raw Pareto mean has finite variance for $k < 1 / 2$. At the boundary the uncapped oracle standard deviation is of order $sqrt(log(S / M) / S)$. Above it, the squared midpoint bias eventually dominates the uncapped variance. The crossing $k^*(S; epsilon)$ depends on the chosen bias tolerance. The moment boundary stays at $1 / 2$.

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
     For $A(t) > 0$ and $lambda > 0$ the limiting shift is negative for $k > rho$ and positive for $rho > k$. When $rho = k$ an exact translation cancels in every exceedance. The limit concerns the regular likelihood root. It gives no expectation expansion for the Zhang–Stephens estimate with prior shrinkage.
  2. *(Canonical Ratio Families)*
     - *Student-$t$ ratio* ($g = t_n, p = t_m, m = n(1 - k)$): satisfies @eq:u-hall with $rho = 2 / n$ and $A(t) > 0$ (negative asymptotic bias for $k > 2 / n$).
     - *Shifted/scaled Gaussian ratio* ($g = Normal(0, 1), p = Normal(mu_p, (1 - k)^(-1)), b = mu_p (1 - k)$): outside Hall's class, with local reciprocal hazard slope ($L = log w -> infinity$)
       $
         k_"eff"(w) := -(dif log w) / (dif log macron(F)(w)) = k + (|b| k) / sqrt(2 k L) + (b^2 - k^2) / (2 L) + O(L^(-3 / 2)),
       $ <eq:gauss-keff>
       The expansion describes the dominant Gaussian tail as $L -> infinity$. At the experimental thresholds both wings contribute, so the change from upward bias at $k = 0.50$ to downward bias at $k in [0.70, 0.80]$ has only a qualitative explanation here.
]

== When to apply the offset

The offset moves the largest plotting position closer to one. This can reduce bias when large weights account for much of the mean, but it also makes the estimate more sensitive to uncertainty in $khat$. We shrink the offset toward the midpoint using $s = (1 + khat) / sqrt(M)$, $r = max(1 - khat, 0) / (1.5 s)$ and $lambda = r^2 / (1 + r^2)$. For $0 < khat < 1$ we use
$
  delta_"reg"(khat, M) = (1 - lambda) dot 1 / 2 + lambda dot hat(delta)_"Cheb"(max(0, min(khat, 1 - 0.5 s))),
$ <eq:delta-reg>
The offset uses the argument in @eq:delta-reg. Only the GPD quantiles of the corrected arm use $k_"eval" = min(khat, 0.96)$. The gate depends on $k_"lcb" = khat - 0.5 s$, with $k_"gate" = 0.68$ and $w_"gate" = 0.12$.
$
  alpha(khat, M) = cases(
    0 & "if " khat <= 0 " or " khat >= 1 " or " k_"lcb" <= k_"gate",
    3 u^2 - 2 u^3 & "with " u = min((k_"lcb" - k_"gate") / w_"gate", 1) " otherwise,"
  )
$ <eq:gate-alpha>
The gate begins to open at $khat approx 0.71$ for $S = 50,000$ and $0.76$ for $S = 2,000$. It opens fully at $k_"lcb" >= 0.80$ provided $khat < 1$. These tuning constants were fixed for the comparisons. We did not test their sensitivity on independent families.

For sign-changing integrands we set the gate to zero in the signed fallback. A separate estimator @vehtari2024psis smooths $w h_+$, $w h_-$ and $w$ independently, then divides the difference of the first two sums by the third. We also compare Ionides truncation @ionides2008truncated, $tilde(w)_i = min(w_i, sqrt(S) macron(w))$. For the Student-$t$ experiment, $n = 10$, $rho = 0.2$ and $M asymp sqrt(S)$ give $sqrt(M) A(S / M) asymp S^(0.15) -> infinity$. Theorem 4's finite-$lambda$ limit does not cover this experiment.

#algorithm(title: "Regime-Gated Hurwitz-Zeta Debiased PSIS (Gated HZ-PSIS)")[
  The inputs are positive weights $w_1, dots, w_S$ and a flag for signed integrands. We use $c_"reg" = 1.5$ and $k_"cap" = 0.96$.
  1. Set $M = min(floor(0.2 S), floor(3 sqrt(S)))$. The fit requires at least five tail observations, hence $S >= 25$. If $M < 5$ or $M >= S$, return $w$ with $khat = 0$ to mark an unavailable fit.
  2. Sort stably and set $u = w_((S - M))$, $x_j = w_((S - M + j)) - u$. If $x_M <= 0$, return $w$ with $khat = 0$. Fit the Zhang–Stephens model to $x_j / x_M$ as in Appendix B. Use $khat = (M khat_"raw" + 5) / (M + 10)$ and $hat(sigma) = tilde(sigma) x_M$. If $hat(sigma) <= 0$, return $w$ and the fitted shape.
  3. Compute $tilde(w)_((S - M + j))^"cap" = min(u + F_"GPD"^(-1)((j - 0.5) / M; khat, hat(sigma)), w_((S)))$. Set $alpha = 0$ if _signed-integrand_, else @eq:gate-alpha. If $alpha = 0$, return $tilde(w)^"cap", khat$.
  4. Else compute $delta_"reg"$ via @eq:delta-reg, $tilde(w)_((S - M + j))^"HZ" = u + F_"GPD"^(-1)((j - delta_"reg") / M; min(khat, k_"cap"), hat(sigma))$, and return $(1 - alpha) tilde(w)^"cap" + alpha tilde(w)^"HZ"$ in original order with $khat$.
]

The blend preserves positivity, rank order and scale equivariance. The body weights stay unchanged. For evidence we average the blended weights on their original scale. For a self-normalized expectation we divide the weighted sum of integrand values by the sum of the blended weights.

Let $A = sum_i tilde(w)_i^"cap"$ and $B = sum_i tilde(w)_i^"HZ"$. In the normalized blend, the fraction of total mass from the offset arm is
$
  (alpha B) / ((1 - alpha) A + alpha B).
$
Normalizing each arm first would give the offset arm weight $alpha$. For $0 < alpha < 1$ the two coefficients differ whenever $A != B$. All gated comparisons use Algorithm 1 on the original scale.

== Tail diagnostics

We classify finite fits independently of the gate. A fitted shape $khat < 0.5$ implies finite variance under the fitted GPD. For $0.5 <= khat < 0.7$ the fitted variance is infinite, and for $khat >= 0.7$ we flag the estimate as unreliable. These fixed cutoffs serve a different purpose from the sample-size rule in the introduction. If the tail is too short or all excesses vanish, the zero returned in Algorithm 1 marks a missing diagnostic and carries no information about tail shape.

#algorithm(title: "Nested-tail diagnostics")[
  1. From the unshrunk fit compute $T_j = log(1 + khat_"raw" X_j / hat(sigma))$ when $khat_"raw" > 10^(-4)$ and $hat(sigma) > 0$. Write $m_r = M^(-1) sum_(j=1)^M T_j^r$. Use $khat_"GMR" = m_2 / (2 m_1)$ when $m_1 > 10^(-12)$. Otherwise use $khat_"raw"$.
  2. Refit without shrinkage above the inner threshold with $M_"in" = max(20, floor(M / 2))$ when $M_"in" < M - 2$. Set $Delta_"in" = khat_"inner" - khat_"raw"$, or zero if the refit is unavailable. The point estimate is $khat_"2nd" = khat_"GMR" + Delta_"in" / 2$.
  3. Write $b(x) = (1 + max(x, 0)) / sqrt(M)$. Compare $khat_"safe"(z) = khat_"GMR" + max(0, Delta_"in" / 2) + z b(khat_"GMR")$ with $khat_"Fisher"(z) = khat_"std" + z b(khat_"std")$, where $khat_"std" = khat$. We use $z = 1$ for both scores unless we vary the cutoff.
]

For the sweep in Appendix C, testing $khat_"Fisher"(z) >= 0.7$ amounts to testing $khat_"std" >= (0.7 - z / sqrt(M)) / (1 + z / sqrt(M))$. The Fisher adjustment moves the cutoff along the standard diagnostic's ROC curve. Neither score gives a calibrated confidence bound.

= Empirical Verification and Bayesian Benchmarks

== Experiment 1: Exact Oracle Laws, Clipping, and $M$-Cancellation

Across $"Pareto"(1, k)$ weights ($k in [0.30, 0.90]$, $S in [100, 200000]$; @tab:exp1), uncapped oracle bias matches @eq:exact-bias-id (ratios 0.981 to 1.018 for $k in [0.70, 0.90]$) and variance matches @eq:oracle-var-exact (0.917 to 1.058). Log-log bias slopes over $S in [500, 200000]$ are 0.297, 0.201, 0.150, 0.100 vs. theory 0.30, 0.20, 0.15, 0.10; plug-in HZ-PSIS steepens RMSE slopes at $k = 0.80, 0.85, 0.90$ from 0.211, 0.154, 0.103 to 0.269, 0.226, 0.140.

#figure(
  include "../results/tables/tab1_hurwitz_verification.typ",
  caption: [Exact $"Pareto"(1, k)$ verification of Theorems 1 and 2 across $S in [500, 200000]$. Cells report B / V / F for *uncapped oracle PSIS* (empirical/exact bias ratio B, variance ratio V, $op("Bias")^2 / op("MSE")$ F); rightmost columns show fitted uncapped and max-clipped squared-bias shares.],
) <tab:exp1>

At fixed $S = 10,000$, increasing $M$ from 100 to 2,000 leaves the observed bias between 0.955 and 1.016 times @eq:hurwitz-bias-law (@fig:exp1). The asymptotic formulas converge more slowly for variance. The empirical plug-in ratios to the Fisher prediction are 0.232 at $k = 0.80$ and 0.039 at $0.90$. Each midpoint quantile stays finite even at shape one, where the integrated mean has a pole.

At $S = 200,000$, the uncapped squared-bias shares reach 0.978 and 0.998 at $k = 0.80$ and $0.90$. For $k = 0.60, 0.70, 0.80, 0.85, 0.90$, clipped oracle variance is still 9.2, 3.2, 1.5, 1.4 and 1.3 times @eq:clipped-var-law. The uncapped variance contributes at relative order $M^(1 - 2k)$. At $k = 0.70$ the clipped squared-bias share (0.844) even exceeds the uncapped share (0.834). The expression in @eq:clipped-share-limit gives a limit, with no finite-sample ordering.

#figure(
  image("../results/figures/fig1_hurwitz_bias_variance.svg", width: 82%),
  caption: [(a) $M$-cancellation at $S = 10,000$: uncapped oracle $|op("Bias")| / Z$ tracks the horizontal $M$-invariant law across $20 times$ $M$, while SD declines as $M^(1 / 2 - k)$. (b) Squared-bias shares comparing uncapped oracle, max-clipped oracle, fitted uncapped midpoint, and fitted max-clipped PSIS.],
) <fig:exp1>

== Experiment 2. RMSE crossings and concentration

We varied $k in [0.30, 0.94]$, $S in [100, 100000]$ and $epsilon in {0.05, 0.10, 0.20}$ (@fig:exp2, @tab:exp2a). At 10% relative RMSE, empirical oracle crossings lie within 0.0016 of the theoretical roots. Subtracting the capped PSIS crossing from the gated crossing gives $-0.0001$, $-0.0013$, $-0.0012$, $+0.0037$, $+0.0228$ and $+0.0332$ in order of increasing $S$. We interpolated across a grid with spacing 0.02. The digits describe the interpolation, with no uncertainty intervals for the crossings.

For each of four shapes we examined 30 thresholds at $S = 2,000$ with $R = 5,000$ replicates. Restricting to positive empirical frequencies and bounds below one leaves 40 upper, 33 lower and 24 two-sided comparisons. No point estimate exceeded its bound. The bounds were 5.9 to 374.2 times the corresponding frequencies. Zero observed events cannot resolve probabilities far below $1 / R$.

#figure(
  image("../results/figures/fig2_phase_diagram_concentration.svg", width: 82%),
  caption: [(a) Empirical RMSE crossings at 5%, 10% and 20%. (b) Oracle deviations around $g(u_0)$ for $k in {0.70, 0.85}$. The raw upper tail uses $Z$ as its center. The two curves therefore measure different events.],
) <fig:exp2>

#figure(
  include "../results/tables/tab3_phase_boundary.typ",
  caption: [Critical tail index $k^*(S; 0.10)$ where relative RMSE crosses 10% (0.02 $k$-grid, $R = 250$--$600$). Oracle theory matches empirical oracle within 0.0016; Gated HZ-PSIS is close to capped PSIS at small $S$ and gains +0.0228 ($S = 50,000$) and +0.0332 ($S = 100,000$).],
) <tab:exp2a>

== Experiment 3: Regime-Gated HZ-PSIS, Ionides TIS, and Integrand Splitting

We benchmark all smoothers and Ionides TIS @ionides2008truncated across Exact Pareto, Shifted Gaussian ($g = Normal(0, 1)$, $p = Normal(0.5, (1 - k)^(-1))$, evaluating $Z, theta^2, tanh(theta)$), and Student-$t$ ($g = t_10, p = t_(10(1 - k))$, evaluating $Z$ and $PP_p(|theta| > 1)$) over $k in [0.30, 0.90]$ and $S in [500, 50000]$ (plus $100,000$ on Pareto; @fig:exp3, @tab:exp3).

For $k <= 0.60$, the ungated offset raised scalar RMSE in 36 of 39 cells. In 21 cells the increase exceeded 5%, with a maximum of 18.8%. Gating reduced the median increase to 0.6% and the maximum to 4.2%. TIS had a median increase of 0.9% and a maximum of 22.3% on Student-$t$ at $S = 500$.

At $k = 0.70$, the gate raised Pareto RMSE by 9.7% at $S = 50,000$ (3.80% versus 3.46% relative RMSE) and 12.6% at $S = 100,000$. The paired differences in RMSE on the original scale were $0.01115 plus.minus 0.00243$ and $0.01122 plus.minus 0.00278$ (one SE). On the same Pareto samples with $k >= 0.80$, capped PSIS RMSE divided by gated RMSE ranged from 1.17 to 1.31 at $S = 50,000$ and from 1.21 to 1.42 at $100,000$. At $k = 0.90$ and $S = 50,000$, TIS had 39.13% relative RMSE against 25.35% for the gated estimate.

For Gaussian ratios at $S = 50,000$, the corresponding factors were 1.05, 1.21 and 1.24 for $k = 0.80, 0.85, 0.90$. For Student-$t$ they were 0.99, 1.06 and 1.16. At $k = 0.80$ the Student-$t$ difference was $0.000099 plus.minus 0.000101$.

For the self-normalized estimate of $EE_p[theta^2]$, gating reduced relative RMSE from 24.19% to 21.96% at $k = 0.80$ and from 48.85% to 43.92% at $0.90$. For $tanh(theta)$ the ungated offset raised RMSE in all 28 cells, by up to 40%. The signed fallback reproduces capped PSIS by construction. Smoothing the positive and negative contributions separately improved on capped PSIS in all 28 cells.

#figure(
  image("../results/figures/fig3_hz_psis_benchmark.svg", width: 82%),
  caption: [Regime-Gated HZ-PSIS vs. capped PSIS, Ionides TIS, and ungated HZ-PSIS for $Zhat$ across Exact Pareto, Shifted Gaussian, and Student-$t$ at $k = 0.60$ and $k = 0.80$.],
) <fig:exp3>

#figure(
  include "../results/tables/tab4_hz_psis_head_to_head.typ",
  caption: [Matched relative RMSE at $S = 50,000$ ($R = 400$). For scalar $Z$ at $k >= 0.50$, Raw IS is a finite-replicate summary where population MSE is infinite. Rightmost column: Direct GPD Mean for $Z$ and Vehtari's integrand-specific split ($dagger$) for $tanh(theta)$.],
) <tab:exp3>

== Experiment 4: Diagnostic Calibration and Bayesian Benchmarks

At $S = 10,000$, $R = 1,000$, the standard diagnostic classified 84.9% of Student-$t$ samples with $k = 0.70$ as safe at the 0.70 cutoff. At $S = 50,000$ this rose to 93.6%. At matched 5% false alarms, the composite diagnostic had 3.6 to 6.9 percentage points more false-safe decisions on Gaussian and Pareto ratios. On Student-$t$ the difference was small compared with its bootstrap SE (Appendix C).

We drew independent samples from the Eight Schools grid posterior ($r_"eff" = 1$) and normalized the smoothed weights for each held-out school (@fig:exp5, @tab:exp5). At $S = 10,000$ and $R = 200$, school means of $khat_"std"$ ranged from 0.460 to 0.564. The ungated offset raised RMSE by about 1.98 to 2.57 paired SEs for schools 3, 4, 5 and 8. Gating changed total LOO RMSE from 0.0297 to 0.0296 nats, although five individual schools had small increases. TIS reached 0.0248.

In the high-leverage variant, school 1 had mean $khat_"std" = 1.012$. In 56% of replicates $khat_"std" >= 1$, so Algorithm 1 returned capped PSIS for that school. Total RMSE was 0.9633 for TIS, 0.4719 for capped PSIS and 0.3793 for the gated correction (a factor of 1.24). This stress test falls well beyond the usual diagnostic cutoff.

For simulated evidence estimation ($R = 150$), pilot shapes of 0.419 to 0.585 concealed poor proposal tails. The ungated offset raised RMSE in all three tasks. On diagonal-Hessian logistic regression the gate still raised RMSE by $0.00312$ nats (combined SE about $0.0011$). The increase was about $0.0001$ for the $0.85^2 H^(-1)$ proposal and negligible for Radon $t_4$. For a common independent reference $z$, we added $(-b_A / R_A + b_B / R_B)^2 op("SE")(z)^2$ to the paired variance of each RMSE difference, where $b_i$ and $R_i$ denote bias and RMSE.

#figure(
  image("../results/figures/fig5_real_bayesian.svg", width: 82%),
  caption: [Bayesian validation at $S = 10,000$: Rubin's Eight Schools (normalized PSIS-LOO, $R = 200$) and three marginal-likelihood polishing benchmarks ($R = 150$: 6D LogReg and 22D Radon $t_4$).],
) <fig:exp5>

#figure(
  include "../results/tables/tab5_real_bayesian.typ",
  caption: [Bayesian benchmark RMSE (nats, $S = 10,000$; $R = 200$ Eight Schools, $R = 150$ polishing). Gated-PSIS (SE) is paired HZ (Gated) $-$ PSIS (Cap) (propagating MC reference SE for LogReg/Radon).],
) <tab:exp5>

= Discussion and Conclusion

Increasing the tail length reduces uncapped oracle variance for $k > 1 / 2$ while leaving the leading midpoint bias unchanged. Changing the plotting position can remove that bias under the Pareto model. Capping makes the random sample maximum part of the estimator again, and its contribution to variance eventually dominates.

A fitted correction involves a tradeoff. The gate limited losses for $k <= 0.60$ and retained much of the gain for heavy Pareto tails. At $k = 0.70$ and on diagonal-Hessian logistic regression, capped PSIS performed better. For signed expectations, separate smoothing of the two contributions deserves consideration. The decision to use the signed fallback depends on how one writes the integrand. Adding a constant can change that decision even though a fixed set of normalized weights would simply shift the answer.

The concentration bounds apply to the Pareto oracle around $g(u_0)$, which can differ substantially from $Z$. Finite-sample bounds for the fitted Zhang–Stephens smoother remain open. The fixed polynomial approximation and the 0.96 cap can leave residual bias. Extending the asymptotic cancellation to all fixed $k in (0, 1)$ would require vanishing approximation error and a cap approaching one. Where the proposal misses important regions, a small fitted shape offers little reassurance. Proposal adaptation @paananen2021implicitly or refitting can address failures that smoothing alone cannot.

#heading(level: 1, numbering: none)[Appendix A: Proofs of Theoretical Results]

*Theorem 1.* (1) Given $u = W_((S - M))$, the unordered exceeders are independent draws from $"Pareto"(u, k)$ with conditional mean $u / (1 - k)$, so $EE[B_(S, M)] + (M / S) EE[u] / (1 - k) = Z$; subtracting from $EE[Zhat_"PSIS"^"oracle"(delta)]$ gives @eq:exact-bias-id. Since $P = (u / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$, $EE[u] = a EE[P^(-k)] = a B(M + 1 - k, S - M) / B(M + 1, S - M)$. (2) Analytic continuation of $sum_(m=0)^(M - 1) (m + delta)^(-s) = zeta(s, delta) - zeta(s, M + delta)$ with Euler-Maclaurin (@olver2010nist, eq. 25.11.43) gives @eq:em-expansion; strict convexity of $v mapsto v^(-k)$ gives $Q_M(k; 1 / 2) < (1 - k)^(-1)$. (3) Stirling's ratio $EE[u] = a (S / M)^k (1 + O(M^(-1)))$ and $zeta(k, 1 / 2) = (2^k - 1) zeta(k)$ yield @eq:hurwitz-bias-law and @eq:hurwitz-rel-bias. #h(1fr) $square$

*Proposition 1.* $partial_delta zeta(k, delta) = -k zeta(k + 1, delta) < 0$, $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$, and $zeta(k, 1 / 2) < 0$ yield unique $delta^*(k) in (0, 1 / 2)$, with limits from $zeta(0, delta) = 1 / 2 - delta$ and $zeta(k, 1 + delta) = (k - 1)^(-1) - psi(1 + delta) + O(1 - k)$. Substituting $zeta(k, delta^*(k)) = 0$ into @eq:em-expansion gives @eq:hz-zero-bias; strict monotonicity of $Q_M(k; delta)$ yields unique $delta_M^*(k) in (0, 1 / 2)$. #h(1fr) $square$

*Theorem 2.* (1) Conditioning on $u = P^(-k)$ gives @eq:oracle-var-exact by the Law of Total Variance. For fixed real $r$, the beta identity $EE[(P / p_0)^r] = p_0^(-r) B(M + 1 + r, S - M) / B(M + 1, S - M) = 1 + O(1 / M)$ controls negative moments. Logarithmic differentiation gives $EE[log P] = log p_0 + O(1 / M)$ and $Var(log P) = O(1 / M)$. The fourth centered moment of $P / p_0$ is $O(M^(-2))$ by the same identity. On $|P / p_0 - 1| <= 1 / 2$ the second derivative of $G(p) = g(p^(-k))$ is $O(p_0^(-k - 1))$, so the Taylor remainder has root mean square $O(p_0^(1-k) / M)$. Outside this interval binomial tail bounds give exponentially small probability in $M$, and the negative moments control the contribution by Cauchy–Schwarz. Writing $G'(p) = -(n / S)(p^(-k) - mu_<(p^(-k))) / (1 - p) - k((1 + M Q_M) / S) p^(-k - 1)$ with Beta moments $EE[P] = p_0 + O(S^(-1))$, $Var(P) = (p_0(1 - p_0) / S)(1 + O(M^(-1) + S^(-1)))$ yields @eq:oracle-var-asym (for $k = 1 / 2$, $v(u_0) = log(S / M) - 4 + o(1)$ and $S Var(g(u)) = 4 + o(1)$ cancel $\pm 4$).

(2) Independence of $(W_((S - M + j)) - u) / u$ from $(u, B_(S, M))$ yields @eq:exact-fitted-var; contracting $(M u_0 / S)(k / (1 - k)^2, k / (1 - k))$ against GPD-MLE Fisher covariance @smith1987estimating gives @eq:v-plug.

(3) For $T_M := Y_M^(-1 / k) = M(W_((S)) / u)^(-1 / k)$, $PP(T_M > x | u) = (1 - x / M)_+^M <= e^(-x)$, so $Y_M arrow.r^d Y = E^(-k)$ ($E tilde.op op("Exp")(1)$). Writing $L_(S, M) = (u M^k / S) Phi_(k, M)(Y_M)$ with $0 <= Phi_(k, M)(Y_M) <= C_k(1 + T_M^(1 - k))$ gives uniform integrability of $Phi_(k, M)^2$; conditioning on $u$ ($EE[(u M^k / S)^2] = S^(2k - 2)(1 + O(M^(-1)))$) and bounding the covariance via Cauchy-Schwarz (since $Var(Zhat_"PSIS"^"oracle") = o(S^(2k - 2))$ for $k > 1 / 2$) proves @eq:clipped-var-law and @eq:clipped-share-limit. #h(1fr) $square$

*Theorem 3.* (1) Multiplying $zeta(1 - h) = -h^(-1) + gamma_E + O(h)$ by $2^(1 - h) - 1 = 1 - 2 h log 2 + O(h^2)$ yields @eq:pole-expansion; taking logs of $(1 - (2 log 2 + gamma_E) h + O(h^2)) e^(-h log S) = epsilon$ (remainders $O(M^(-1)) = o((log S)^(-3))$) gives @eq:kstar-derivation. (2) Splitting $Zhat - g(u_0) = (B_(S, M) - EE[B_(S, M) | u]) + (g(u) - g(u_0))$ at $theta in (0, 1)$, Sanov-Chernoff @boucheron2013concentration bounds $\{g(u) - g(u_0) > theta t\} = \{op("Bin")(S, p^*) >= M + 1\}$ by $exp(-S D_"KL"(p_1 || p^*))$. Since decreasing density on $[1, u]$ implies $u - mu_<(u) > (u - 1) / 2 >= op("SD")_<(u)$ (Popoviciu), $v'(u) > 0$, so $v(u) <= v(u^*)$ and conditional Bernstein yields @eq:psis-concentration; $1 <= W_((i)) <= u$ yields @eq:extreme-sandwich. For the lower tail, $Zhat >= g(1)$; partitioning $\{u < u_*\}, \{u > u_"hi"\}, \{u_* <= u <= u_"hi"\}$ and applying one-sided Bernstein (@boucheron2013concentration, Theorem 2.9) with $mu_<(u) - Y_i <= mu_<(u_"hi") - 1$ gives @eq:psis-lower-concentration. For $t = o(p_0 u_0)$ both threshold shifts in probability are of order $t / u_0$ since $|G'(p_0)| asymp u_0$. With $u_"hi" = u^*$, the common high-threshold event enters only once. The two KL exponents are at least of order $S t^2 / (p_0 u_0^2)$ and the Bernstein denominators are $O(S^2 V_"oracle")$ since $u_0 t = o(p_0 u_0^2)$. As $p_0 u_0^2 / S = O(V_"oracle")$, summing the four probabilities gives $4 exp(-c t^2 / V_"oracle")$. #h(1fr) $square$

*Theorem 4.* (1) Substituting $Psi(x) = (x^(rho - k) - 1) / (k rho)$ into @drees2004maximum (eq. 10) evaluates $(1 + k)^2 k^(-1) integral_0^1 [x^k - (2k + 1) x^(2k)] Psi(x) dif x = -(k - rho)(1 + k) / (k(1 + rho)(1 + k + rho))$, proving @eq:gpd-2nd-bias for $rho != k$; for $rho = k$, subtracting $u$ cancels the shift for an exact translation. For an additional $o(1)$ remainder, couple the order statistics by common uniforms. Above the random threshold the normalized excesses differ by $o_p((S / M)^(-k))$. Bounded score derivatives in the excess near the regular root and bounded $sqrt(M)(S / M)^(-k)$ give an $o_p(M^(-1 / 2))$ change in the average score. (2) Expanding $PP(|X| > x)$ for $X tilde.op t_n$ in $W(x) prop x^(n - m)[1 + (n(n + 1) - m(m + 1)) x^(-2) / 2 + O(x^(-4))]$ gives positive $x_0^(-2)$ coefficient $(n - m)(m + 2(n + 1) / (n + 2)) / 2$ with $rho = 2 / n, A(t) > 0$. For shifted Gaussian, $L = c_0 + (k / 2) theta^2 + b theta$ and Mills ratio $-dif log macron(F) / dif theta = theta + theta^(-1) + O(theta^(-3))$ yield @eq:gauss-keff. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Implementation Details and Numerical Verification]

*Chebyshev approximation and baselines.* A degree-10 Chebyshev polynomial for $g(k) = delta^*(k) / (1 - k)$ in $x = 2 k / 0.995 - 1$ on $[0, 0.995]$ uses the following rounded coefficients in increasing order.
$ &+0.65752321, +0.20234519, +0.06225501, +0.02542046, +0.01206707, \
  &+0.00632740, +0.00355059, +0.00207678, +0.00122682, +0.00069100, +0.00031244. $
The full-precision implementation achieves $|hat(delta)_"Cheb"(k) - delta^*(k)| <= 7.5 times 10^(-5)$ over 50,000 grid points (max $7.426 times 10^(-5)$ near $k = 0.0201$). The absolute residual coefficients $|zeta(k, hat(delta)_"Cheb"(k))|$ are $7.9 times 10^(-4)$, $4.9 times 10^(-3)$ and $1.5 times 10^(-2)$ at $k = 0.70, 0.90, 0.96$. Compare these with $|zeta(k, 1 / 2)|$ for the relative residual. Above 0.995 the offset routine switches to Newton iteration.

In Experiment 3, the column HZ (Ana) uses a common multiplier on the midpoint GPD excesses at $k_"eval"$. It changes their mean from $macron(q)_"mid"$ to $(1 - lambda) macron(q)_"mid" + lambda hat(sigma) / (1 - k_"eval")$, and *Direct GPD Mean* replaces the tail sum by $M(u + hat(sigma) / (1 - k_"eval"))$ ($k_"eval" = min(khat, 0.96)$). Both revert to capped midpoint smoothing outside $0 < khat < 1$. The numerical bias and RMSE solvers search $[10^(-100), 1 - 10^(-14)]$ in log shape.

*Fitting the excesses.* For Algorithm 1, let $y_j = x_j / x_M$ in increasing order and take $q = y_(floor(M / 4 + 0.5))$. If $q = 0$, use the smallest positive $y_j$ for $q$ and retain the zeros in the fit. With $J = 30 + floor(sqrt(M))$, evaluate the Zhang–Stephens grid @zhang2009new
$
  t_i = 1 + (1 - sqrt(J / (i - 1 / 2))) / (3 q), quad i = 1, dots, J.
$
Write $K(t) = M^(-1) sum_(j=1)^M log(1 - t y_j)$ and $D(t) = -K(t) / t$, with $D(0) = macron(y)$. Average the grid points $t_i$ with weights proportional to $exp(-M (log D(t_i) + K(t_i) + 1))$, omitting nonfinite fits and nonpositive scales. At the resulting $macron(t)$, set $khat_"raw" = K(macron(t))$ and $tilde(sigma) = D(macron(t))$. Averaging the grid shapes directly would generally give a different estimate. Algorithm 1 shrinks only the shape. The excess quantile at probability $p$ is $sigma ((1 - p)^(-k) - 1) / k$, with limit $-sigma log(1 - p)$ at $k = 0$.

*Bayesian reference values.* In Eight Schools, the observed effects were $(28, 8, -3, 7, -1, 1, 18, 12)$ with standard errors $(15, 10, 16, 11, 9, 11, 10, 18)$. The high-leverage variant changed the first pair to $(48, 9)$. We used $y_i | theta_i tilde.op Normal(theta_i, s_i^2)$ and $theta_i | mu, tau tilde.op Normal(mu, tau^2)$ with independent $Normal(0, 5^2)$ and half-Cauchy(scale 5) priors on $mu$ and $tau$. After integrating out the school effects, we computed each reference log predictive density as the difference between log evidences with and without that school. Gauss–Legendre quadrature used 200 nodes for $mu in [-30, 50]$ and 160 for $v in (0, pi / 2)$ with $tau = 5 tan v$. For each full posterior draw we sampled the school effect conditionally, smoothed the reciprocal likelihood weights and took the log of the weighted mean likelihood. Total LOO error sums school errors within each replicate.

For the simulated evidence tasks, $H$ denotes the Hessian of the negative log posterior at its mode. All proposals were centered there. We estimated each reference log evidence by taking the log of the mean raw weight from an independent Student-$t$ sample. The pilot shapes used the largest 1,000 of 200,000 Gaussian proposal weights without prior shrinkage.

- Logistic regression used 80 observations, an intercept and five Gaussian predictors, with correlation 0.75 between the first two predictors. We replaced two predictor rows with high-leverage values and reversed their simulated outcomes. The six coefficients had independent $Normal(0, 2.5^2)$ priors. Gaussian proposal covariances were $op("diag")(1 / H_(i i))$ and $0.85^2 H^(-1)$. The reference used 400,000 draws with three degrees of freedom and scale matrix $1.35^2 H^(-1)$.
- The simulated radon model had 20 group means with Gaussian errors of standard deviation $0.75 / sqrt(n_j)$ for group sizes drawn uniformly from 2 through 11. Group effects followed $mu + tau t_4$, with independent priors $mu tilde.op Normal(1.4, 1)$ and $log tau tilde.op Normal(-0.3, 0.5^2)$. We generated effects at $mu = 1.4$, $tau = 0.45$ and set the first two to 2.95 and 2.65. We floored the numerical Hessian eigenvalues at $10^(-3)$ before inversion. The Gaussian proposal used covariance $H^(-1)$ and the reference used 500,000 draws with four degrees of freedom and scale matrix $1.25^2 H^(-1)$.

*Scope of mechanized proofs.* Lean 4 proofs cover unbiasedness of the raw evidence estimate under defensive sampling, second-moment bounds for specified proposals, mixture and allocation identities, and a Bennett exponential inequality. For example, the matched Gaussian proposal mixture has density $g >= 0.50 p$ for the standard Gaussian target $p$. Thus $integral p^2 / g <= 2$, giving a population ESS fraction of at least $0.50$. Appendix A gives the proofs for smoothed weights. Those results have not been mechanized here.

#heading(level: 1, numbering: none)[Appendix C: Auxiliary Sweeps and Diagnostic Calibration]

*Twenty-fold $M$-cancellation sweep.* At $S = 10,000$ ($R = 1,200$), uncapped oracle bias matches @eq:hurwitz-bias-law to 0.955 to 1.016 and variance to 0.929 to 1.072; the finite-$M$ oracle reduces RMSE by up to a factor of 20.0. At $k = 0.90$, $M = 2,000$, the fitted ungated gain is 1.44. At $k = 0.60$, $M = 300$, fitted RMSE rises from 0.0696 to 0.0760. For fitted $|Zhat - Z| / Z$ ($S = 2,000$, $k = 0.70, 0.85$), PSIS/HZ-PSIS compress 99.5th-percentile error by $5.1 times$ to $10.5 times$ over Raw IS.

*Diagnostic calibration and matched-false-alarm ROC ($S = 10,000, R = 1,000$).* Standard $khat_"std"$ is nearly unbiased on Exact Pareto (0.500, 0.688, 0.786 at $k = 0.50, 0.70, 0.80$), shifts from upward to downward bias on Shifted Gaussian (0.534 at $k = 0.50$; 0.671 with 62.3% false-safe at $k = 0.70$; 0.743 with 31.7% false-safe at $k = 0.80$), and underestimates Student-$t$ (0.604 with 84.9% false-safe at $k = 0.70$; 93.6% at $S = 50,000$). Sweeping $z in [-2.0, 2.5]$ in $khat_"Fisher"(z)$ with paired bootstrap SEs ($B = 2,000$), re-thresholded $khat_"std"$ beats composite $khat_"safe"$ at 5% false alarms ($k = 0.50$) on Pareto ($27.70\%$ vs. $34.56\%$, $-6.86 plus.minus 1.96$ pp) and Gaussian ($51.84\%$ vs. $55.48\%$, $-3.64 plus.minus 1.97$ pp), ties on Student-$t$ ($48.40\%$ vs. $48.26\%$, $+0.14 plus.minus 2.23$ pp), and gives lower point estimates on all three families at 10% false alarms (by 1.04 to 4.18 percentage points). The ordering reverses on Student-$t$ at 1% false alarms (79.10% versus 76.93%). At 5% false alarms calibrated at $k = 0.65$ and evaluated at $0.75$, the Pareto rates are 71.77% and 70.61%.

#figure(
  table(columns: 7, align: (left, right, right, right, right, right, right),
    table.header([Family], [$S$], [$0.30$], [$0.50$], [$0.60$], [$0.70$], [$0.80$–$0.90$]),
    [Pareto], [500], [1.000], [0.990], [0.987], [1.002], [1.010–1.016],
    [Pareto], [2000], [1.000], [0.993], [0.973], [0.983], [1.030–1.046],
    [Pareto], [10000], [1.000], [1.000], [0.964], [0.932], [1.079–1.116],
    [Pareto], [50000], [1.000], [1.000], [0.996], [0.912], [1.172–1.308],
    [Pareto], [100000], [1.000], [1.000], [0.991], [0.888], [1.213–1.423],
    [Gaussian], [500], [0.994], [0.983], [0.994], [0.992], [1.008–1.011],
    [Gaussian], [2000], [1.000], [0.971], [0.966], [0.982], [1.018–1.039],
    [Gaussian], [10000], [1.000], [0.993], [0.959], [0.935], [1.028–1.099],
    [Gaussian], [50000], [1.000], [1.000], [0.976], [0.925], [1.045–1.242],
    [Student-$t$], [500], [0.980], [0.969], [0.977], [0.993], [1.009–1.020],
    [Student-$t$], [2000], [0.990], [0.981], [0.971], [0.975], [1.004–1.029],
    [Student-$t$], [10000], [1.000], [0.998], [0.999], [0.962], [0.990–1.066],
    [Student-$t$], [50000], [1.000], [1.000], [1.000], [0.966], [0.994–1.161],
  ),
  caption: [Capped PSIS RMSE divided by gated RMSE for scalar evidence. Values above one favor gating. The final column spans $k = 0.80, 0.85, 0.90$.],
)

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
