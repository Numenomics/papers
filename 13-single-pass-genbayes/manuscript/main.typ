#import "../../shared/typst/paper.typ": *
#import "../../shared/typst/notation.typ": *

#show: paper.with(
  title: "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Generalized Bayesian updating scales the log-likelihood by a learning rate $eta > 0$ to calibrate posterior uncertainty under model misspecification, but existing selectors require many sequential MCMC runs or rely on point-estimate plug-ins. We introduce the Multistate Bennett Acceptance Ratio (MBAR) Path-Sandwich Bridge, which estimates a trace-calibrated learning rate $hat(eta)^*$ on $[eta_1, eta_M]$ and draws calibrated posterior samples in one parallelized MCMC call. The method samples $M$ geometric anchor temperatures, pools draws with MBAR weights, and matches posterior covariance to an affine-invariant HC2, Bartlett HAC, or cluster CR1 sandwich matrix via a Wishart-debiased Mahalanobis trace ratio. Using Young's inequality and Hoeffding's lemma, we prove that population interior MBAR weights are uniformly bounded with $M = O(sqrt(d_"eff") log(eta_M / eta_1))$ anchors, and establish convergence to $eta^* = d / tr(H^(-1) J)$ under standard regularity. Across 300 linear regressions, non-conjugate GLMs up to $d = 50$, and two real datasets, the bridge matches same-meat plug-in coverage at 1.8x to 3.0x higher wall-clock cost while running 3.3x to 8.1x faster than multi-chain calibration and cross-validation. Scalar tempering still leaves anisotropic coordinates miscalibrated and inherits finite-sample HAC and cluster downward bias.
  ],
  keywords: (
    "Generalized Bayes",
    "Model Misspecification",
    "MBAR",
    "Sandwich Covariance",
    "Importance Sampling",
    "PSIS",
    "Bartlett HAC",
  ),
  bib-path: "/13-single-pass-genbayes/manuscript/references.bib",
)

= Introduction

Standard Bayesian inference assumes that the data-generating process $P_0$ lies in the working family ${p(dot | theta) : theta in Theta}$. Under misspecification, the posterior concentrates around the Kullback-Leibler (KL) projection $theta^*_"KL"$ with asymptotic covariance $(n H(theta^*_"KL"))^(-1)$ rather than the frequentist sandwich covariance $(n H(theta^*_"KL"))^(-1) (n J(theta^*_"KL")) (n H(theta^*_"KL"))^(-1)$ @huber1967behavior @white1982maximum @kleijn2012bernstein @muller2013risk, where $H$ and $J$ are per-observation average information matrices. Under overdispersion, heavy tails, heteroskedasticity, or positive serial and cluster dependence, $J$ exceeds $H$ and standard credible intervals undercover @grunwald2017inconsistency.

Generalized Bayesian updating tempers the likelihood by a learning rate $eta > 0$ @bissiri2016general:
$
  pi_eta (theta | y) = 1 / Z(eta) pi(theta) exp(-eta L(theta)), quad L(theta) = sum_(i=1)^n ell_i (theta),
$ <eq-genbayes>
where $ell_i (theta) = -log p(y_i | x_i, theta)$ and $Z(eta) = integral pi(theta) exp(-eta L(theta)) dif theta$. Tempered and coarsened posteriors enjoy strong contraction and robustness properties @bhattacharya2019bayesian @miller2019robust @jewson2018principles @knoblauch2022optimization @matsubara2022robust @mclatchie2025predictive.

Existing selectors for $eta$ trade computation against finite-sample fidelity. Multi-chain methods such as SafeBayes @grunwald2017inconsistency, $K$-fold cross-validation, and Generalized Posterior Calibration (GPC) @syring2019calibrating @wu2023comparison require tens to hundreds of sequential MCMC runs. Point-estimate plug-ins @holmes2017assigning @lyddon2019general evaluate curvature at an optimizer $hat(theta)$ and require a second MCMC run once $hat(eta)$ is chosen, omitting leverage or serial/cluster dependence unless paired with a dependence-aware meat (our same-meat plug-in baseline). Single-anchor reweighting from $eta = 1$ (an ablation baseline distinct from power-scaling sensitivity @kallioinen2024detecting) suffers weight collapse in moderate or high effective dimensions whenever $eta << 1$ @agapiou2017importance @chatterjee2018sample.

The MBAR Path-Sandwich Bridge samples $M$ geometrically spaced anchor temperatures $eta_1 < dots < eta_M$ in one parallelized MCMC call and pools draws with Multistate Bennett Acceptance Ratio (MBAR) weights @bennett1976efficient @geyer1994estimating @meng1996simulating @kong2003theory @tan2004likelihood @shirts2008statistically. From those pooled draws, it evaluates an affine-invariant Mahalanobis sandwich ratio along a 50-point interior grid in milliseconds, solves for $hat(eta)^*$, audits weight stability via Pareto Smoothed Importance Sampling (PSIS) $hat(k)(eta)$ @zhang2009new @vehtari2017practical @vehtari2024pareto, and resamples calibrated draws with no second MCMC pass.

This paper makes four contributions:

+ We combine one vectorized BlackJAX NUTS pass across $M$ geometric anchors with MBAR reweighting, interior root-finding on $[eta_1, eta_M]$, a Wishart-debiased affine-invariant Mahalanobis ratio supporting HC2, continuous-window Bartlett HAC, and CR1 cluster meats, and single-pass PSIS-LOO diagnostics.
+ We prove (Theorem 2) via Young's inequality and Hoeffding's lemma that population interior MBAR weights are uniformly bounded without Gaussianity or log-concavity, yielding an $O(sqrt(d_"eff") log(eta_M / eta_1))$ geometric anchor-spacing bound.
+ Under uniform Bernstein-von Mises and meat-consistency conditions, we establish fixed-data uniform convergence and sequential convergence to $eta^* = d / tr(H^(-1) J)$ (Theorem 1), well-specified rates, and structural limits of scalar tempering under location bias and anisotropy (Proposition 1).
+ We benchmark the bridge across 300 linear regressions, non-conjugate GLMs up to $d = 50$, a small-$n$ quasi-separated Binomial GLM, two real datasets (Boston and Epilepsy), and post-hoc sandwich warping @ribatet2012bayesian @muller2013risk, documenting the $(d+2)/N_"eff"$ Wishart-inverse bias and its removal.

= Method: The MBAR Path-Sandwich Bridge

Let $y = (y_1, dots, y_n)$ denote data with optional covariates $X in RR^(n times d)$ and parameter $theta in Theta subset.eq RR^d$. Define per-observation loss $ell_i (theta) = -log p(y_i | x_i, theta)$, total loss $L(theta) = sum_(i=1)^n ell_i (theta)$, score $g_i (theta) = nabla_theta ell_i (theta)$, Hessian $H_"lik" (theta) = sum_(i=1)^n nabla_theta^2 ell_i (theta)$, and prior precision $P_0 (theta) = -nabla_theta^2 log pi(theta)$.

== Why Single-Anchor Reweighting Collapses

Reweighting $eta_0 = 1$ MCMC draws to $eta < 1$ uses unnormalized weights $exp((1 - eta) L(theta))$ @owen2000safe @kallioinen2024detecting, which grow exponentially in the wider tails of $pi_eta$. In a global $d$-dimensional quadratic model with prior precision $P_0$, the second moment diverges whenever $P_0 + (2 eta - eta_0) H_"lik"$ loses positive definiteness ($eta <= eta_0 / 2$ in the flat-prior or large-$n$ limit). Even with a proper prior ($Z(0) = 1$), weight variance grows exponentially in $d_"eff"$ for $eta << eta_0$, causing PSIS $hat(k) >= 0.7$, Kish ESS collapse @kish1965survey, and overconfident intervals.

== Single-Pass Multi-Anchor MBAR Reweighting

To span $[eta_"min", eta_"max"]$ in one parallelized MCMC call, we set $M$ geometrically spaced anchors:
$
  eta_1 = eta_"min" < eta_2 < dots < eta_M = eta_"max", quad eta_k = eta_"min" (eta_"max" / eta_"min")^((k - 1) / (M - 1)).
$ <eq-anchors>
Vectorized BlackJAX NUTS (`jax.vmap` @hoffman2014nuts @bradbury2018jax @cabezas2024blackjax) draws $S_k = S$ samples from each $pi_(eta_k)$ simultaneously, yielding $N = M S$ pooled draws ${theta^((m))}_(m=1)^N$ and losses $L_m = L(theta^((m)))$, monitored via rank-normalized folded split-$hat(R)$ and multi-chain bulk ESS @vehtari2021rank.

Following @kong2003theory and @shirts2008statistically, pooled draws represent $q_"MBAR" (theta) = M^(-1) sum_(k=1)^M pi_(eta_k) (theta)$. Relative free energies $f_k = -log [Z(eta_k) / Z(eta_1)]$ ($f_1 = 0$) solve the MBAR self-consistency equations
$
  hat(f)_k = -log sum_(m=1)^N exp(-eta_k L_m) / (sum_(j=1)^M S_j exp(-eta_j L_m + hat(f)_j)), quad k = 1, dots, M,
$ <eq-mbar-sc>
which minimize the strictly convex negative profile log-likelihood
$
  Phi(f) = 1 / N sum_(m=1)^N log(sum_(j=1)^M S_j exp(-eta_j L_m + f_j)) - sum_(k=1)^M (S_k / N) f_k
$ <eq-mbar-obj>
on $f_1 = 0$. We initialize via thermodynamic integration @gelman1998simulating, run 20 fixed-point steps, and finish with damped Newton-Raphson (BFGS fallback + Newton polish) to residual $< 10^(-11)$, recording the overlap-graph spectral gap $lambda_2 (I - O)$ where $O_(k l) = (S_k S_l)^(-1/2) sum_m W_(k, m) W_(l, m)$.

For any interior target $eta in [eta_1, eta_M]$, the unnormalized MBAR log-weight is
$
  log w_m (eta) = -eta L_m - log sum_(k=1)^M exp(-eta_k L_m + hat(f)_k), quad m = 1, dots, N,
$ <eq-mbar-weights>
caching $D_m = log sum_(k=1)^M exp(-eta_k L_m + hat(f)_k)$ once across all $eta$. For each $eta$, PSIS @zhang2009new @vehtari2024pareto with chain-adjusted tail count $M_"tail" = min(floor(0.2 N), floor(3 sqrt(N / r_"eff")))$ returns normalized smoothed weights $tilde(w)_m (eta)$, tail index $hat(k)(eta)$, and Kish $ESS(eta) = (sum_m tilde(w)_m (eta)^2)^(-1)$ (assigning $hat(k) = +infinity$ to collapsed tails; see Appendix B).

== Affine-Invariant Path-Sandwich Calibration

We restrict calibration to the interior $cal(I) = [eta_1, eta_M]$ on a 50-point log-spaced grid $cal(G)$ (including endpoints) so Theorem 2's overlap bound holds everywhere. At each $eta in cal(G)$, MBAR posterior moments are
$
  hat(mu)(eta) = sum_(m=1)^N tilde(w)_m (eta) theta^((m)), quad
  hat(Sigma)(eta) = sum_(m=1)^N tilde(w)_m (eta) (theta^((m)) - hat(mu)(eta))(theta^((m)) - hat(mu)(eta))^top.
$ <eq-mbar-moments>
Linearizing $eta sum_i g_i (theta) - nabla log pi(theta) = 0$ at $hat(mu)(eta)$ gives the generalized sandwich matrix @godambe1960optimum @white1980heteroskedasticity @chernozhukov2003mcmc @pauli2011bayesian @varin2011overview @ribatet2012bayesian:
$
  H_"tot" (eta) = eta H_"lik" (hat(mu)(eta)) + P_0 (hat(mu)(eta)), quad
  hat(Sigma)_"sand" (eta) = H_"tot" (eta)^(-1) (eta^2 hat(J)(hat(mu)(eta); eta)) H_"tot" (eta)^(-1).
$ <eq-sand>
Evaluating @eq-sand at the posterior mean $hat(mu)(eta)$ rather than the MAP mode introduces an $O_p(n^(-1))$ centering difference in regular models, and uncentered scores at $hat(mu)(eta)$ add an $O_p(1)$ prior-shrinkage offset that vanishes relative to the $O_p(n)$ scale of $hat(J)$. The meat $hat(J)$ adapts to the dependence structure:
+ *Independent data (capped penalized HC2):* With $h_(i i) (eta) = min(0.75, eta tr(H_"tot" (eta)^(-1) nabla^2 ell_i (hat(mu)(eta))))$, $hat(J)_"HC2" = sum_(i=1)^n (1 - h_(i i) (eta))^(-1) g_i g_i^top$ @mackinnon1985some.
+ *Serial dependence (continuous-window Bartlett HAC):* With leverage-adjusted scores $tilde(g)_i = (1 - h_(i i) (eta))^(-1/2) g_i$ and autocovariances $hat(Gamma)_l = sum_(i=l+1)^n tilde(g)_i tilde(g)_(i-l)^top$, we form @newey1987simple @andrews1991heteroskedasticity @newey1994automatic
  $
    hat(J)_"HAC" = hat(Gamma)_0 + sum_(l=1)^(min(ceil(b_n), n - 1)) max(0, 1 - l / (b_n + 1)) (hat(Gamma)_l + hat(Gamma)_l^top),
  $ <eq-hac>
  using precision-whitened AR(1) plug-in bandwidth
  $
    hat(rho) = clip((tr(H_"tot" (eta)^(-1) hat(Gamma)_1)) / (tr(H_"tot" (eta)^(-1) hat(Gamma)_0)), 0, 0.90),
    quad hat(alpha)_1 = (4 hat(rho)^2) / (1 - hat(rho)^2)^2,
  $ <eq-hac-bw>
  and $b_n = clip(max(1.1447 (hat(alpha)_1 n)^(1/3), 4 (n / 100)^(2/9)), 1, max(1, floor(n / 4)))$. Using $max(0, 1 - l/(b_n + 1))$ keeps @eq-hac PSD and continuous in $eta$; any floating-point PSD floor is applied in precision-whitened coordinates $L^top hat(J)_"HAC" L$ ($H_"tot"^(-1) = L L^top$) to preserve affine equivariance.
+ *Clustered data (CR1):* For $G >= 2$ clusters $C_1, dots, C_G$ ($n > d$) with $S_g = sum_(i in C_g) g_i$ @liang1986longitudinal,
  $
    hat(J)_"cluster" = G / (G - 1) (n - 1) / (n - d) sum_(g=1)^G S_g S_g^top.
  $ <eq-cluster>

We calibrate $hat(Sigma)(eta)$ against $hat(Sigma)_"sand"(eta)$ via the affine-invariant Mahalanobis ratio
$
  R(eta) = 1 / d tr(hat(Sigma)(eta)^(-1) hat(Sigma)_"sand" (eta)),
$ <eq-ratio>
solved via SPD-checked Cholesky factorization (Appendix B). Unlike Lyddon et al.'s @lyddon2019general $tr(H J^(-1) H) / tr(H)$ or $(tr(H)/tr(J))^(1/2)$, @eq-ratio is invariant to invertible linear reparameterizations $tilde(theta) = A theta$ across all three meat modes. Solving $R(eta) = 1$ matches the first moment of the squared Mahalanobis radius to $d = EE[chi^2_d]$ @takeuchi1976distribution @ribatet2012bayesian.

Because @eq-ratio inverts the weighted sample covariance $hat(Sigma)(eta)$ from $N_"eff"$ draws in dimension $d$, it incurs an $O((d + 2) / N_"eff")$ Wishart-inverse upward bias in $R(eta)$ that shifts $hat(eta)_"PSand"$ downward whenever $d$ is non-negligible relative to $N_"eff"$. To remove this bias without inverting the noisy finite-sample meat $hat(J)$, we use the Wishart-debiased ratio
$
  R_"deb"(eta) = (N_"eff"(eta) - d - 2) / N_"eff"(eta) dot 1 / d tr(hat(Sigma)(eta)^(-1) hat(Sigma)_"sand"(eta))
$ <eq-ratio-debiased>
(requiring $N_"eff"(eta) > d + 2$), which preserves the population target $eta^* = d / tr(H^(-1) J)$ even under anisotropy. By contrast, the reciprocal ratio $R_"recip"(eta) = [d^(-1) tr(hat(Sigma)_"sand"(eta)^(-1) hat(Sigma)(eta))]^(-1)$ inverts $hat(J)$, incurring $O(d/n)$ upward bias plus AM-HM Jensen bias (Section 4.2).

To solve $R(eta) = 1$ on $cal(G)$, we scan adjacent grid brackets for sign changes, select the largest-$eta$ reliable upward bracket ($max hat(k) < 0.7$, with a downward fallback if none exists), refine via Brent's method ($10^(-9)$ tolerance), and gate resampled draws on MBAR convergence, SPD covariance, $hat(k)(hat(eta)_"PSand") < 0.7$, and interior residual $|R(hat(eta)_"PSand") - 1| <= 10^(-4)$ (full status policy and numerical safeguards in Appendix B).

== Simultaneous Single-Pass PSIS-LOO Diagnostics

Using the pooled draws and per-observation losses $ell_(m, i)$, leave-one-out predictive scoring at any interior $eta$ uses $log w_(m, -i)(eta) = log w_m (eta) + eta ell_(m, i)$ @vehtari2017practical, audited via $max_i hat(k)_("LOO", i)(eta)$. Because pure predictive LOO pushes $eta$ to the lower boundary under overdispersion @mclatchie2025predictive and summed ELPD can remain inaccurate under outliers even when $max_i hat(k)_("LOO", i) < 0.7$ (Appendix C), we use Path-Sandwich for uncertainty calibration and retain PSIS-LOO only as a companion diagnostic.

#algorithm(title: "Single-Pass MBAR Path-Sandwich Calibration")[
  *Input:* Data $(X, y)$, loss $ell_i$, prior $pi$, interior $[eta_1, eta_M]$, meat mode (HC2, HAC, CR1), anchor count $M$ (Theorem 2). \
  *Output:* Calibrated $hat(eta)_"PSand" in [eta_1, eta_M]$, status, residual $|R(hat(eta)_"PSand") - 1|$, gated weighted/resampled draws, diagnostics $(hat(k), ESS, "res"_"MBAR", lambda_2(I - O))$.
  + Set geometric anchors $eta_1 < dots < eta_M$ via @eq-anchors and run *one* vectorized NUTS pass across all $M$ anchors to collect $N = M S$ draws, $hat(R)$, bulk ESS, divergences, and losses $L_m$.
  + Solve @eq-mbar-sc on @eq-mbar-obj to residual $< 10^(-11)$, record $lambda_2(I - O)$, and cache $D_m = log sum_k exp(-eta_k L_m + hat(f)_k)$.
  + For each $eta$ on the 50-point log-spaced grid $cal(G) subset.eq [eta_1, eta_M]$, compute PSIS-smoothed MBAR weights @eq-mbar-weights, moments @eq-mbar-moments, sandwich @eq-sand (@eq-hac, @eq-hac-bw, or @eq-cluster), and SPD-checked ratio @eq-ratio or @eq-ratio-debiased.
  + Scan brackets on $cal(G)$ for crossings of $R(eta) = 1$, refine the largest-$eta$ reliable upward bracket via Brent's method, re-evaluate PSIS and residual at $hat(eta)_"PSand"$, and return gated weighted summaries and $S_"out"$ systematically resampled draws.
]

= Theoretical Guarantees

Proofs of all results and a fixed-data PSIS truncation remark appear in Appendix A.

#theorem(title: "Fixed-Data Uniform Convergence and Sequential Sandwich Calibration (Raw Self-Normalized Estimator)")[
  Let $cal(I) = [eta_1, eta_M]$ ($0 < eta_1 < eta_M < infinity$) with $M >= 2$ anchors and $S_k = N / M$ ergodic draws per anchor from $pi_(eta_k)(theta | y)$. Let $hat(mu)_N^("raw")(eta)$ and $hat(Sigma)_N^("raw")(eta)$ denote moments under raw self-normalized MBAR weights.
  (a) *Fixed-data MBAR convergence:* Fix $(X, y)$ with $0 < Z(eta) < infinity$ on $cal(I)$, finite endpoint second moments $integral (1 + norm(theta)^2) pi_(eta_k)(theta | y) dif theta < infinity$ ($k in {1, M}$), ergodic SLLN/CLT for functions bounded by $1 + norm(theta)^2$ and MBAR scores, and $epsilon_"MBAR" = o(N^(-1/2))$. As $N -> infinity$: (i) $hat(f) ->^p f$ at rate $O_p(N^(-1/2))$ (attaining the semiparametric Cramér-Rao bound @kong2003theory @shirts2008statistically for i.i.d. draws and the correlated-sample MBAR CLT @li2023understanding for ergodic MCMC); and (ii)
  $
    sup_(eta in cal(I)) norm(hat(mu)_N^("raw")(eta) - EE_(pi_eta)[theta]) ->^p 0, quad
    sup_(eta in cal(I)) norm(hat(Sigma)_N^("raw")(eta) - Cov_(pi_eta)(theta))_F ->^p 0.
  $
  (b) *Sequential large-sample sandwich calibration:* Assume misspecified LAN regularity @kleijn2012bernstein with unique interior KL minimizer $theta^*_"KL"$, positive-definite $H = lim n^(-1) EE[H_"lik"(theta^*_"KL")]$ and $J = lim n^(-1) Var(sum_i g_i(theta^*_"KL"))$, smooth positive prior near $theta^*_"KL"$, uniform $n^(-1) H_"lik"(theta) ->^p H$ on $O_p(n^(-1/2))$-balls, and uniform localized posterior concentration with integrable second moments ($sup_(cal(I)) norm(EE_(pi_eta)[theta] - theta^*_"KL") = O_p(n^(-1/2))$, $sup_(cal(I)) norm(n Cov_(pi_eta)(theta) - (eta H)^(-1))_F ->^p 0$). Assume standard meat-consistency conditions:
  - *HC2:* i.i.d. sampling ($EE[g_i(theta^*_"KL")] = 0$; in Experiment 1, R0, R1, and R4 are i.i.d. whereas R2 has fixed-design heteroskedasticity and R3 has serial dependence), finite fourth score moments, local score-derivative envelope regularity, and $max_i h_(i i) ->^p 0$;
  - *Bartlett HAC:* strong mixing, zero-mean score, moment, and plug-in bandwidth conditions @andrews1991heteroskedasticity @newey1994automatic with $b_n ->^p infinity$ and $b_n / n^(1/2) ->^p 0$;
  - *CR1 cluster:* independent clusters ($G -> infinity, n > d$), cluster-score centering $n^(-1) sum_g EE[S_g] EE[S_g]^top -> 0$, balanced/non-dominant fourth-moment LLN, and local score-derivative regularity @liang1986longitudinal.
  Then in the sequential limit $N -> infinity$ followed by $n -> infinity$ (or along any joint sequence with bounded overlap conditioning and raw MC errors $o_p(n^(-1/2))$ for $hat(mu)$ and $o_p(n^(-1))$ for $hat(Sigma)$),
  $
    sup_(eta in cal(I)) abs(R_(n, N)^("raw")(eta) - eta / d tr(H^(-1) J)) ->^p 0.
  $
  Hence whenever $eta^* = d / tr(H^(-1) J) in (eta_1, eta_M)$, $hat(eta)_"PSand"^("raw") ->^p eta^*$ and $(eta^* n H)^(-1)$ matches the frequentist sandwich in Mahalanobis trace: $tr((eta^* H)(H^(-1) J H^(-1))) = d$.
]

For fixed data, modifying only $M_"tail" = O(sqrt(N))$ bounded upper-tail weights via PSIS leaves fixed-data moment consistency unchanged (Appendix A); joint-$(n, N)$ uniform control for empirical order-statistic smoothing remains open and is audited empirically via direct NUTS refits.

#theorem(title: "Weight Boundedness and Geometric Anchor-Spacing Bound")[
  Let $psi(eta) = log Z(eta)$ be the log-partition function of @eq-genbayes.
  (a) *Single-anchor Pearson $chi^2$-divergence:* For target $eta$ and single anchor $eta_0$,
  $
    1 + chi^2 (pi_eta || pi_(eta_0)) = EE_(pi_(eta_0)) [((pi_eta (theta)) / (pi_(eta_0) (theta)))^2] = (Z(eta_0) Z(2 eta - eta_0)) / Z(eta)^2
  $ <eq-single-chi2>
  when $2 eta - eta_0$ lies in the domain of $Z$ (else $+infinity$). In a global $d$-dimensional quadratic model ($Z(t) = c t^(-d/2) exp(-t L(theta^*_"KL"))$), $1 + chi^2 = (eta^2 / (eta_0 (2 eta - eta_0)))^(d/2)$ for $eta > eta_0 / 2$ and $+infinity$ for $eta <= eta_0 / 2$.
  (b) *Non-asymptotic uniform boundedness of MBAR bridges:* For $q_"MBAR" = M^(-1) sum_(k=1)^M pi_(eta_k)$ and any $eta = (1 - lambda) eta_k + lambda eta_(k+1)$ ($lambda in [0, 1]$),
  $
    sup_(theta in Theta) w_"MBAR" (theta; eta) <= M (1 - lambda)^(1 - lambda) lambda^lambda exp(G_k (lambda)) < infinity,
  $ <eq-mbar-sup>
  where $G_k (lambda) = (1 - lambda) psi(eta_k) + lambda psi(eta_(k+1)) - psi(eta) >= 0$. Hence any non-degenerate upper-tail GPD limit has $k(eta) <= 0$ without Gaussianity or log-concavity (though finite-$S$ overlap can still fail when $M exp(G_k)$ is large).
  (c) *Dimension-aware geometric spacing:* If $sup_(t in [eta_1, eta_M]) t^2 Var_(pi_t)(L(theta)) <= d_"eff" / 2$, then geometric spacing $Delta = (M - 1)^(-1) log(eta_M / eta_1)$ satisfies
  $
    1 + chi^2 (pi_eta || q_"MBAR") <= sup_(theta in Theta) w_"MBAR" (theta; eta) <= M exp((d_"eff" Delta^2) / 16).
  $ <eq-spacing-bound>
  Choosing $M = 1 + ceil(sqrt(d_"eff" / (16 C_0)) log(eta_M / eta_1)) = O(sqrt(d_"eff") log(eta_M / eta_1))$ guarantees population $1 + chi^2 <= M e^(C_0)$ and limiting Kish ESS fraction $>= M^(-1) e^(-C_0)$ across $[eta_1, eta_M]$.
]

On $[0.04, 1.25]$ ($log(1.25 / 0.04) = 3.442$) with working parameter $C_0 = 1.6$ and $d_"eff" = d$, Theorem 2(c) prescribes $M = 3$ for $d <= 8.6$, $M = 4$ for $d <= 19.4$, $M = 5$ for $d <= 34.6$, and $M = 6$ for $d <= 54.0$. The resulting limiting ESS fraction guarantee $1 / (M e^(C_0))$ is conservative ($6.7%$ at $M = 3$, $4.0%$ at $M = 5$, and $3.4%$ at $M = 6$, while @eq-spacing-bound reaches $31,397$ for $M = 3$ at $d = 50$), so Experiment 2 measures empirical overlap directly across $M in {1, 3, 5, 6}$.

#proposition(title: "Well-Specified Rates, Trace-Moment Matching, and Structural-Bias Boundary")[
  Under Theorem 1 for $hat(eta)_"PSand"^("raw")$:
  (a) *Well-specified rates:* If the joint or conditional likelihood is correctly specified ($J(theta_0) = H(theta_0)$), then $hat(eta)_"PSand"^("raw") ->^p 1$, matching standard Bayes covariance $(n H(theta_0))^(-1)$ whenever $eta_M > 1$. Under $O_p(n^(-1/2))$ posterior/Hessian expansions, MC error $O_p(N_"eff"^(-1/2))$, Wishart-inverse bias $O(d/N_"eff")$, and $epsilon_"MBAR", epsilon_"root" = o(r_n)$, $hat(eta)_"PSand"^("raw") - 1 = O_p(r_n + n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$, with meat rate $r_n = n^(-1/2)$ (i.i.d. HC2, $max_i h_(i i) = O_p(n^(-1/2))$), $r_n = n^(-7/18)$ (HAC under $Gamma_l = 0$ where the $n^(2/9)$ floor dominates; $n^(-1/3)$ under general $b_n asymp n^(1/3)$), and $r_n = G^(-1/2)$ (CR1 under balanced fourth-moment condition $n^(-2) sum_g EE[norm(S_g)^4] = O(G^(-1))$).
  (b) *Location-bias boundary:* If $b = theta^*_"KL" - theta_"true" != 0$, joint ellipsoid coverage (and marginal coverage for $b_j != 0$) decays to $0$ as $n -> infinity$ for any $hat(eta)_"PSand"^("raw") ->^p eta^* > 0$, while $b_j = 0$ coordinates retain coverage.
  (c) *Anisotropic covariance boundary:* Let $H^(-1/2) J H^(-1/2) = Q Lambda Q^top$ with eigenvalues $lambda_1 >= dots >= lambda_d > 0$ and mean $lambda_"avg"$. Solving $R(eta) = 1$ sets $eta^* = lambda_"avg"^(-1)$ @ribatet2012bayesian, yielding variance ratio $lambda_j / lambda_"avg"$ along eigen-direction $j$ and limiting ellipsoid statistic $sum_j (lambda_j / lambda_"avg") Z_j^2$. Nominal coverage holds when $J = c H$, whereas $lambda_j >> lambda_"avg"$ undercovers and $lambda_j << lambda_"avg"$ overcovers.
]

= Empirical Evaluation

All methods run in double-precision JAX (v0.12.1) and `BlackJAX` (v1.7.1) on a 12-core AMD Ryzen 9 5900X CPU (single-threaded BLAS) with 300-step NUTS warmup. Standard Bayes, plug-in refits, and final CV/GPC fits use 4 chains $times$ 500 draws (2,000 total); inner GPC uses 16 bootstrap chains $times$ 250 draws across 5 Robbins-Monro iterations; inner 5-fold CV uses 2 chains $times$ 300 draws per fold-temperature pair. Single-pass MBAR bridges use 2 chains $times$ 400 draws per anchor (2,400 draws for $M = 3$, 4,000 for $M = 5$, 4,800 for $M = 6$), 50-point calibration on $[0.04, 1.25]$, and systematic resampling to 2,000 draws. With 2 chains per anchor, bridge split-$hat(R)$ reaches $1.0315$ (above Vehtari et al.'s $1.01$ guideline @vehtari2021rank; min bulk ESS 365 to 582), vs. $hat(R) <= 1.016$ (min ESS $>= 1166$) for 4-chain baselines. Wall-clock times are warm (post-XLA) and rely on parallelizing $M$ anchors across cores. Provenance across all 912 calibration calls appears in Appendix B.

== Experiment 1: Five-Regime Frequentist Calibration Study (300 Datasets)

We test 60 datasets across five $d = 8$ linear-regression regimes ($n_"train" = 150$, $n_"test" = 200$, working $Normal(x^top theta, 1^2)$, prior $Normal(0, 2.5^2 I_8)$): *R0* well-specified $Normal(0, 1^2)$; *R1* heavy-tail $1.6 t_(2.5)$ plus 5% outliers ($plus.minus 7$); *R2* heteroskedastic $sigma(x_i) = 0.5 + 1.5|x_(i,1)| + 1.3|x_(i,2)| + 0.6 x_(i,3)^2$; *R3* stationary AR(1) errors ($rho_epsilon = 0.75$, SD $1.8$) and regressors ($rho_X = 0.65$) exercising Bartlett HAC; and *R4* orthogonal nonlinearities plus an omitted independent covariate so $theta^*_"KL" = theta_"true"$. We compare 3-anchor MBAR ($eta_"ref" = (0.04, 0.224, 1.25)$) against Standard Bayes, Single-Anchor IS, Exact Path, Same-Meat Exact/Plug-In, Sqrt-Trace Plug-In, Lyddon Plug-In @lyddon2019general, Syring-Martin GPC @syring2019calibrating (moving-block bootstrap $L = 6$ on R3), and 5-Fold Nested CV (blocked folds on R3).

#figure(
  image("../results/figures/fig1_path_diagnostics.svg", width: 100%),
  caption: [Interior temperature path diagnostics evaluated on the 50-point log-spaced grid spanning $[0.04, 1.25]$ for representative $d = 8$ datasets (index 0). (A) The Mahalanobis Path-Sandwich ratio $R(eta)$ crosses $1$ at $eta = 1.018$ under R0 and spans $0.0668$ to $0.1496$ across misspecified regimes R1 to R4. (B) Across all 50 interior grid points, the 3-point geometric MBAR bridge holds Pareto $hat(k)(eta) <= -0.53$ in all five regimes, whereas single-anchor IS from $eta = 1$ exceeds $hat(k) = 0.7$ below grid points $eta in [0.329, 0.538]$.],
) <fig-path>

#figure(
  image("../results/figures/fig2_exp1_calibration.svg", width: 100%),
  caption: [Experiment 1 calibration across 300 datasets (60 per regime, $d = 8$). (A) Marginal 95% credible interval coverage with $plus.minus 1.96$ dataset-level SE bars. (B) Mean joint 95% ellipsoid coverage versus MCMC wall-clock runtime across misspecified regimes R1 to R4 (closed-form Same-Meat Exact achieves matching coverage in $0.7$ to $1.0$ ms without MCMC).],
) <fig-exp1>

#figure(
  text(size: 7.2pt, include "../results/tables/tab1_exp1_calibration.typ"),
  caption: [Experiment 1 summary across 5 regimes $times$ 60 datasets ($d = 8$, $n_"train" = 150$, admissible range $[0.04, 1.25]$). $dagger$ denotes moving-block bootstrap (GPC) and contiguous blocked folds (5-fold CV) on R3. Selected $hat(k)$ (Fail%) reports mean selected-rate Pareto $hat(k)(hat(eta)^*)$ and percentage $>= 0.7$; Path Max $hat(k)$ reports the common 50-point interior-grid maximum; Single-Anchor IS timing is conditional on a supplied target rate. Coverage figures include the 5 boundary-saturated MBAR fits (see text for passing-only rates).],
) <tab-exp1>

In @fig-path, @fig-exp1, and @tab-exp1, Standard Bayes collapses to $35.0%$ to $53.8%$ marginal and $0.0%$ to $3.3%$ joint coverage across R1 to R4, and Single-Anchor IS fails PSIS on $95%$ to $97%$ of misspecified rates ($0.0%$ to $10.0%$ joint). Our 3-anchor MBAR Bridge achieves $0%$ PSIS failures across all 300 datasets ($hat(k) <= -0.61$, ESS 732 to 869), matches Standard Bayes on R0 ($hat(eta) = 0.991$, $95.0%$ marginal, $91.7%$ joint), and restores $94.4%$ to $95.4%$ marginal and $93.3%$ to $95.0%$ joint coverage on R1, R2, and R4 (passing-only rates on the 295 interior fits differ by $<= 0.3$ percentage points; 5 fits hit boundary saturation and all 5 cover at clamped $hat(eta)$). On serial-dependence R3 ($n = 150, rho_epsilon = 0.75$), finite-sample Bartlett HAC downward bias limits MBAR and Same-Meat Plug-In to $89.8%$ marginal and $71.7%$ joint coverage, whereas moving-block GPC reaches $94.2%$ / $90.0%$ at $3.28 times$ to $3.67 times$ slower runtime ($445$ to $520$ ms vs. $131$ to $164$ ms). 5-Fold CV clamps near $0.040$, over-covering ($97.9%$ to $100.0%$) at $4.20 times$ to $4.31 times$ MBAR's cost.

Same-Meat Plug-In matches MBAR coverage across all five regimes while running $1.8 times$ to $2.0 times$ faster ($68$ to $88$ ms; Same-Meat Exact takes $0.7$ to $1.0$ ms), whereas Sqrt-Trace ($64.8%$ to $75.6%$ marginal) and Lyddon Plug-In ($72.7%$ to $92.1%$) undercover. Against Exact Path, raw MBAR reveals the signed $(d + 2)/N_"eff"$ Wishart-inverse bias: mean $hat(eta)_"MBAR" / hat(eta)_"ExactPath"$ lies in $[0.983, 0.985]$ across all five regimes (falling below $1.0$ on $70%$ to $78%$ of datasets, matching $(800 - 10)/800 = 0.987$). Secondary audits of single-pass PSIS-LOO (matching exact LOO rankings on 80/80 misspecified datasets but exhibiting large outlier ELPD errors up to $-307.31$ nats even at $max_i hat(k)_("LOO", i) < 0.7$) and 50 direct NUTS refits (averaged-width error $1.11%$ to $2.59%$) appear in Appendix C.

== Experiment 2: High-Dimensional GLM Scaling and Wishart Debiasing

We scale to overdispersed Poisson GLMs (Negative Binomial $Var(Y) = mu + mu^2$) across $d in {5, 15, 30, 50}$ ($n = max(180, 7 d)$, 20 datasets/dimension; $max |x^top theta| = 7.91$ stays below the $C^2$ overflow threshold $20.0$) and a $d = 20$ overdispersed Binomial GLM ($m = 10$, Beta-Binomial $kappa = 2.0$, 20 datasets), comparing $M in {1, 3, 5, 6}$ against Standard Bayes, Same-Meat Plug-In, Lyddon Plug-In, and 5-Fold CV (paired subsets of 10 to 20 datasets).

#figure(
  image("../results/figures/fig3_highdim_scaling.svg", width: 100%),
  caption: [Experiment 2 empirical overlap and runtime scaling on overdispersed Poisson GLMs ($d = 5$ to $50$). (A) Common-grid path max Pareto $hat(k)$ on $[0.04, 1.25]$: $M = 1$ fails at all $d$, $M = 3$ crosses $0.7$ by $d = 30$ (the 0.00 value at $d = 15, M = 3$ is a flat-top tie sentinel), and $M = 5$ and $M = 6$ remain negative across all 20 datasets. (B) Synchronized warm wall-clock runtime scaling: MBAR bridges run $4.3 times$ to $5.8 times$ faster than MCMC 5-fold CV in paired comparisons.],
) <fig-highdim>

#figure(
  text(size: 7.0pt, include "../results/tables/tab2_exp2_highdim.typ"),
  caption: [Experiment 2 high-dimensional GLM scaling ($d = 5$ to $50$ Poisson; $d = 20$ Binomial, 20 datasets each). Val/Pass/N reports valid SPD ellipsoids, diagnostic-passing calibrations, and attempted datasets. ESS reports Kish IS ESS for IS/MBAR and median chain bulk ESS for direct MCMC; at $d = 15, M = 3$, Path Max $hat(k) = 0.00$ reflects the flat-top tie sentinel rather than a GPD fit.],
) <tab-highdim>

In @fig-highdim and @tab-highdim, $M = 5$ and $M = 6$ pass 20/20 calibrations across all five tasks ($94.7%$ to $97.0%$ marginal, $85.0%$ to $95.0%$ joint coverage), running $4.33 times$ to $5.77 times$ faster than 5-fold CV ($1,782$ to $1,989$ ms vs. $9,435$ ms at $d = 50$) while Same-Meat Plug-In runs $2.7 times$ to $3.0 times$ faster than MBAR ($657$ ms at $d = 50$) with statistically indistinguishable paired joint coverage (McNemar $p >= 0.0625$ everywhere). Lyddon Plug-In collapses to $5.0%$ joint coverage at $d = 50$. Empirical overlap aligns with Theorem 2's sufficiency: $M = 1$ fails on $85%$ to $100%$ of rates, $M = 3$ fails at $d = 30$ ($65%$ failures) and $d = 50$ ($95%$ failures, ESS 31), and moving from $M = 5$ to $M = 6$ at $d = 50$ lifts ESS from $459$ to $879$ and spectral gap from $0.0121$ to $0.0203$. Direct NUTS refit audits (30 datasets, averaged-width error $0.54%$ to $1.27%$) appear in Appendix C.

_Wishart-debiased path calibration._ In raw @eq-ratio, $hat(eta)_"MBAR" / hat(eta)_"SameMeat"$ drops from $0.971$ ($d = 5$) to $0.741$ ($d = 50, M = 5$) and rises to $0.800$ at $M = 6$ (a $1.079$ $M$-dependence shift). Re-evaluating paired bridge draws under Wishart-debiased @eq-ratio-debiased vs. the reciprocal ratio $R_"recip"(eta) = [d^(-1) tr(hat(Sigma)_"sand"^(-1) hat(Sigma))]^(-1)$ separates Monte Carlo inversion bias from finite-sample geometry. On $d = 8$ linear regression (20 datasets each), Wishart debiasing moves $hat(eta)_"MBAR" / hat(eta)_"ExactPath"$ from $0.980$ to $0.991$ (R0) and $0.993$ (R1), whereas $R_"recip"$ biases upward to $1.107$ and $1.359$. On $d = 50$ Poisson GLMs (10 datasets), Wishart debiasing eliminates $M$-dependence ($M = 6 / M = 5$ ratio drops from $1.069$ to $1.008$), stabilizing $hat(eta) / hat(eta)_"SameMeat"$ at $0.850$ ($M = 5$: $95.2%$ marginal, $70.0%$ joint) and $0.857$ ($M = 6$: $94.4%$ / $80.0%$) vs. Same-Meat Plug-In ($92.4%$ / $60.0%$), confirming that the remaining ~14% gap is $M$-independent finite-sample geometry. By contrast, $R_"recip"$ inverts noisy finite-sample $hat(J)$ and inflates $hat(eta) / hat(eta)_"SameMeat"$ to $1.617$ at $d = 30$ ($40.0%$ joint) and $1.603$ to $1.615$ at $d = 50$ ($0.0%$ joint).

== Experiment 3: Real-World Misspecified Case Studies

We evaluate 40 random 50/50 splits $(D_A, D_B)$ (standardizing on $D_A$ only, fixed-design conditional CV protocol) on *Boston Housing* (`MASS::Boston` @harrison1978hedonic, $n = 506$, $d = 14$, working $sigma = 1.0$, prior $Normal(0, 5.0^2 I_(14))$) and *Epilepsy Seizures* (`MASS::epil` @thall1990some, $n = 236$ across 59 patients, 29 vs. 29 patient splits, working Poisson GLM, $d = 6$, prior $Normal(0, 3.0^2 I_6)$), measuring $sqrt(2)$-scaled split-half agreement against lightly penalized $hat(theta)_B$ (an empirical agreement diagnostic conditional on one finite dataset).

#figure(
  text(size: 7.4pt, include "../results/tables/tab3_exp3_real.typ"),
  caption: [Experiment 3 real-world 50/50 split-half parameter agreement and held-out test LPD over 40 splits on Boston Housing ($d = 14$, 253 vs. 253 tracts) and Epilepsy Seizures ($d = 6$, 29 vs. 29 patients), under the fixed-design conditional CV protocol. Single-Anchor IS timing is conditional on a supplied rate.],
) <tab-real>

#figure(
  text(size: 6.8pt, include "../results/tables/tab4_exp3_epil_params.typ"),
  caption: [Full-dataset Epilepsy Poisson GLM ($n = 236$, $59$ patients) estimates and 95% intervals, comparing Bayesian methods against the frequentist Poisson Cluster CR1 Wald interval (Trt(progabide) is the conditional contrast at centered $log("base"/4) = 0$). Warm single-pass MBAR Cluster ($hat(eta) = 0.122$, $hat(k) = -1.33$, ESS 932, MBAR residual $0.0$, root residual $1.0 times 10^(-14)$) runs in $325$ ms vs. $2,707$ ms for 5-fold CV.],
) <tab-epil>

#figure(
  image("../results/figures/fig4_real_and_failure.svg", width: 100%),
  caption: [(A) Full-dataset Epilepsy Poisson GLM 95% intervals comparing Bayesian methods against frequentist Cluster CR1 Wald. (B) Experiment 4a confirms Proposition 1(b) with 95% Wilson score bars: as omitted-confounder correlation $rho_"conf"$ grows, scalar tempering keeps coordinate-1 coverage of $theta^*_"KL"$ near 95% while coverage of the biased causal parameter $theta_"true"$ falls to 0%.],
) <fig-real-fail>

On Boston Housing (@tab-real), Standard Bayes falls to $57.5%$ marginal / $2.5%$ joint split agreement and Single-Anchor IS fails on 100% of splits. Our 3-anchor MBAR Bridge reaches $93.8%$ marginal (SE $0.0123$) and $90.0%$ joint agreement (SE $0.0480$, $0%$ PSIS failures, $hat(k) = -0.67$) in $397$ ms ($8.13 times$ faster than 5-fold CV at $3,188$ ms), matching Same-Meat Plug-In ($93.0%$ / $87.5%$, $279$ ms).

On full-dataset Epilepsy (@tab-epil, @fig-real-fail panel A), MBAR Cluster ($hat(eta) = 0.122$, $325$ ms) yields $[-0.704, -0.006]$ for Trt(progabide), matching CR1 Wald width ($0.698$ vs. $0.712$) while flipping zero-inclusion relative to CR1 Wald ($[-0.703, 0.009]$). Because within-patient clustering inflates between-patient covariates more than within-patient visits, MBAR Cluster widens V4 by $+128%$ relative to CR1 Wald ($[-0.481, 0.118]$ vs. $[-0.292, -0.030]$). Across 40 patient splits (@tab-real), MBAR Cluster raises marginal agreement from $54.6%$ (Standard Bayes) and $77.1%$ (MBAR HC2) to $85.4%$ ($42.5%$ joint, $7.84 times$ faster than 5-fold CV), matching Same-Meat Cluster ($84.2%$ / $42.5%$). Because CR1 is tested only on Epilepsy splits without a clustered ground-truth simulation, the $42.5%$ joint rate conflates small-$G$ ($G = 29$) CR1 downward bias, coordinate anisotropy, and split-agreement noise.

== Experiment 4: Failure Modes, Sandwich-Warp Comparison, and Small-$n$ Quasi-Separated GLM

Two controlled sweeps (30 datasets/level, full tables @tab-fail-conf and @tab-fail-aniso in Appendix C) confirm Proposition 1(b)-(c). Under correlated omitted-confounder bias (@fig-real-fail panel B, $rho_"conf" in {0.0, 0.25, 0.50, 0.75, 0.90}$), MBAR keeps coverage of $theta^*_"KL"$ at $90.0%$ to $100.0%$ ($hat(k) in [-1.63, -1.51]$) while coverage of $theta_"true"$ collapses from $96.7%$ (Wilson 95% CI $[83.3%, 99.4%]$) at $rho_"conf" = 0$ to $16.7%$ ($[7.3%, 33.6%]$) at $rho_"conf" = 0.25$ and $0.0%$ ($[0.0%, 11.4%]$) for $rho_"conf" >= 0.50$, as mean absolute error relative to posterior SD rises from $0.75$ to $15.04$. Because the omitted confounder explains variance through $x_1$, residual variance shrinks and $hat(eta)$ increases from $0.246$ to $0.626$: scalar tempering cannot detect or remove directional confounding. Under block-orthogonal anisotropic noise ($r in {1, 2, 4, 8}$), scalar $hat(eta)$ maintains $83.3%$ to $96.7%$ joint ellipsoid coverage, but noisy-coordinate coverage drops to $80.0%$ ($r = 2$), $83.3%$ ($r = 4$), and $46.7%$ ($r = 8$) while the six clean coordinates over-cover at $98.9%$ to $100.0%$.

_Post-hoc Ribatet/Müller sandwich-warp comparison._ We benchmark the post-hoc affine warp $tilde(theta) = hat(mu) + C(theta - hat(mu))$ ($C = hat(Sigma)_"sand"^(1/2) hat(Sigma)(1)^(-1/2)$ @ribatet2012bayesian @muller2013risk) applied to $eta = 1$ NUTS draws against Wishart-debiased MBAR. On Experiment 4b anisotropy (20 datasets/level), sandwich-warp fixes directional miscalibration cheaply: at $r = 8$, it reaches $95.0%$ noisy-coordinate, $96.7%$ clean-coordinate, and $100.0%$ joint coverage in $61.7$ ms vs. $60.0%$ noisy-coordinate coverage for scalar MBAR ($100.0%$ clean, $90.0%$ joint). On heteroskedastic R2 (20 datasets), however, sandwich-warp degrades to $91.9%$ marginal and $80.0%$ joint coverage ($192.9$ ms) vs. $95.4%$ / $95.0%$ for MBAR because affine warping amplifies finite-sample meat estimation noise across all coordinates.

_Small-$n$ quasi-separated Binomial-Logistic GLM._ On a non-Gaussian skewed regime ($d = 6$, $n = 40$, $m = 3$ trials, Beta-Binomial $kappa = 1.5$, prior $Normal(0, 2.0^2 I_6)$, 30 datasets) where strong signal pushes the MLE into the flat logistic tail, Standard Bayes gets $88.9%$ marginal / $93.3%$ joint coverage (width $1.79$). Post-hoc Sandwich-Warp degrades joint coverage to $83.3%$ (25/30, $91.7%$ marginal, width $2.16$) because a symmetric linear warp distorts posterior skewness. Same-Meat Plug-In (MLE) over-tempers ($hat(eta) = 0.502$, $98.3%$ / $100.0%$, width $2.33$) due to flat-tail MLE curvature. Wishart-debiased MBAR ($hat(eta) = 0.603$, $95.6%$ marginal, $100.0%$ joint, width $2.18$) avoids MLE over-tempering and beats Sandwich-Warp on skewed joint coverage while matching Same-Meat Plug-In (MAP) ($hat(eta) = 0.650$, $95.0%$ / $100.0%$, width $2.13$, McNemar $p = 1.00$); reciprocal MBAR again biases upward ($hat(eta) = 0.983$, $88.9%$ / $90.0%$). Thus, even in a skewed small-$n$ GLM, MBAR's advantage over a regularized MAP plug-in is single-pass path exploration and PSIS diagnostics rather than a statistically significant coverage margin.

= Discussion and Limitations

The MBAR Path-Sandwich Bridge delivers single-pass path exploration, PSIS tail diagnostics, and trace-calibrated draws at $1.8 times$ to $3.0 times$ the wall-clock cost of Same-Meat Plug-In ($1.9 times$ to $3.2 times$ Standard Bayes) while running $3.3 times$ to $8.1 times$ faster than 16-replicate GPC and 5-fold CV. Five limitations remain:

1. _Wishart-inverse bias and autocorrelation._ Inverting $hat(Sigma)(eta)$ in @eq-ratio causes $(d + 2)/N_"eff"$ downward bias in $hat(eta)^*$. Wishart debiasing @eq-ratio-debiased eliminates $M$-dependence at $d = 50$ ($1.069 -> 1.008$) without inverting noisy meats (which collapses $R_"recip"$ to $0%$ joint coverage), but Kish ESS ignores MCMC autocorrelation, so chain-adjusted $N_"eff"$ merits further study.
2. _Scalar tempering vs. directional anisotropy._ A single scalar $eta$ matches $tr(H^(-1) J)$ rather than directional eigenvalues (Experiment 4b: $60.0%$ vs. $95.0%$ noisy coverage for Sandwich-Warp; Epilepsy V4: $+128%$ width). Post-hoc sandwich warping @ribatet2012bayesian @muller2013risk fixes anisotropy cheaply ($61.7$ ms) but degrades joint coverage on heteroskedastic ($80.0%$) and skewed small-$n$ GLMs ($83.3%$). Comparing against explicit dispersion models remains future work.
3. _Finite-sample HAC and cluster downward bias._ R3 ($n = 150$: $71.7%$ joint vs. $90.0%$ moving-block GPC) and Epilepsy ($G = 29$: $42.5%$ joint split agreement, no simulated clustered ground truth) show that Path-Sandwich inherits small-sample HAC and CR1 downward bias.
4. _Multimodal targets._ Theorem 2(b) guarantees finite exact weights, but if a non-log-concave target splits into separated modes between anchors, MCMC mixing can fail and $G_k$ spikes; users must always inspect $hat(R)$ and $hat(k)(eta)$.
5. _Chain and bootstrap budgets._ Anchor runs used 2 chains $times$ 400 draws (split-$hat(R)$ up to $1.0315$, above $1.01$ @vehtari2021rank), and GPC used 16 replicates across 5 iterations; production workflows should use 4 chains per anchor.

= Conclusion

The MBAR Path-Sandwich Bridge combines one parallelized multi-anchor NUTS pass with MBAR reweighting, Wishart-debiased affine-invariant Mahalanobis calibration (HC2, continuous-window Bartlett HAC, CR1), and PSIS diagnostics to return calibrated generalized-Bayes draws without sequential refits. Our theory proves fixed-data uniform convergence, sequential convergence to $eta^* = d / tr(H^(-1) J)$, non-asymptotic interior weight boundedness, and $O(sqrt(d_"eff") log(eta_M / eta_1))$ anchor spacing. Empirically, Wishart debiasing removes $M$-dependent inversion bias at $d = 50$ while avoiding the meat-inversion collapse of reciprocal ratios; the bridge matches same-meat MAP plug-in coverage at $1.8 times$ to $3.0 times$ cost, runs $3.3 times$ to $8.1 times$ faster than GPC and 5-fold CV, and outperforms post-hoc sandwich warping on heteroskedastic and skewed small-$n$ GLMs, while remaining bounded by scalar anisotropy and small-sample HAC/CR1 bias.

#heading(level: 1, numbering: none)[Appendix A: Proofs]

*Proof of Theorem 1.* *Part (a).* All anchors on the 1D exponential family share support, so the MBAR overlap graph is connected and the gauge-fixed Hessian of @eq-mbar-obj is positive definite, yielding unique $hat(f) ->^p f$ at rate $O_p(N^(-1/2))$ (with $epsilon_"MBAR" = o(N^(-1/2))$) by @kong2003theory (Section 4), @shirts2008statistically (Appendix A), and the correlated-sample MBAR CLT @li2023understanding. Write the population unnormalized ratio as
$
  tilde(u)(theta; eta) = exp(-eta L(theta)) / (sum_(k=1)^M M^(-1) exp(-eta_k L(theta) + f_k)).
$
For $eta = (1 - lambda) eta_1 + lambda eta_M$ ($lambda in [0, 1]$), convexity gives $exp(-eta L) <= exp(-eta_1 L) + exp(-eta_M L)$, while the denominator is at least $M^(-1)(exp(-eta_1 L) + exp(-eta_M L + f_M))$, so $tilde(u)(theta; eta) <= C_1 := M max(1, e^(-f_M))$ uniformly on $Theta times cal(I)$. Endpoint second moments imply $EE_(q_"MBAR")[1 + norm(theta)^2] < infinity$. Substituting $hat(f)$ perturbs $tilde(u)$ by $1 + O_p(N^(-1/2))$ uniformly. Covering compact $cal(I)$ by finite subintervals and applying the ergodic SLLN to upper/lower bracket expectations (dominated by $C_1(1 + norm(theta)^2)$) yields uniform convergence of weighted sums; dividing by the strictly positive normalizing sum $inf_(cal(I)) Z(eta)/Z(eta_1) > 0$ gives uniform convergence of $hat(mu)_N^("raw")(eta)$ and $hat(Sigma)_N^("raw")(eta)$.

*Part (b).* Taking $N -> infinity$ first via Part (a) (or using the joint-sequence bounds) removes raw MC error. Uniform localized concentration gives $sup_(cal(I)) norm(hat(mu)_N^("raw")(eta) - theta^*_"KL") = O_p(n^(-1/2))$ and $sup_(cal(I)) norm(n hat(Sigma)_N^("raw")(eta) - (eta H)^(-1))_F ->^p 0$, while $n^(-1) H_"tot"(eta) ->^p eta H$ uniformly. Under each meat regime (HC2 with $max_i h_(i i) ->^p 0$; continuous-window Bartlett HAC @andrews1991heteroskedasticity @newey1994automatic with $b_n ->^p infinity, b_n / n^(1/2) ->^p 0$; CR1 with cluster-score centering, non-dominant fourth moments, and local score-derivative regularity @liang1986longitudinal), $n^(-1) hat(J)(hat(mu)_N^("raw")(eta); eta) ->^p J$ uniformly on $cal(I)$. Substituting into @eq-sand and @eq-ratio yields $n hat(Sigma)_"sand"(eta) ->^p H^(-1) J H^(-1)$ and $sup_(cal(I)) |R_(n, N)^("raw")(eta) - (eta/d) tr(H^(-1) J)| ->^p 0$. Since $R_(n, N)^("raw")(eta)$ is continuous on $cal(I)$ and $(eta/d) tr(H^(-1) J)$ crosses $1$ uniquely at $eta^* in (eta_1, eta_M)$, continuous mapping with $epsilon_"root" -> 0$ gives $hat(eta)_"PSand"^("raw") ->^p eta^*$. #h(1fr) $square$

*Remark on fixed-data PSIS smoothing.* Because pre-normalized interior MBAR weights are bounded by $C_1$ (Theorem 2(b)), PSIS truncates smoothed weights at the observed maximum, modifies only $M_"tail" = O(sqrt(N)) = o(N)$ upper ranks, and $1 + norm(theta)^2$ is $q_"MBAR"$-integrable, the modified ranks contribute at most $O_p(R^2 M_"tail" / N) + 2 C_1 N^(-1) sum_m (1 + norm(theta^((m)))^2) bb(1)_(norm(theta^((m))) > R)$ to first and second moments, which vanishes as $N -> infinity$ followed by $R -> infinity$.

*Proof of Theorem 2.* *Part (a).* Direct integration gives $1 + chi^2(pi_eta || pi_(eta_0)) = (Z(eta_0)/Z(eta)^2) integral pi(theta) exp(-(2 eta - eta_0) L(theta)) dif theta = Z(eta_0) Z(2 eta - eta_0) / Z(eta)^2$. Substituting $Z(t) = c t^(-d/2) exp(-t L(theta^*_"KL"))$ cancels exponential terms and yields $(eta^2 / (eta_0 (2 eta - eta_0)))^(d/2)$ for $2 eta > eta_0$.

*Part (b).* For $eta = (1 - lambda) eta_k + lambda eta_(k+1)$ ($lambda in (0, 1)$), dropping all mixture terms except $k, k+1$ and setting $a_j = Z(eta_j)^(-1)$ gives $w_"MBAR"(theta; eta) <= M Z(eta)^(-1) exp(-eta L) / (a_k exp(-eta_k L) + a_(k+1) exp(-eta_(k+1) L))$. Applying weighted AM-GM (Young's inequality) with weights $(1 - lambda, lambda)$ to the denominator gives
$
  a_k exp(-eta_k L) + a_(k+1) exp(-eta_(k+1) L)
  >= (a_k / (1 - lambda))^(1 - lambda) (a_(k+1) / lambda)^lambda exp(-eta L).
$
Canceling $exp(-eta L)$ yields $w_"MBAR"(theta; eta) <= M (1 - lambda)^(1 - lambda) lambda^lambda exp(G_k(lambda))$. A finite essential supremum forces any non-degenerate upper-tail GPD limit to have finite right endpoint and $k(eta) <= 0$ @vehtari2024pareto.

*Part (c).* Since $psi''(t) = Var_(pi_t)(L) <= (d_"eff" / 2) t^(-2)$, $h(t) = psi(t) + (d_"eff" / 2) log t$ is concave on $[eta_k, eta_(k+1)]$, so $G_k(lambda) <= (d_"eff" / 2) log(((1 - lambda) + lambda e^Delta) / e^(lambda Delta))$. Recognizing $(1 - lambda) + lambda e^Delta = EE[e^X]$ for $X in {0, Delta}$ with $PP(X = Delta) = lambda$, Hoeffding's lemma gives $log EE[e^(X - EE[X])] <= Delta^2 / 8$, hence $G_k(lambda) <= d_"eff" Delta^2 / 16$ and @eq-spacing-bound follows. Requiring $d_"eff" Delta^2 / 16 <= C_0$ yields $M = 1 + ceil(sqrt(d_"eff" / (16 C_0)) log(eta_M / eta_1))$. #h(1fr) $square$

*Proof of Proposition 1.* *Part (a).* Under correct specification, $J(theta_0) = H(theta_0)$ so $eta^* = 1$. Expanding $n hat(Sigma)_N^("raw")(eta)^(-1) = eta H + O_p(n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$, $n^(-1) H_"tot"(eta) = eta H + O_p(n^(-1/2))$, and $n^(-1) hat(J) = H + O_p(r_n + n^(-1/2))$ gives $R_(n, N)^("raw")(eta) = eta + O_p(r_n + n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$, where: HC2 gives $r_n = n^(-1/2)$ by fourth-moment CLT and $max_i h_(i i) = O_p(n^(-1/2))$; HAC under $Gamma_l = 0$ ($l >= 1$) has $hat(rho) = O_p(n^(-1/2))$, so the Newey-West floor $b_n = 4(n/100)^(2/9)$ dominates with zero truncation bias and variance $O(b_n / n) = O(n^(-7/9))$ ($r_n = n^(-7/18)$, vs. $n^(-1/3)$ for $b_n asymp n^(1/3)$ @andrews1991heteroskedasticity); and CR1 gives $Var(n^(-1) sum_g S_g S_g^top) <= n^(-2) sum_g EE[norm(S_g)^4] = O(G^(-1))$ ($r_n = G^(-1/2)$). Inverting near $eta = 1$ yields the stated rate.

*Part (b).* Since $hat(mu) = theta^*_"KL" + O_p(n^(-1/2))$ while posterior SD scales as $O_p((eta^* n)^(-1/2))$, $sqrt(n) norm(hat(mu) - theta_"true") = sqrt(n) norm(b) + O_p(1) -> +infinity$, driving coverage of $theta_"true"$ to $0$.

*Part (c).* In eigenbasis $u = Q^top H^(1/2)(theta - theta^*_"KL")$, generalized-Bayes covariance is $(eta n)^(-1) I_d$ and sandwich covariance is $n^(-1) diag(lambda_1, dots, lambda_d)$. Setting $R(eta) = d^(-1) sum_j eta lambda_j = 1$ gives $eta^* = lambda_"avg"^(-1)$, variance ratio $lambda_j / lambda_"avg"$, and ellipsoid statistic $sum_j (lambda_j / lambda_"avg") Z_j^2$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Numerical Safeguards, Provenance, and Software Interface]

*Numerical safeguards.* Five guards protect the solver: (a) MBAR identifiability is verified via BFS connectedness of the overlap graph ($O_(k l) > 10^(-8)$) and strict PD conditioning of the reduced $(M - 1) times (M - 1)$ MBAR Fisher matrix ($lambda_min > 10^(-10)$ and $lambda_min > 10^(-12) lambda_max$); (b) $hat(Sigma)(eta)$ is verified SPD via diagonal positivity and correlation conditioning ($lambda_min(R_"corr") > 10^(-12) lambda_max(R_"corr")$) before Cholesky inversion (no pseudoinverse fallback); (c) strict interiority reclassifies any root within $epsilon_"root"$ of $eta_1$ or $eta_M$ as boundary-saturated; (d) zero-variance finite log-weights pass through PSIS with $hat(k) = 0.0$ while degenerate spikes map to $hat(k) = +infinity$; and (e) unconstrained coordinates enforce $P_0(theta) = -nabla_theta^2 (log pi(theta) + log |det J(theta)|)$.

*Status gating and provenance.* Default resampled draws are emitted only on *calibrated interior* fits (MBAR residual $< 10^(-11)$, $hat(k)(hat(eta)_"PSand") < 0.7$, SPD covariance, $|R(hat(eta)_"PSand") - 1| <= 10^(-4)$); *boundary saturation* (constant sign of $R(eta) - 1$) and *diagnostic failure* suppress resampled draws unless an ablation override is enabled. Across Experiments 1 to 4, the benchmark produces 871 anchor draw sets, 912 MBAR calibration calls (41 Epilepsy HC2/CR1 pairs share anchor draws), and 1,022 logged rows. Maximum gauge-fixed MBAR residual is $9.09 times 10^(-13)$ (all $< 10^(-11)$); all 875 interior calibrated fits satisfy $|R(hat(eta)_"PSand") - 1| <= 1.65 times 10^(-5)$ (median $< 2 times 10^(-11)$), alongside 5 boundary saturations in Experiment 1 and 32 PSIS failures in Experiment 2 ($M = 3$). Post-warmup NUTS divergences are $0$ across all runs, and max folded split-$hat(R)$ is $1.0315$ ($1.0255$ on Boston splits, $1.0085$ on full Epilepsy, $<= 1.0149$ across 80 direct refits). Posterior coverage uses 2.5% to 97.5% weighted quantiles and SPD-checked $chi^2_d$ ellipsoids.

#heading(level: 1, numbering: none)[Appendix C: Secondary Audits and Failure-Mode Sweeps]

#heading(level: 2, numbering: none)[C.1 Experiment 1 PSIS-LOO and Direct-NUTS Refit Audits]

Across the first 20 datasets per regime (100 total), single-pass MBAR PSIS-LOO matches analytical conjugate LOO on 80/80 misspecified grid choices (both hit $0.040$ on R1, R2, R4 and $0.0408$ on R3) and 14/20 on R0 (mean $hat(eta) = 0.701$ vs. $0.715$), with $0%$ observation-level failures ($max_i hat(k)_("LOO", i) < 0.7$, regime means $0.30$ to $0.41$) at the selected rate, but runs in $534$ to $606$ ms (comparable to 5-fold CV). Summed ELPD errors are small on R0 ($0.15$ nats) and R3 ($0.27$ nats), moderate on R4 ($2.92$ nats), and large on R1 ($36.19$ nats; dataset 10 misses by $-307.31$ nats despite $max_i hat(k)_("LOO", i) = 0.428$) and R2 ($29.60$ nats; dataset 13 misses by $-131.15$ nats at $max_i hat(k)_("LOO", i) = 0.389$). Fully reliable 10-point LOO grids occur on 20/20 (R0, R3), 5/20 (R4), and 0/20 (R1, R2).

Against fresh direct NUTS refits at $hat(eta)_"PSand"$ (50 datasets in Experiment 1, 30 in Experiment 2; 0 divergences), averaged-width relative errors are $1.11%$ to $2.59%$ (max $5.40%$) in Experiment 1 and $0.54%$ to $1.27%$ (max $2.48%$) in Experiment 2. Coordinate-wise mean relative width errors are $3.67%$ to $4.52%$ (max $15.87%$, direct-NUTS MCSE $2.39%$ to $2.53%$) in Experiment 1 and $3.08%$ to $4.92%$ (max $23.0%$ at $d = 50, M = 5$ and $19.8%$ at $M = 6$, direct-NUTS MCSE $2.24%$ to $2.67%$) in Experiment 2; mean maximum standardized MCSE ratios are $3.38$ to $4.29$ (Experiment 1) and $2.38$ to $5.66$ (Experiment 2) because direct-NUTS MCSE excludes bridge-side Monte Carlo variance.

#heading(level: 2, numbering: none)[C.2 Experiment 4a and 4b Failure-Mode Tables]

@tab-fail-conf and @tab-fail-aniso report the full 30-dataset-per-level sweeps (0 divergences, min spectral gap $0.066$, max interior residual $5.10 times 10^(-7)$) for correlated omitted-confounder bias ($d = 6, n = 150$, $z_i = rho_"conf" x_(i,1) + sqrt(1 - rho_"conf"^2) u_i$) and block-orthogonal anisotropic noise ($d = 8$, noise SD $r in {1, 2, 4, 8}$ on $x_(i,1)$ vs. $1$ on $x_(i,2:7)$).

#figure(
  text(size: 8.2pt, include "../results/tables/tab5a_exp4_confounder.typ"),
  caption: [Experiment 4a failure-mode diagnostics: correlated omitted confounder (30 datasets per level, coordinate-1 coverage of $theta^*_"KL"$ vs. $theta_"true"$, mean $|hat(theta)_1 - theta_("true", 1)| / "SD"_1$, and group-mean selected $hat(eta)$ and $hat(k)$).],
) <tab-fail-conf>

#figure(
  text(size: 8.2pt, include "../results/tables/tab5b_exp4_anisotropic.typ"),
  caption: [Experiment 4b failure-mode diagnostics: block-anisotropic variance inflation $r in {1, 2, 4, 8}$ (30 datasets per level, clean vs. noisy coordinate coverage, joint ellipsoid coverage, and clean-to-noisy CI width ratio).],
) <tab-fail-aniso>

#heading(level: 1, numbering: none)[AI Assistance Disclosure]

This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
