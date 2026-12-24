#import "../../shared/typst/paper.typ": *
#import "../../shared/typst/notation.typ": *

#show: paper.with(
  title: "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    A single learning rate can match average posterior uncertainty under misspecification while leaving individual coefficients undercovered. We estimate this rate and inspect the whole temperature path from one vectorized run of the No-U-Turn Sampler. The Multistate Bennett Acceptance Ratio (MBAR) pools draws from $M$ geometric anchors. We match a Mahalanobis trace to a sandwich estimate based on HC2, Bartlett HAC or cluster CR1 scores. A Wishart correction reduces sensitivity to the number of anchors in a separate simulation. Under uniform posterior moment and score covariance assumptions, the uncorrected rate converges sequentially to $eta^* = d / tr(H^(-1) J)$. Young's inequality and Hoeffding's lemma bound population weights with $M = O(sqrt(d_"eff") log(eta_M / eta_1))$ anchors. Finite samples can still miss overlap. Across 300 linear regressions and generalized linear models up to $d = 50$, a plug-in using the same score covariance gave similar coverage in less time. The bridge cost 1.8 to 3.0 times as much in these simulations and ran 3.3 to 8.1 times faster than bootstrap calibration or cross-validation across the benchmarks, including two real datasets. In the serial regression, joint coverage was 71.7% with HAC and 90.0% with moving-block bootstrap calibration. Clustered data provided only a split-agreement check.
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

#show table: set par(justify: false)

= Introduction

When $P_0 in {p(dot | theta) : theta in Theta}$ fails, the posterior can concentrate at the KL projection $theta^*_"KL"$ with asymptotic covariance $(n H(theta^*_"KL"))^(-1)$. The corresponding estimator has sampling covariance $(n H)^(-1) (n J) (n H)^(-1)$ @huber1967behavior @white1982maximum @kleijn2012bernstein @muller2013risk. Here $H$ is the expected loss Hessian per observation and $J$ is the variance of the total score divided by $n$. Overdispersion, heavy tails, heteroskedasticity and dependence can inflate variance in some directions and lead to undercoverage @grunwald2017inconsistency. Generalized Bayesian updating tempers the likelihood by $eta > 0$ @bissiri2016general:
$
  pi_eta (theta | y) = 1 / Z(eta) pi(theta) exp(-eta L(theta)), quad L(theta) = sum_(i=1)^n ell_i (theta),
$ <eq-genbayes>
with $ell_i (theta) = -log p(y_i | x_i, theta)$ and $Z(eta) = integral pi(theta) exp(-eta L(theta)) dif theta$. Fractional and loss-based updates have been studied for contraction and robustness @bhattacharya2019bayesian @miller2019robust @jewson2018principles @knoblauch2022optimization @matsubara2022robust @mclatchie2025predictive.

If only one rate is needed, a plug-in estimate @holmes2017assigning @lyddon2019general followed by one MCMC fit is inexpensive. Our same-meat plug-in uses the same leverage or dependence correction as the bridge. SafeBayes @grunwald2017inconsistency, $K$-fold cross-validation and Generalized Posterior Calibration (GPC) @syring2019calibrating @wu2023comparison can require tens to hundreds of fits. Our single-anchor baseline reuses draws from $eta = 1$. This extrapolates well beyond the local power-scaling diagnostic of @kallioinen2024detecting when $eta << 1$, where a few draws can dominate @agapiou2017importance @chatterjee2018sample.

The bridge is useful when the sensitivity of the answer to $eta$ matters. We run BlackJAX NUTS at $M$ geometric anchors $eta_1 < dots < eta_M$ in parallel and combine their draws by MBAR @bennett1976efficient @geyer1994estimating @meng1996simulating @kong2003theory @tan2004likelihood @shirts2008statistically. The same pool gives posterior moments, Pareto-smoothed importance sampling (PSIS) diagnostics @zhang2009new @vehtari2017practical @vehtari2024pareto and leave-one-out scores. We check weight stability at 50 grid points and the selected rate. Theorem 2 concerns the exact population mixture over the entire interval.

Theorem 1 and Proposition 1 describe the limiting trace and why it can mask location bias and anisotropy. We compare the scalar adjustment with a full sandwich transformation @ribatet2012bayesian @muller2013risk and estimate the effect of the $(d+2)/N_"eff"$ inverse-covariance bias in a separate experiment.

= Method: The MBAR Path-Sandwich Bridge

Let $y = (y_1, dots, y_n)$ have covariates $X in RR^(n times d)$ and $theta in Theta subset.eq RR^d$, with loss $ell_i (theta) = -log p(y_i | x_i, theta)$, $L(theta) = sum_i ell_i (theta)$, score $g_i (theta) = nabla_theta ell_i (theta)$, $H_"lik" (theta) = sum_i nabla_theta^2 ell_i (theta)$, and $P_0 (theta) = -nabla_theta^2 log pi(theta)$.

== Why Single-Anchor Reweighting Collapses

Reweighting draws from $eta_0 = 1$ to $eta < 1$ multiplies their weights by $exp((1 - eta) L(theta))$ @owen2000safe @kallioinen2024detecting. In a full-space quadratic model with Gaussian prior precision $P_0$, the second moment is finite exactly when $P_0 + (2 eta - eta_0) H_"lik"$ is positive definite. The flat-prior model fails for $eta <= eta_0 / 2$. At equality a proper normalized prior gives $Z(0) = 1$. Even a finite variance can grow exponentially in $d_"eff"$. We monitor $hat(k) >= 0.7$ and effective sample size (ESS) @kish1965survey.

== Single-Pass Multi-Anchor MBAR Reweighting

We place $M$ geometric anchors across $[eta_"min", eta_"max"]$:
$
  eta_1 = eta_"min" < eta_2 < dots < eta_M = eta_"max", quad eta_k = eta_"min" (eta_"max" / eta_"min")^((k - 1) / (M - 1)).
$ <eq-anchors>
Vectorized BlackJAX NUTS (@hoffman2014nuts @bradbury2018jax @cabezas2024blackjax) draws $S_k = S$ samples/anchor simultaneously ($N = M S$ pooled draws ${theta^((m))}$, losses $L_m$), monitored via folded split-$hat(R)$ and bulk ESS @vehtari2021rank. Pooled draws represent $q_"MBAR" (theta) = M^(-1) sum_k pi_(eta_k) (theta)$ @kong2003theory @shirts2008statistically; relative free energies $f_k = -log [Z(eta_k) / Z(eta_1)]$ ($f_1 = 0$) solve
$
  hat(f)_k = -log sum_(m=1)^N exp(-eta_k L_m) / (sum_(j=1)^M S_j exp(-eta_j L_m + hat(f)_j)), quad k = 1, dots, M,
$ <eq-mbar-sc>
minimizing the strictly convex objective
$
  Phi(f) = 1 / N sum_(m=1)^N log(sum_(j=1)^M S_j exp(-eta_j L_m + f_j)) - sum_(k=1)^M (S_k / N) f_k
$ <eq-mbar-obj>
on $f_1 = 0$ (initialization by thermodynamic integration @gelman1998simulating, up to 20 fixed-point steps, then damped Newton-Raphson if needed to $< 10^(-11)$, recording spectral gap $lambda_2 (I - O)$). For interior $eta in [eta_1, eta_M]$,
$
  log w_m (eta) = -eta L_m - log sum_(k=1)^M exp(-eta_k L_m + hat(f)_k), quad m = 1, dots, N,
$ <eq-mbar-weights>
caching $D_m = log sum_k exp(-eta_k L_m + hat(f)_k)$ once. PSIS @zhang2009new @vehtari2024pareto ($M_"tail" = min(floor(0.2 N), floor(3 sqrt(N / r_"eff")))$) returns normalized weights $tilde(w)_m (eta)$, $hat(k)(eta)$, and Kish $ESS(eta)$ (Appendix B).

== Affine-Invariant Path-Sandwich Calibration

On a 50-point log-spaced grid $cal(G) subset.eq cal(I) = [eta_1, eta_M]$, MBAR moments are
$
  hat(mu)(eta) = sum_(m=1)^N tilde(w)_m (eta) theta^((m)), quad
  hat(Sigma)(eta) = sum_(m=1)^N tilde(w)_m (eta) (theta^((m)) - hat(mu)(eta))(theta^((m)) - hat(mu)(eta))^top.
$ <eq-mbar-moments>
Linearizing $eta sum_i g_i (theta) - nabla log pi(theta) = 0$ at $hat(mu)(eta)$ gives the sandwich @godambe1960optimum @white1980heteroskedasticity @chernozhukov2003mcmc @pauli2011bayesian @varin2011overview @ribatet2012bayesian:
$
  H_"tot" (eta) = eta H_"lik" (hat(mu)(eta)) + P_0 (hat(mu)(eta)), quad
  hat(Sigma)_"sand" (eta) = H_"tot" (eta)^(-1) (eta^2 hat(J)(hat(mu)(eta); eta)) H_"tot" (eta)^(-1),
$ <eq-sand>
where centering at $hat(mu)(eta)$ vs. MAP adds only $O_p(n^(-1))$ error and an $O_p(1)$ score offset relative to $O_p(n)$ $hat(J)$. The meat $hat(J)$ supports three dependence modes:
+ *HC2 (independent):* $h_(i i) (eta) = min(0.75, eta tr(H_"tot" (eta)^(-1) nabla^2 ell_i (hat(mu)(eta))))$, $hat(J)_"HC2" = sum_i (1 - h_(i i) (eta))^(-1) g_i g_i^top$ @mackinnon1985some.
+ *Bartlett HAC (serial):* With $tilde(g)_i = (1 - h_(i i) (eta))^(-1/2) g_i$, $hat(Gamma)_l = sum_(i=l+1)^n tilde(g)_i tilde(g)_(i-l)^top$, whitened AR(1) $hat(rho) = clip(tr(H_"tot"^(-1) hat(Gamma)_1) / tr(H_"tot"^(-1) hat(Gamma)_0), 0, 0.90)$, $hat(alpha)_1 = 4 hat(rho)^2 / (1 - hat(rho)^2)^2$, and $b_n = clip(max(1.1447 (hat(alpha)_1 n)^(1/3), 4 (n / 100)^(2/9)), 1, max(1, floor(n / 4)))$ @newey1987simple @andrews1991heteroskedasticity @newey1994automatic,
  $
    hat(J)_"HAC" = hat(Gamma)_0 + sum_(l=1)^(min(ceil(b_n), n - 1)) max(0, 1 - l / (b_n + 1)) (hat(Gamma)_l + hat(Gamma)_l^top),
  $ <eq-hac>
  keeping @eq-hac PSD and continuous in $eta$ (any PSD floor is applied in whitened coordinates $L^top hat(J)_"HAC" L$, $H_"tot"^(-1) = L L^top$).
+ *CR1 (clustered):* For $G >= 2$ clusters ($n > d$) with $S_g = sum_(i in C_g) g_i$ @liang1986longitudinal,
  $
    hat(J)_"cluster" = G / (G - 1) (n - 1) / (n - d) sum_(g=1)^G S_g S_g^top.
  $ <eq-cluster>

We calibrate $hat(Sigma)(eta)$ against $hat(Sigma)_"sand"(eta)$ via the affine-invariant Mahalanobis ratio (SPD-checked Cholesky, Appendix B) and its Wishart-debiased form ($N_"eff"(eta) > d + 2$):
$
  R(eta) = 1 / d tr(hat(Sigma)(eta)^(-1) hat(Sigma)_"sand" (eta)), quad
  R_"deb"(eta) = (N_"eff"(eta) - d - 2) / N_"eff"(eta) dot R(eta).
$ <eq-ratio>
The trace in @eq-ratio matches the expected squared Mahalanobis radius to $d = EE[chi^2_d]$ @takeuchi1976distribution @ribatet2012bayesian. It differs from the precision comparison in @lyddon2019general. An invertible linear change of coordinates leaves the trace unchanged when both covariances and the prior transform together. Numerical conditioning checks can reject one representation and accept another.

For independent Gaussian draws with equal weights, the factor in $R_"deb"$ corrects the upward bias from inverting the covariance with divisor $N$. With weighted MCMC draws we substitute Kish $N_"eff" = 1 / sum_m tilde(w)_m^2$. This approximates the $O((d + 2) / N_"eff")$ correction and ignores autocorrelation. The reciprocal criterion $R_"recip"(eta) = [d^(-1) tr(hat(Sigma)_"sand"^(-1) hat(Sigma))]^(-1)$ instead inverts the noisy sandwich, introducing potential $O(d/n)$ bias and a harmonic versus arithmetic mean discrepancy (Section 4.2).

Let $R_"fit"$ denote the chosen ratio. We prefer the highest upward crossing with both endpoint estimates $hat(k) < 0.7$. If none passes, we try the upward bracket with the smallest maximum $hat(k)$. We consider downward crossings only when no upward crossing exists. Brent refinement ($10^(-9)$) precedes a fresh check at the selected rate. Default resampling requires an interior root, MBAR convergence, positive definite posterior covariance, $hat(k) < 0.7$ and $|R_"fit" - 1| <= 10^(-4)$.

== Simultaneous Single-Pass PSIS-LOO Diagnostics

Leave-one-out scoring uses $log w_(m, -i)(eta) = log w_m (eta) + eta ell_(m, i)$ @vehtari2017practical audited via $max_i hat(k)_("LOO", i)(eta)$. In our experiments predictive LOO often drives $eta$ to the lower boundary under overdispersion @mclatchie2025predictive. ELPD can err under outliers even when $max_i hat(k)_("LOO", i) < 0.7$ (Appendix C). For each observation we normalize the smoothed leave-one-out weights $tilde(w)_(m,-i)$ and compute the expected log predictive density (ELPD) estimate
$
  sum_(i=1)^n log(sum_(m=1)^N tilde(w)_(m,-i)(eta) exp(-ell_(m,i))).
$
The untempered likelihood scores the held-out observation. We report this predictive score separately from calibration.

#algorithm(title: "Single-Pass MBAR Path-Sandwich Calibration")[
  *Input:* Data $(X, y)$, loss $ell_i$, prior $pi$, $[eta_1, eta_M]$, meat mode (HC2, HAC, CR1), anchor count $M$. *Output:* $hat(eta)_"PSand"$, status, residual $|R_"fit" - 1|$, resampled draws on success, diagnostics $(hat(k), ESS, "res"_"MBAR", lambda_2(I - O))$.
  + Set geometric anchors @eq-anchors and run *one* vectorized NUTS pass across all $M$ anchors ($N = M S$ draws, $hat(R)$, ESS, losses $L_m$).
  + Solve @eq-mbar-sc on @eq-mbar-obj to $< 10^(-11)$, record $lambda_2(I - O)$, and cache $D_m$.
  + On 50-point grid $cal(G) subset.eq [eta_1, eta_M]$, evaluate PSIS-MBAR weights @eq-mbar-weights, moments @eq-mbar-moments, sandwich @eq-sand, and ratio @eq-ratio.
  + Refine the chosen crossing of $R_"fit"(eta) = 1$ via Brent's method, check PSIS and the residual at $hat(eta)_"PSand"$, and return gated summaries and $S_"out"$ resampled draws.
]

= Theoretical Guarantees

Proofs and a fixed-data PSIS truncation remark appear in Appendix A.

#theorem(title: "Fixed-Data Uniform Convergence and Sequential Sandwich Calibration (Raw Self-Normalized Estimator)")[
  Let $cal(I) = [eta_1, eta_M]$ ($0 < eta_1 < eta_M < infinity$) with $M >= 2$ anchors and $S_k = N / M$ ergodic draws per anchor from $pi_(eta_k)(theta | y)$. Let $hat(mu)_N^("raw")(eta)$ and $hat(Sigma)_N^("raw")(eta)$ denote moments under raw self-normalized MBAR weights.
  (a) *Fixed-data MBAR convergence:* Fix $(X, y)$ with $0 < Z(eta) < infinity$ on $cal(I)$, finite endpoint second moments $integral (1 + norm(theta)^2) pi_(eta_k)(theta | y) dif theta < infinity$ ($k in {1, M}$), ergodic SLLN/CLT for functions bounded by $1 + norm(theta)^2$ and MBAR scores, and $epsilon_"MBAR" = o(N^(-1/2))$. As $N -> infinity$: (i) $hat(f) ->^p f$ at rate $O_p(N^(-1/2))$ (the known semiparametric Cramér-Rao bound @kong2003theory @shirts2008statistically applies to i.i.d. draws. For ergodic MCMC the CLT uses long-run score covariances @li2023understanding); and (ii)
  $
    sup_(eta in cal(I)) norm(hat(mu)_N^("raw")(eta) - EE_(pi_eta)[theta]) ->^p 0, quad
    sup_(eta in cal(I)) norm(hat(Sigma)_N^("raw")(eta) - Cov_(pi_eta)(theta))_F ->^p 0.
  $
  (b) *Sequential large-sample sandwich calibration:* Assume misspecified LAN regularity @kleijn2012bernstein with unique interior KL minimizer $theta^*_"KL"$, positive-definite $H = lim n^(-1) EE[H_"lik"(theta^*_"KL")]$ and $J = lim n^(-1) Var(sum_i g_i(theta^*_"KL"))$, smooth positive prior near $theta^*_"KL"$, uniform $n^(-1) H_"lik"(theta) ->^p H$ on $O_p(n^(-1/2))$-balls, and uniform localized posterior concentration with integrable second moments ($sup_(cal(I)) norm(EE_(pi_eta)[theta] - theta^*_"KL") = O_p(n^(-1/2))$, $sup_(cal(I)) norm(n Cov_(pi_eta)(theta) - (eta H)^(-1))_F ->^p 0$). Assume standard meat-consistency conditions:
  - *HC2:* i.i.d. sampling ($EE[g_i(theta^*_"KL")] = 0$; in Experiment 1, R0, R1, R2 and R4 use independent rows conditional on the generating coefficients. R2 has random-design heteroskedasticity, R1 lacks a fourth moment and R3 has serial dependence), finite fourth score moments, local score-derivative envelope regularity, and $max_i h_(i i) ->^p 0$;
  - *Bartlett HAC:* strong mixing, zero-mean score, moment, and plug-in bandwidth conditions @andrews1991heteroskedasticity @newey1994automatic with $b_n ->^p infinity$ and $b_n / n^(1/2) ->^p 0$;
  - *CR1 cluster:* independent clusters ($G -> infinity, n > d$), cluster-score centering $n^(-1) sum_g EE[S_g] EE[S_g]^top -> 0$, balanced/non-dominant fourth-moment LLN, and local score-derivative regularity @liang1986longitudinal.
  Then in the sequential limit $N -> infinity$ followed by $n -> infinity$ (or along any joint sequence with bounded overlap conditioning and raw MC errors $o_p(n^(-1/2))$ for $hat(mu)$ and $o_p(n^(-1))$ for $hat(Sigma)$),
  $
    sup_(eta in cal(I)) abs(R_(n, N)^("raw")(eta) - eta / d tr(H^(-1) J)) ->^p 0.
  $
  Hence whenever $eta^* = d / tr(H^(-1) J) in (eta_1, eta_M)$, $hat(eta)_"PSand"^("raw") ->^p eta^*$ and $(eta^* n H)^(-1)$ matches the frequentist sandwich in Mahalanobis trace: $tr((eta^* H)(H^(-1) J H^(-1))) = d$.
]

PSIS alters only $M_"tail" = O(sqrt(N))$ bounded upper-tail weights, preserving fixed-data consistency (Appendix A); direct NUTS refits check the distribution at the chosen rate and cannot detect bias in rate selection.

#theorem(title: "Weight Boundedness and Geometric Anchor-Spacing Bound")[
  Let $psi(eta) = log Z(eta)$ be the log-partition function of @eq-genbayes. The population bridge weight is $w_"MBAR"(theta; eta) = pi_eta(theta) / q_"MBAR"(theta)$.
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

We use $C_0 = 1.6$ as a design choice. On $[0.04, 1.25]$ ($C_0 = 1.6, d_"eff" = d$), with a minimum of 3 anchors, Theorem 2(c) gives sufficient counts of $M = 3$ ($d <= 8.6$), $M = 4$ ($d <= 19.4$), $M = 5$ ($d <= 34.6$), and $M = 6$ ($d <= 54.0$); since $1 / (M e^(C_0))$ is conservative ($3.4%$ to $6.7%$), Experiment 2 measures overlap directly. We did not verify the curvature supremum for the GLMs. Using $d$ as a proxy for $d_"eff"$ makes this a heuristic there.

#proposition(title: "Well-Specified Rates, Trace-Moment Matching, and Structural-Bias Boundary")[
  Under Theorem 1 for $hat(eta)_"PSand"^("raw")$:
  (a) *Well-specified rates:* If the joint or conditional likelihood is correctly specified ($J(theta_0) = H(theta_0)$), then $hat(eta)_"PSand"^("raw") ->^p 1$, matching standard Bayes covariance $(n H(theta_0))^(-1)$ whenever $eta_1 < 1 < eta_M$. Under $O_p(n^(-1/2))$ posterior/Hessian expansions, MC error $O_p(N_"eff"^(-1/2))$, Wishart-inverse bias $O(d/N_"eff")$, and $epsilon_"MBAR", epsilon_"root" = o(r_n)$, $hat(eta)_"PSand"^("raw") - 1 = O_p(r_n + n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$, with meat rate $r_n = n^(-1/2)$ (i.i.d. HC2, $max_i h_(i i) = O_p(n^(-1/2))$), $r_n = n^(-7/18)$ (HAC under $Gamma_l = 0$ where the $n^(2/9)$ floor dominates; $n^(-1/3)$ under general $b_n asymp n^(1/3)$), and $r_n = G^(-1/2)$ (CR1 under balanced fourth-moment condition $n^(-2) sum_g EE[norm(S_g)^4] = O(G^(-1))$).
  (b) *Location-bias boundary:* If $b = theta^*_"KL" - theta_"true" != 0$, joint ellipsoid coverage (and marginal coverage for $b_j != 0$) decays to $0$ as $n -> infinity$ for any $hat(eta)_"PSand"^("raw") ->^p eta^* > 0$, while coverage for $b_j = 0$ still depends on the covariance.
  (c) *Anisotropic covariance boundary:* Let $H^(-1/2) J H^(-1/2) = Q Lambda Q^top$ with eigenvalues $lambda_1 >= dots >= lambda_d > 0$ and mean $lambda_"avg"$. Solving $R(eta) = 1$ sets $eta^* = lambda_"avg"^(-1)$ @ribatet2012bayesian, yielding variance ratio $lambda_j / lambda_"avg"$ along eigen-direction $j$ and limiting ellipsoid statistic $sum_j (lambda_j / lambda_"avg") Z_j^2$. Nominal coverage holds when $J = c H$, whereas $lambda_j >> lambda_"avg"$ undercovers and $lambda_j << lambda_"avg"$ overcovers.
]

= Empirical Evaluation

The main tables use PSIS weights and the uncorrected trace $R$. In Theorem 1, “raw” instead refers to weights before PSIS. We report the Wishart and reciprocal comparisons separately. For each simulated dataset we record whether the target coefficient lies between the empirical 2.5% and 97.5% posterior quantiles. Marginal coverage averages these indicators over datasets and coordinates. Joint coverage counts a dataset as covered when the squared Mahalanobis distance from its target vector to the posterior mean, using the posterior covariance, falls below the 95th percentile of $chi_d^2$. An invalid covariance counts as a miss in the overall rate. We compare these frequencies with 95% across repeated datasets. A small $|R_"fit" - 1|$ only establishes how closely we matched the chosen trace criterion. For a skewed posterior this ellipsoid need not contain 95% posterior mass.

We ran the samplers in float64 JAX (v0.12.1) and BlackJAX (v1.7.1) on a 12-core Ryzen 9 5900X CPU (single-threaded BLAS, 300-step NUTS warmup). Baselines use 4 chains $times$ 500 draws (2,000 total; inner GPC: 16 bootstrap chains $times$ 250 draws $times$ 5 Robbins-Monro steps; inner 5-fold CV: 2 chains $times$ 300 draws). MBAR uses 2 chains $times$ 400 draws/anchor (2,400–4,800 pooled draws), 50-point calibration on $[0.04, 1.25]$, and resampling to 2,000 draws. With 2 chains/anchor, bridge split-$hat(R)$ reaches $1.0315$ ($> 1.01$ @vehtari2021rank; min ESS 365–582) vs. $hat(R) <= 1.016$ (min ESS $>= 1166$) for 4-chain baselines. Warm wall-clock times reflect the available cores. A single pass runs $2 M$ chains. We did not record total gradient evaluations. With 16 bootstrap draws per step, GPC resolves empirical coverage only in increments of 6.25 percentage points. The timings apply to that budget. Five-fold CV maximizes held-out log predictive density over $eta in {0.04, 0.06, 0.10, 0.16, 0.25, 0.40, 0.63, 0.90, 1.25}$. GPC starts at $eta = 1$. At step $t$ it estimates the fraction $c_t$ of bootstrap ellipsoids containing the original maximum likelihood estimate and adds $2.8 t^(-0.65) (c_t - 0.95)$ to $log eta$, keeping $eta$ within the search interval. It reuses the same bootstrap samples across steps.

Standard Bayes fixes $eta = 1$. Single-Anchor IS reweights that fit at the rate supplied by the bridge, so its timing excludes rate selection. Exact Path solves the trace equation using conjugate Gaussian moments at each rate. Same-Meat Plug-In evaluates $d / tr(H_"lik"^(-1) hat(J))$ once at the maximum likelihood fit, with the bridge's score correction at $eta = 1$ and no prior curvature, then runs NUTS. Same-Meat Exact draws directly from the Gaussian posterior at that plug-in rate. With $A = H_"lik"$ and $B = sum_i g_i g_i^top$ at the likelihood fit, Sqrt-Trace uses $sqrt(tr(A) / tr(B))$ and Lyddon uses $tr(A B^(-1) A) / tr(A)$ @lyddon2019general. We clip the plug-in rates to the search interval.

== Experiment 1: Five-Regime Frequentist Calibration Study (300 Datasets)

Each design includes an intercept. The seven predictors are independent standard normals except in R3, where each follows a stationary Gaussian process with unit marginal variance. We draw the eight coefficients independently from $Normal(0, 0.75^2)$ for each dataset. In R4 the error is
$
  1.5 (cos(1.5 x_1) - exp(-1.5^2 / 2)) + 1.1 (x_2^2 - 1) + 1.7 z + epsilon,
$
where $z$ and $epsilon$ are independent standard normals independent of the predictors. The nonlinear terms are centered and orthogonal to the linear predictors.

We simulate 60 datasets for each of five $d = 8$ linear regressions ($n_"train" = 150$, $n_"test" = 200$, working $Normal(x^top theta, 1^2)$, prior $Normal(0, 2.5^2 I_8)$): *R0* well-specified $Normal(0, 1^2)$; *R1* $1.6 t_(2.5)$ + 5% outliers ($plus.minus 7$); *R2* heteroskedastic $sigma(x_i) = 0.5 + 1.5|x_(i,1)| + 1.3|x_(i,2)| + 0.6 x_(i,3)^2$; *R3* AR(1) errors ($rho_epsilon = 0.75$, SD $1.8$) and regressors ($rho_X = 0.65$) exercising HAC; and *R4* orthogonal nonlinearities + omitted covariate ($theta^*_"KL" = theta_"true"$). We compare 3-anchor MBAR ($eta_"ref" = (0.04, 0.224, 1.25)$) against Standard Bayes, Single-Anchor IS, Exact Path, Same-Meat Exact/Plug-In, Sqrt-Trace, Lyddon @lyddon2019general, Syring-Martin GPC @syring2019calibrating (moving-block $L = 6$ on R3), and 5-Fold CV (blocked on R3).

#figure(
  image("../results/figures/fig1_path_diagnostics.svg", width: 80%),
  caption: [Path diagnostics on $[0.04, 1.25]$ (dataset 0, $d = 8$). (A) $R(eta)$ crosses $1$ at $1.018$ (R0) and $0.0668$ to $0.1496$ (R1–R4). (B) 3-anchor MBAR holds $hat(k)(eta) <= -0.53$ on the evaluated grid, while single-anchor IS exceeds $0.7$ below $eta in [0.329, 0.538]$.],
) <fig-path>

#figure(
  image("../results/figures/fig2_exp1_calibration.svg", width: 80%),
  caption: [Experiment 1 across 300 datasets ($d = 8$). (A) Marginal 95% coverage ($plus.minus 1.96$ SE). (B) Mean joint 95% coverage vs. MCMC runtime on R1–R4 (Same-Meat Exact takes $0.7$ to $1.0$ ms).],
) <fig-exp1>

#figure(
  text(size: 7.0pt, include "../results/tables/tab1_exp1_calibration.typ"),
  caption: [Experiment 1 (5 regimes $times$ 60 datasets, $d = 8$, $n_"train" = 150$, $[0.04, 1.25]$). $dagger$: moving-block GPC / blocked CV on R3. Selected $hat(k)$ (Fail%) gives mean $hat(k)(hat(eta)^*)$ and % $>= 0.7$; Path Max $hat(k)$ is the 50-point max; Single-Anchor IS timing assumes a supplied rate. Coverage includes 5 boundary-saturated MBAR fits.],
) <tab-exp1>

On the misspecified regressions (@fig-path, @fig-exp1, @tab-exp1), Standard Bayes achieved $35.0%$–$53.8%$ marginal ($0.0%$–$3.3%$ joint) on R1–R4, and Single-Anchor IS failed PSIS on $95%$–$97%$ of misspecified rates. Three-anchor MBAR had $0%$ PSIS failures across all 300 datasets ($hat(k) <= -0.61$, ESS 732–869), matched Standard Bayes on R0 ($hat(eta) = 0.991$, $95.0%$ / $91.7%$), and achieved $94.4%$–$95.4%$ marginal and $93.3%$–$95.0%$ joint coverage on R1, R2, R4 (passing-only rates on the 295 interior fits differ by $<= 0.3$ pp; all 5 boundary-saturated fits cover).

On R3 ($n = 150, rho_epsilon = 0.75$), MBAR and Same-Meat Plug-In both reached $89.8%$ / $71.7%$ vs. $94.2%$ / $90.0%$ for moving-block GPC. Across regimes, GPC took $3.28 times$–$3.67 times$ as long as MBAR ($445$–$520$ vs. $131$–$164$ ms). On R1–R4, 5-fold CV selected rates near $0.040$ ($97.9%$–$100.0%$, $4.20 times$–$4.31 times$ slower). MBAR took $1.8 times$–$2.0 times$ as long as Same-Meat Plug-In ($68$–$88$ ms; Same-Meat Exact $0.7$–$1.0$ ms), whereas Sqrt-Trace ($64.8%$–$75.6%$) and Lyddon ($72.7%$–$92.1%$) undercover.

The signed rate differences are consistent with an inverse-covariance bias of order $(d + 2)/N_"eff"$. The mean ratio $hat(eta)_"MBAR" / hat(eta)_"ExactPath"$ lies in $[0.983, 0.985]$, close to $(800 - 10)/800 = 0.9875$. The ratio was below $1.0$ on $70%$–$78%$ of datasets (Appendix C).

== Experiment 2: High-Dimensional GLM Scaling and Wishart Debiasing

We simulate overdispersed Poisson GLMs (Negative Binomial $Var(Y) = mu + mu^2$, $d in {5, 15, 30, 50}$, $n = max(180, 7 d)$, 20 datasets/$d$, $max |x^top theta| = 7.91 < 20.0$) and a $d = 20$ Binomial GLM ($m = 10$, Beta-Binomial $kappa = 2.0$, 20 datasets), comparing $M in {1, 3, 5, 6}$ against Standard Bayes, Same-Meat Plug-In, Lyddon, and 5-Fold CV (paired subsets of 10–20 datasets). Both models include an intercept, independent $Normal(0, 0.8^2 / (d - 1))$ predictors and a $Normal(0, 2.5^2 I_d)$ prior. The Poisson log mean has intercept $1.25$ and independent $Normal(0, 0.55^2)$ slopes. The binomial log odds have intercept $0.1$ and independent $Normal(0, 0.65^2)$ slopes. For mean success probability $p$ we draw an observation-specific probability from $"Beta"(kappa p, kappa (1-p))$ before sampling the binomial count. The Poisson implementation extends the exponential quadratically above 20.0. No recorded predictor reached the threshold. The generating coefficient is an approximate population target for this extended loss.

#figure(
  image("../results/figures/fig3_highdim_scaling.svg", width: 80%),
  caption: [Experiment 2 Poisson GLM scaling ($d = 5$–$50$). (A) Grid-max $hat(k)$ on $[0.04, 1.25]$: $M = 1$ fails everywhere, $M = 3$ crosses $0.7$ by $d = 30$ (0.00 at $d = 15$ is a flat-top tie sentinel), while $M = 5, 6$ stay negative. (B) MBAR runs $4.3 times$–$5.8 times$ faster than 5-fold CV.],
) <fig-highdim>

#figure(
  text(size: 6.8pt, include "../results/tables/tab2_exp2_highdim.typ"),
  caption: [Experiment 2 GLM scaling ($d = 5$–$50$ Poisson; $d = 20$ Binomial, 20 datasets each). Val/Pass/N: valid SPD ellipsoids, passing fits, attempted datasets. ESS: Kish ESS (IS/MBAR) or median bulk ESS (MCMC); $d = 15, M = 3$ Path Max $hat(k) = 0.00$ is a tie sentinel.],
) <tab-highdim>

In @fig-highdim and @tab-highdim, $M = 5, 6$ pass 20/20 calibrations across all five tasks ($94.7%$–$97.0%$ marginal, $85.0%$–$95.0%$ joint), running $4.33 times$–$5.77 times$ faster than 5-fold CV ($1,782$–$1,989$ vs. $9,435$ ms at $d = 50$), while Same-Meat Plug-In runs $2.7 times$–$3.0 times$ faster than MBAR ($657$ ms at $d = 50$) with no significant paired difference in joint coverage (McNemar $p >= 0.0625$). Lyddon drops to $5.0%$ joint at $d = 50$.

With 0 failures in 20 independent trials the one-sided 95% upper limit is still 13.9%. The anchor counts in Theorem 2 are sufficient under its curvature assumption. Fewer can work, as at $d = 50$ with $M = 5$. In the grid comparison, $M = 1$ fails on $85%$–$100%$ of rates, $M = 3$ fails at $d = 30$ ($65%$) and $d = 50$ ($95%$, ESS 31), and $M = 5 -> 6$ at $d = 50$ lifts ESS ($459 -> 879$) and spectral gap ($0.0121 -> 0.0203$; refit audits in Appendix C).

With the uncorrected trace in @eq-ratio, $hat(eta)_"MBAR" / hat(eta)_"SameMeat"$ drops from $0.971$ ($d = 5$) to $0.741$ ($d = 50, M = 5$) and $0.800$ ($M = 6$; $1.079$ $M$-shift).

A separate comparison used 20 datasets per linear regime (R0 and R1) and 10 per Poisson dimension ($d = 30, 50$), with fresh sampling seeds. With $R_"deb"$ in @eq-ratio, $d = 8$ $hat(eta)_"MBAR" / hat(eta)_"ExactPath"$ improves from $0.980$ to $0.991$ (R0) and $0.993$ (R1), and at $d = 50$ the mean ratio of rates for $M = 6$ versus $M = 5$ falls from $1.069$ to $1.008$, leaving $hat(eta) / hat(eta)_"SameMeat"$ at $0.850$ ($M = 5$: $95.2%$ / $70.0%$) and $0.857$ ($M = 6$: $94.4%$ / $80.0%$) vs. Same-Meat Plug-In ($92.4%$ / $60.0%$). The remaining roughly 14% difference could reflect finite-sample geometry or Monte Carlo error. Varying $M$ changes both spacing and total draw count. Conversely, $R_"recip"$ inverts noisy $hat(J)$, inflating $hat(eta) / hat(eta)_"SameMeat"$ to $1.107$–$1.359$ ($d = 8$), $1.617$ ($d = 30$, $40.0%$ joint), and $1.603$–$1.615$ ($d = 50$, $0.0%$ joint).

== Experiment 3: Real-World Misspecified Case Studies

We run 40 50/50 splits $(D_A, D_B)$ (standardized on $D_A$, fixed-design conditional CV) on *Boston Housing* (@harrison1978hedonic, $n = 506$, $d = 14$, working $sigma = 1.0$, prior $Normal(0, 5.0^2 I_(14))$) and *Epilepsy* (@thall1990some, $n = 236$, 59 patients, 29 vs. 29 splits, Poisson GLM, $d = 6$, prior $Normal(0, 3.0^2 I_6)$), comparing the fit on $D_A$ with a lightly penalized estimate $hat(theta)_B$. Boston models median home value in units of 2,000 dollars using all 13 standardized predictors and an intercept. The Epilepsy model includes an intercept, treatment, centered $log("baseline count"/4)$, centered log age, the treatment interaction with log baseline and a fourth-visit indicator (V4). We keep each patient's visits together in splits and CV folds. We use $hat(mu)_(A,j) plus.minus 1.96 sqrt(2) hat(s)_(A,j)$ with posterior standard deviation $hat(s)_(A,j)$ for marginal agreement and $2 hat(Sigma)_A$ for the joint ellipsoid. This approximation assumes independent fits with comparable sampling variances. We report unscaled posterior widths. Test LPD averages the log posterior predictive density over observations in $D_B$. Repeated splits reuse the same observations, so the standard errors describe variation across splits.

#figure(
  text(size: 7.2pt, include "../results/tables/tab3_exp3_real.typ"),
  caption: [Experiment 3 50/50 split-half agreement and test LPD over 40 splits on Boston ($d = 14$, 253 vs. 253) and Epilepsy ($d = 6$, 29 vs. 29 patients). Single-Anchor IS timing assumes a supplied rate.],
) <tab-real>

#figure(
  text(size: 6.8pt, include "../results/tables/tab4_exp3_epil_params.typ"),
  caption: [Full-dataset Epilepsy Poisson GLM ($n = 236$, 59 patients) 95% intervals vs. Cluster CR1 Wald (Trt(progabide) at centered $log("base"/4) = 0$). MBAR Cluster ($hat(eta) = 0.122$, $hat(k) = -1.33$, ESS 932, MBAR res. $0.0$, root res. $1.0 times 10^(-14)$) takes $325$ ms vs. $2,707$ ms for 5-fold CV.],
) <tab-epil>

#figure(
  image("../results/figures/fig4_real_and_failure.svg", width: 80%),
  caption: [(A) Full-dataset Epilepsy 95% intervals vs. CR1 Wald. (B) Experiment 4a confirms Proposition 1(b) (95% Wilson bars): as $rho_"conf"$ grows, scalar tempering keeps $theta^*_"KL"$ coverage near 95% while $theta_"true"$ coverage falls to 0%.],
) <fig-real-fail>

On Boston (@tab-real), Standard Bayes had $57.5%$ marginal and $2.5%$ joint agreement. Single-Anchor IS failed on 100% of splits. Three-anchor MBAR reached $93.8%$ (SE $0.0123$) and $90.0%$ (SE $0.0480$), with $0%$ failures and mean $hat(k) = -0.67$. It took $397$ ms against $3,188$ ms for CV (mean paired speedup $8.13 times$). Same-Meat Plug-In reached $93.0%$ and $87.5%$ in $279$ ms.

On all 59 Epilepsy patients (@tab-epil, @fig-real-fail A), MBAR Cluster ($hat(eta) = 0.122$, $325$ ms) gave a treatment interval of $[-0.704, -0.006]$. The CR1 Wald interval $[-0.703, 0.009]$ had similar width ($0.698$ vs. $0.712$), but included zero. For V4 the bridge interval was $+128%$ wider ($[-0.481, 0.118]$ vs. $[-0.292, -0.030]$).

Across 40 splits, marginal agreement was $54.6%$ for Standard Bayes, $77.1%$ for HC2 and $85.4%$ for MBAR Cluster. Joint agreement was $42.5%$ for both MBAR Cluster and Same-Meat Cluster ($84.2%$ marginal, $142$ ms). MBAR Cluster took $259$ ms against $2,043$ ms for CV (mean paired speedup $7.84 times$). At $G = 29$, split noise, CR1 bias and anisotropy could all affect agreement. We have no clustered simulation with known truth to separate their effects.

== Experiment 4: Failure Modes, Sandwich-Warp, and Small-$n$ Quasi-Separated GLM

In Experiment 4a we draw independent standard normal predictors and use an intercept. The response is $x^top theta_"true" + 1.8 z + epsilon$, where $theta_"true" = (0.4, 0.8, -0.6, 0.5, -0.4, 0.3)$, $z$ is the omitted predictor defined in Appendix C, and $u$ and $epsilon$ are independent standard normals independent of the predictors. The first slope shifts by $1.8 rho_"conf"$ at the KL projection. In Experiment 4b we split 180 observations equally between two blocks. Only the first slope predictor varies in the first block, and only the other six vary in the second. Active predictors are independent $Normal(0, 2)$ variates, inactive predictors are zero, and both blocks include an intercept. We draw the coefficients independently from $Normal(0, 0.7^2)$. Gaussian errors have standard deviations $r$ and 1, respectively. Both sweeps use a working error variance of one and independent $Normal(0, 2.5^2)$ priors.

Two sweeps with 30 datasets per level (Appendix C) illustrate Proposition 1(b)-(c). Under correlated omitted-confounder bias (@fig-real-fail B, $rho_"conf" in {0.0, 0.25, 0.50, 0.75, 0.90}$), MBAR keeps $theta^*_"KL"$ coverage at $90.0%$–$100.0%$ ($hat(k) in [-1.63, -1.51]$) while $theta_"true"$ coverage falls from $96.7%$ (Wilson $[83.3%, 99.4%]$) to $16.7%$ ($0.25$) and $0.0%$ ($>= 0.50$) as $|hat(theta)_1 - theta_("true", 1)| / "SD"_1$ climbs $0.75 -> 15.04$ and $hat(eta)$ rises $0.246 -> 0.626$. Under block-orthogonal anisotropy ($r in {1, 2, 4, 8}$), scalar $hat(eta)$ keeps $83.3%$–$96.7%$ joint coverage, while noisy-coordinate coverage falls to $80.0%$ ($r = 2$), $83.3%$ ($r = 4$), and $46.7%$ ($r = 8$) and clean coordinates over-cover ($98.9%$–$100.0%$).

_Post-hoc Ribatet/Müller sandwich-warp & small-$n$ quasi-separated GLM._ Applying $tilde(theta) = hat(mu) + C(theta - hat(mu))$ ($C = hat(Sigma)_"sand"^(1/2) hat(Sigma)(1)^(-1/2)$ @ribatet2012bayesian @muller2013risk) to $eta = 1$ draws improves noisy-coordinate coverage in Experiment 4b (20 datasets/level; at $r = 8$: $95.0%$ noisy, $96.7%$ clean, $100.0%$ joint in $61.7$ ms vs. $60.0%$ noisy / $90.0%$ joint for MBAR), with a different result under heteroskedasticity. On the first 20 R2 datasets, the warp gave $91.9%$ marginal and $80.0%$ joint coverage ($192.9$ ms). The uncorrected bridge gave $93.75%$ and $90.0%$ on those same datasets, compared with $95.4%$ and $95.0%$ across all 60.

For the small binomial study we use an intercept and five independent standard normal predictors with coefficient vector $(0, 2.2, -2.0, 1.5, -1.2, 0.8)$. We generate counts as in Experiment 2, flooring each beta shape parameter at $10^(-4)$. On this skewed small-$n$ quasi-separated Binomial-Logistic GLM ($d = 6$, $n = 40$, $m = 3$, Beta-Binomial $kappa = 1.5$, prior $Normal(0, 2.0^2 I_6)$, 30 datasets), Standard Bayes gets $88.9%$ / $93.3%$ (width $1.79$), Sandwich-Warp gives joint coverage of $83.3%$ (25/30, $91.7%$ marginal, width $2.16$), and Same-Meat (MLE) gives the widest intervals ($hat(eta) = 0.502$, $98.3%$ / $100.0%$, width $2.33$). Wishart-debiased MBAR ($hat(eta) = 0.603$, $95.6%$ / $100.0%$, width $2.18$) covers all 30 joint targets, as does Same-Meat (MAP) ($hat(eta) = 0.650$, $95.0%$ / $100.0%$, width $2.13$, McNemar $p = 1.00$; reciprocal MBAR biases upward to $hat(eta) = 0.983$, $88.9%$ / $90.0%$).

= Discussion and Limitations

A plug-in is a reasonable choice for a single fit. In the simulation comparisons the bridge took $1.8 times$–$3.0 times$ as long as Same-Meat Plug-In and $1.9 times$–$3.2 times$ as long as Standard Bayes. It ran $3.3 times$–$8.1 times$ faster than the tested GPC and 5-fold CV procedures across the benchmarks. These comparisons hold the working likelihood fixed. They leave open how estimating dispersion or fitting patient effects would change the results.

At $d = 50$, the Wishart correction reduced the ratio of rates for six versus five anchors from $1.069$ to $1.008$. Kish ESS ignores autocorrelation, and the reciprocal criterion gave $0%$ joint coverage. Neither increasing the draw count nor correcting the inverse covariance addresses anisotropy. At $r = 8$, noisy-coordinate coverage was $60.0%$ for the corrected bridge and $95.0%$ for Sandwich-Warp @ribatet2012bayesian @muller2013risk. The warp gave $80.0%$ joint coverage on heteroskedastic R2 and $83.3%$ on the small binomial problem. The wide V4 interval ($+128%$) illustrates the difficulty of applying a common scale to all coefficients.

Separated modes can increase $G_k$ and prevent chains from mixing. Inspect both $hat(R)$ and $hat(k)(eta)$. With 2 chains of 400 draws per anchor, split-$hat(R)$ reached $1.0315 > 1.01$ @vehtari2021rank. We recommend 4 chains per anchor for applications.

= Conclusion

One set of anchor chains lets us examine the learning-rate path and resample at a selected rate. Under the uniform assumptions of Theorem 1, the uncorrected estimator converges sequentially to $eta^* = d / tr(H^(-1) J)$. The $O(sqrt(d_"eff") log(eta_M / eta_1))$ spacing rule bounds population weights. Neither result guarantees nominal coverage. Serial regression gave $71.7%$ joint coverage with Bartlett HAC versus $90.0%$ with moving-block GPC. The Epilepsy splits gave $42.5%$ joint agreement with CR1. The main reason to pay for the bridge is to see how the posterior and the weight diagnostics change with the learning rate.

#heading(level: 1, numbering: none)[Appendix A: Proofs]

*Theorem 1.* *(a)* Shared support on the 1D exponential family ensures a connected overlap graph and PD gauge-fixed Hessian of @eq-mbar-obj, giving unique $hat(f) ->^p f$ at $O_p(N^(-1/2))$ ($epsilon_"MBAR" = o(N^(-1/2))$) @kong2003theory @shirts2008statistically @li2023understanding. Write $tilde(u)(theta; eta) = exp(-eta L) / (M^(-1) sum_k exp(-eta_k L + f_k))$ for the unnormalized population weight. For $eta = (1 - lambda) eta_1 + lambda eta_M$, convexity gives $exp(-eta L) <= exp(-eta_1 L) + exp(-eta_M L)$, so $tilde(u)(theta; eta) <= C_1 := M max(1, e^(-f_M))$ uniformly. Endpoint second moments give $EE_(q_"MBAR")[1 + norm(theta)^2] < infinity$, and $hat(f)$ perturbs $tilde(u)$ by $1 + O_p(N^(-1/2))$; bracketing $cal(I)$, applying the ergodic SLLN, and dividing by $inf_(cal(I)) Z(eta)/Z(eta_1) > 0$ yields uniform moment convergence. *(b)* Taking $N -> infinity$ first removes MC error. Localized concentration gives $sup_(cal(I)) norm(hat(mu)_N^("raw")(eta) - theta^*_"KL") = O_p(n^(-1/2))$, $sup_(cal(I)) norm(n hat(Sigma)_N^("raw")(eta) - (eta H)^(-1))_F ->^p 0$, and $n^(-1) H_"tot" ->^p eta H$ uniformly; each meat (HC2, HAC @andrews1991heteroskedasticity @newey1994automatic, CR1 @liang1986longitudinal) gives $n^(-1) hat(J) ->^p J$ uniformly, yielding $sup_(cal(I)) |R_(n, N)^("raw")(eta) - (eta/d) tr(H^(-1) J)| ->^p 0$ and $hat(eta)_"PSand"^("raw") ->^p eta^*$. *(PSIS remark: bounded weights $<= C_1$ and $M_"tail" = O(sqrt(N)) = o(N)$ altered ranks contribute $<= O_p(R^2 M_"tail" / N) + 2 C_1 N^(-1) sum_m (1 + norm(theta^((m)))^2) bb(1)_(norm(theta^((m))) > R) -> 0$.)* #h(1fr) $square$

*Theorem 2.* *(a)* Direct integration gives $1 + chi^2(pi_eta || pi_(eta_0)) = Z(eta_0) Z(2 eta - eta_0) / Z(eta)^2$, yielding $(eta^2 / (eta_0 (2 eta - eta_0)))^(d/2)$ ($2 eta > eta_0$) for quadratic $Z(t)$. *(b)* For $eta = (1 - lambda) eta_k + lambda eta_(k+1)$, keeping terms $k, k+1$ ($a_j = Z(eta_j)^(-1)$) and applying weighted AM-GM gives $a_k exp(-eta_k L) + a_(k+1) exp(-eta_(k+1) L) >= (a_k / (1 - lambda))^(1 - lambda) (a_(k+1) / lambda)^lambda exp(-eta L)$, so $w_"MBAR"(theta; eta) <= M (1 - lambda)^(1 - lambda) lambda^lambda exp(G_k(lambda))$ and any non-degenerate upper-tail GPD limit has $k(eta) <= 0$ @vehtari2024pareto. *(c)* Since $psi''(t) = Var_(pi_t)(L) <= (d_"eff" / 2) t^(-2)$, $psi(t) + (d_"eff" / 2) log t$ is concave, giving $G_k(lambda) <= (d_"eff" / 2) log(((1 - lambda) + lambda e^Delta) / e^(lambda Delta)) <= d_"eff" Delta^2 / 16$ by Hoeffding's lemma on $X in {0, Delta}$ ($PP(X = Delta) = lambda$), whence $M = 1 + ceil(sqrt(d_"eff" / (16 C_0)) log(eta_M / eta_1))$. #h(1fr) $square$

*Proposition 1.* *(a)* Under $J(theta_0) = H(theta_0)$, $eta^* = 1$. Expanding $n^(-1) hat(Sigma)_N^("raw")(eta)^(-1) = eta H + O_p(n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$, $n^(-1) H_"tot" = eta H + O_p(n^(-1/2))$, and $n^(-1) hat(J) = H + O_p(r_n + n^(-1/2))$ gives $R_(n, N)^("raw")(eta) = eta + O_p(r_n + n^(-1/2) + N_"eff"^(-1/2) + d/N_"eff")$ with $r_n = n^(-1/2)$ (HC2), $n^(-7/18)$ (HAC under $Gamma_l = 0$, $n^(2/9)$ floor; $n^(-1/3)$ for $b_n asymp n^(1/3)$ @andrews1991heteroskedasticity), and $G^(-1/2)$ (CR1). *(b)* Since $hat(mu) = theta^*_"KL" + O_p(n^(-1/2))$ and posterior SD is $O_p((eta^* n)^(-1/2))$, $sqrt(n) norm(hat(mu) - theta_"true") -> +infinity$, driving coverage to $0$. *(c)* In eigenbasis $u = Q^top H^(1/2)(theta - theta^*_"KL")$, covariances are $(eta n)^(-1) I_d$ and $n^(-1) diag(lambda_1, dots, lambda_d)$, giving $eta^* = lambda_"avg"^(-1)$, ratio $lambda_j / lambda_"avg"$, and statistic $sum_j (lambda_j / lambda_"avg") Z_j^2$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Numerical checks and interpretation]

*B.1 Solver and weight diagnostics.* Let $T(f)$ denote the right side of @eq-mbar-sc after subtracting its first component. The solver checks $max_k |T_k(hat(f)) - hat(f)_k| < 10^(-11)$. If damped Newton steps stall, it tries a quasi-Newton fit followed by Newton refinement. To measure overlap, define
$
  W_(k m) = (S_k exp(-eta_k L_m + hat(f)_k)) / (sum_j S_j exp(-eta_j L_m + hat(f)_j)), quad
  O_(k l) = (sum_m W_(k m) W_(l m)) / sqrt(S_k S_l).
$
Each column of $W$ assigns a draw fractionally to the anchors. A small second eigenvalue $lambda_2(I-O)$ indicates weak connections between groups of anchors. One can also check connectivity using edges with $O_(k l) > 10^(-8)$ and test whether the reduced Fisher matrix satisfies $lambda_min > max(10^(-10), 10^(-12) lambda_max)$. The experiments record the spectral gap and use the fixed-point residual to decide convergence.

For PSIS we set $r_"eff"$ to the sum of the per-anchor median bulk ESS values divided by the total draw count, with a floor of $0.05$. We fit a generalized Pareto distribution to the upper weight excesses, replace their order statistics by fitted quantiles, cap them at the observed maximum and normalize. Flat weights give the sentinel $hat(k) = 0.0$ and isolated spikes give $+infinity$. The path check requires $hat(k) < 0.7$ at every grid point. A separate check at the selected rate determines whether to resample.

Before inverting a covariance in @eq-ratio we require positive diagonal entries, $lambda_min(R_"corr") > 10^(-12) lambda_max(R_"corr")$ for its correlation matrix and a successful Cholesky factorization. In unconstrained coordinates with transformation Jacobian $J(theta)$, prior curvature includes $-nabla_theta^2 log |det J(theta)|$. If no crossing exists, we choose the lower endpoint when the median finite ratio is at least one or no ratio is finite, and the upper endpoint otherwise. A rate within $10^(-9)$ of either endpoint counts as boundary saturation. The benchmark retains diagnostic draws even when the default resampling criteria fail.

Across Exp. 1–4 (871 anchor sets, 912 calls, 1,022 rows), max MBAR residual is $9.09 times 10^(-13)$; all 875 interior fits satisfy $|R - 1| <= 1.65 times 10^(-5)$ (median $< 2 times 10^(-11)$), with 5 boundary saturations (Exp. 1), 32 PSIS failures (Exp. 2, $M = 3$), 0 divergences, and max split-$hat(R) = 1.0315$ ($1.0255$ Boston, $1.0085$ full Epilepsy, $<= 1.0149$ across 80 refits).

*B.2 Overlap and agreement between estimates.* The Pearson divergence in Theorem 2 is $chi^2(p || q) = EE_q[(p/q - 1)^2]$. It measures the population variance of a normalized importance ratio. A residual $chi^2$ instead measures disagreement between estimates of the same quantity. For adjacent anchors let $delta_k = eta_(k+1) - eta_k$ and let $A_k$ denote the sample average at anchor $k$. Two estimates of $log[Z(eta_(k+1)) / Z(eta_k)]$ are
$
  F_k = log A_k[exp(-delta_k L)], quad B_k = -log A_(k+1)[exp(delta_k L)].
$
With $v_k$ estimating the variance of $F_k - B_k$, the residual statistic is $sum_(k: v_k > 0) (F_k - B_k)^2 / v_k$. Adjacent differences share draws, so a chi-square reference distribution needs additional covariance assumptions. Both directions can agree even if both chains miss the same mode.

*B.3 Several independent runs.* In sequential Monte Carlo, an island is a separate particle system run on a common sequence of temperatures. One can fit MBAR to the first island's draws and separately combine log normalizing constant increments from all islands. Treat each observed increment $a_e$ from temperature $i$ to $j$ as a directed edge $e$ with incidence row $D_e$ equal to $-1$ at $i$, $+1$ at $j$ and zero elsewhere. For a positive definite estimate $V$ of the increment covariance, fit relative log normalizers $z_j = log[Z(eta_j)/Z(eta_1)]$ by minimizing
$
  (a - D z)^top V^(-1) (a - D z) quad "subject to" quad z_1 = 0.
$
A connected graph gives a unique fit. With diagonal $V$, repeated estimates on each adjacent pair receive inverse-variance weights. The minimum measures disagreement across redundant paths. It can be zero on a tree regardless of the accuracy of the increments. Neither this graph fit nor the forward and reverse comparison enters the NUTS calibration procedure. The finite-sample MBAR shift invariance and equivalence between @eq-mbar-sc and minimizing @eq-mbar-obj (`StateGraphMbar.lean`), as well as the GLS normal equations, orthogonality, and Gauss--Markov optimality above (`StateGraphGls.lean`), are mechanized in Lean 4.

*B.4 Marginal stationarity.* For a finite target $p$ and independent proposal $q$, both strictly positive, the Metropolis–Hastings acceptance probability is $min(1, (p(y) q(x)) / (p(x) q(y)))$. The accepted flow $min(p(x) q(y), p(y) q(x))$ is symmetric. Thus a coordinate initially distributed as $p$ retains that law when its proposal is fresh and its acceptance uniform is independent. Proposals can still be dependent across coordinates. For example, take two independent fair bits and propose the same fresh fair bit to both. Every proposal is accepted. Each bit remains fair, but the pair now agrees with probability one instead of one half.

Marginal stationarity alone supplies no law of large numbers or central limit theorem for the pooled scores and moments in Theorem 1. Even exact posterior draws leave open whether the intervals cover the target across repeated datasets. Proposition 1 gives two reasons coverage can fail.

#heading(level: 1, numbering: none)[Appendix C: Secondary Audits and Failure-Mode Sweeps]

*C.1 PSIS-LOO & direct-NUTS refits.* Across 100 Exp. 1 datasets (20/regime), single-pass PSIS-LOO matches analytical LOO on 80/80 misspecified choices ($0.040$ R1/R2/R4; $0.0408$ R3) and 14/20 on R0 ($0.701$ vs. $0.715$), with $0%$ failures ($max_i hat(k)_("LOO", i) < 0.7$, means $0.30$–$0.41$, $534$–$606$ ms); ELPD errors stay small on R0 ($0.15$), R3 ($0.27$), R4 ($2.92$) but spike on R1 ($36.19$; dataset 10: $-307.31$ at $hat(k) = 0.428$) and R2 ($29.60$; dataset 13: $-131.15$ at $0.389$; reliable 10-point grids: 20/20 R0/R3, 5/20 R4, 0/20 R1/R2). Against direct NUTS refits (50 Exp. 1, 30 Exp. 2; 0 divergences), averaged-width errors are $1.11%$–$2.59%$ (max $5.40%$) and $0.54%$–$1.27%$ (max $2.48%$); coordinate-wise means are $3.67%$–$4.52%$ (max $15.87%$) and $3.08%$–$4.92%$ (max $23.0%$ at $d = 50, M = 5$; $19.8%$ at $M = 6$), with max MCSE ratios $3.38$–$4.29$ and $2.38$–$5.66$.

*C.2 Exp. 4a & 4b sweeps (30 datasets/level; 0 divergences, min spectral gap $0.066$, max res. $5.10 times 10^(-7)$).* In Exp. 4a ($d = 6, n = 150$, $z_i = rho_"conf" x_(i,1) + sqrt(1 - rho_"conf"^2) u_i$), $theta^*_"KL"$ stays $90.0%$–$100.0%$ ($hat(k) in [-1.63, -1.51]$) while $theta_"true"$ drops $96.7% -> 16.7% -> 0.0%$ ($rho_"conf" >= 0.50$), $|hat(theta)_1 - theta_("true", 1)| / "SD"_1$ climbs $0.75 -> 15.04$, and $hat(eta)$ rises $0.246 -> 0.626$. In Exp. 4b ($d = 8$, noise SD $r in {1, 2, 4, 8}$ on $x_(i,1)$), joint coverage stays $83.3%$–$96.7%$, noisy coverage falls $96.7% -> 80.0% -> 83.3% -> 46.7%$, and clean coordinates over-cover ($98.9%$–$100.0%$).

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
