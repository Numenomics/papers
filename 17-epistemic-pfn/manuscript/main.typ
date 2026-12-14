#import "../../shared/typst/paper.typ": *

#let data = json("tables.json")
#let c = data.claims

#show: paper.with(
  title: "Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks",
  subtitle: "Continuous elliptical mixtures, dyadic De Finetti tables and paired predictive benchmarks",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  bib-path: none,
  abstract: [
    Tabular prior-fitted networks predict each test row marginally. Marginal predictions suffice for single-row loss, yet misstate uncertainty whenever a decision depends on several future responses at once, such as cumulative post-intervention lift over twelve periods or incremental return on ad spend across a media schedule. We present `DeFinettiEpistemicPFN`, a dual-head analytical-plus-residual prior-fitted network that conditions on context observations through exact linear-Gaussian algebra, Gaussian-process Schur complements and damped Laplace or importance quadrature, and emits two projective joint predictive laws: a continuous elliptical-mixture process protected by an 80/20 baseline floor, and an anchored $2^24$-ticket dyadic De Finetti table with Lomax power-law wings. On declared structural tasks (`NumenomicsPFN`), per-query analytical predictive standardization and noiseless contrast conditioning keep Grade A joint negative log-likelihood within $#c.max_grade_a_excess_nll$ nats per response of the exact Bayesian posterior predictive oracle while running in $#c.pfn_ms_min$--$#c.pfn_ms_max$ ms per dataset ($#c.hmc_speedup_min$ to $#c.hmc_speedup_max$ faster than standalone Hamiltonian Monte Carlo). In paired $K = #c.k_paired$ evaluations against native `TabPFN v2` and `EpICL`, `NumenomicsPFN` achieves lower per-response joint negative log-likelihood on #c.jnll_wins_vs_tabpfn of 10 declared families against `TabPFN v2` and #c.jnll_wins_vs_epicl of 9 continuous families against `EpICL`, alongside lower joint energy on #c.energy_wins_vs_epicl of 9 continuous families. On four raw-tabular blind discovery tasks where timestamps, groups and structural tags are withheld (`NumenomicsPFNAuto`), context-only Bayesian model averaging over ridge, stationary and polynomial Gaussian processes, lattice-clock AR(1) kernels and heteroscedastic Student-$t$ scale banks remains competitive with pretrained tabular foundation models while preserving closed-form joint densities where ambient densities exist. Twenty-six Lean 4 theorems and eight captured-MIR `cargo-anneal` proofs verify the scoring, cubature, Schur, AR(1) spectral-floor, rank-coupling and discrete $2^24$-ticket invariants.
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

#show table: set text(size: 7.7pt)
#show table: set par(justify: false)

= Joint decisions require joint predictive laws

Suppose an analyst observes pre-intervention weekly sales and needs the posterior predictive distribution of cumulative lift over $m = 12$ post-intervention weeks @brodersen2015inferring. Even when an unknown baseline level carries posterior variance $tau^2$ and each future week adds independent observation noise of variance $sigma^2$, the future counterfactual vector $Y^*_(1:m)$ has equicorrelated entries:
$ op("Var")(Y^*_j) = tau^2 + sigma^2, quad op("Cov")(Y^*_j, Y^*_l) = tau^2 quad (j != l). $
Summing across the twelve-week horizon gives
$ op("Var")(sum_(j=1)^m Y^*_j) = m (tau^2 + sigma^2) + m (m - 1) tau^2 = m sigma^2 + m^2 tau^2. $
A predictor that matches every one-dimensional marginal $cal(N)(0, tau^2 + sigma^2)$ while treating the twelve queries as conditionally independent given the training context assigns variance $m (tau^2 + sigma^2)$ to the sum. At $tau = sigma$ and $m = 12$, the independent product understates cumulative-lift variance by $24 / 156$, shrinking nominal $90%$ intervals to roughly $50%$ coverage.

Applied Bayesian workflows in Stan and PyMC run Markov chain Monte Carlo specifically to retain this joint parameter coupling across multi-horizon forecasts, grouped partial-pooling regressions and counterfactual media budgets @hoffman2014nuts @jin2017bayesian. Running Hamiltonian Monte Carlo from scratch costs tens of milliseconds on small linear regressions and several seconds once nonlinear adstock and Hill saturation enter the likelihood. Prior-Fitted Networks (PFNs) @muller2022transformers @hollmann2025tabpfn amortize predictive inference into one forward pass trained on synthetic draws from a prior, yet standard tabular PFNs emit factorized marginal bar laws $product_(j=1)^m q_phi (y^*_j | x^*_j, D)$ without cross-query covariance. Epistemic ICL (`EpICL`) @braun2026epicl extracts joint predictive draws from frozen `TabPFN v2` marginals through multi-step in-context rollouts or Gaussian copulas (`EpiCopula`), trading closed-form joint densities and sub-millisecond latency for black-box tabular generality.

Neural-process and amortized-conditioning architectures model joint predictives through query cross-attention in Transformer Neural Processes @nguyen2022tnp, latent conditioning tokens in ACE @chang2025ace or score-based diffusion in Simformer @gloeckler2024simformer. Handing all of Bayesian conditioning to attention layers forces learned weights to approximate precision solves, Schur complements and log-determinant evidence ratios that linear algebra computes to machine precision.

`DeFinettiEpistemicPFN` separates analytical conditioning from learned residual adjustment and exposes two projective output representations from a single conditioned state:
+ *Continuous elliptical-mixture process* (`NumenomicsPFN` and `NumenomicsPFNAuto`): a finite mixture of multivariate Gaussian and shared-scale Student-$t$ components with low-rank-plus-diagonal scatter, exact singular support on noiseless duplicate query sites, and an 80/20 baseline-protected learned residual.
+ *Anchored $2^24$-ticket dyadic De Finetti table* (`NumenomicsPFNDyadic`): a conditionally factorized latent-state mixture over piecewise-uniform interior bars and Lomax power-law wings, quantized onto $M = 2^24$ integer tickets for exact $2^48$-denominator marginals and integer total-variation witnesses.

= Dual projective representations and analytical conditioning

== Block log-score objective and continuous elliptical-mixture process

Let $D = {(x_i, y_i, w_i)}_(i=1)^n$ denote the observed context with relative precisions $w_i > 0$, let $s$ denote visible structural metadata (or an empty raw-table header under blind discovery), and let $x^*_(1:m) = (x^*_1, dots, x^*_m)$ denote $m >= 1$ query rows.

#proposition(title: "Conditional block log-score decomposition")[
  Let $C = (D, x^*_(1:m), s)$ and let $p_* (dot | C)$ denote the true joint posterior predictive density or mass function of $Y^*_(1:m)$ given $C$. On any probability space where both laws admit strictly positive densities or masses with finite cross-entropy,
  $ bb(E)_(C, Y^*_(1:m)) [-ln q(Y^*_(1:m) | C)] = H(Y^*_(1:m) | C) + bb(E)_C [D_"KL" (p_* (dot | C) || q(dot | C))], $
  attaining its minimum when $q(dot | C) = p_* (dot | C)$ almost everywhere in $C$.
]

Autoregressive chain factorizations $product_(j=1)^m q_phi (y^*_j | x^*_j, y^*_(<j), x^*_(<j), D)$ depend on query ordering unless constrained by exchangeability. Our primary continuous predictor (`EllipticalMixture` in Rust, decoded by the referee into `AnalyticLaw`) represents the restriction of a stochastic process to $x^*_(1:m)$ as a $C$-component mixture
$ H tilde.op op("Categorical")(alpha(D, s)), quad Y^* = mu_H + sqrt(T_H) (F_H Z + D_H^(1/2) epsilon), $ <eq:continuous-process>
where $Z tilde.op cal(N)(0, I_(k_H))$ and $epsilon tilde.op cal(N)(0, I_m)$ are independent standard normal vectors, $mu_(h,j) = mu_h (x^*_j)$, $F_h in RR^(m times k_h)$, $D_h = op("diag")(d_(h,1), dots, d_(h,m))$ with $d_(h,j) >= 0$, and the scalar variance mixer is
$ T_h = cases(
  1 & "for Gaussian components,",
  nu_h / chi^2_(nu_h) & "for Student-" t " components with " nu_h > 0 "."
) $
For parametric components, row $j$ of $(mu_h, F_h, D_h)$ depends only on $(x^*_j, D, s)$ with fixed rank $k_h$; for Gaussian-process components, $(F_h, D_h)$ is a batch square root $F_h F_h^top + D_h = Sigma_h (x^*_(1:m), x^*_(1:m))$ of the context-conditioned Schur-complement covariance kernel (`gaussian_schur_projectivity`). Because $alpha_h (D, s)$ depends only on the context and an elliptical scale mixture depends on $(F_h, D_h)$ solely through its scatter matrix $Sigma_h = F_h F_h^top + D_h$, restricting @eq:continuous-process to any subset or permutation of queries yields the exact marginal process law. Whenever every positive-weight component has finite second moment ($nu_h > 2$ or Gaussian, setting $kappa_h = 1$ for Gaussian and $kappa_h = nu_h / (nu_h - 2)$ for Student-$t$), any linear contrast $L = a_0 + a^top Y^*$ has closed-form mean and variance
$ bb(E)[L] = a_0 + sum_(h=1)^C alpha_h (a^top mu_h), quad op("Var")(L) = sum_(h=1)^C alpha_h kappa_h (norm(F_h^top a)_2^2 + sum_(j=1)^m d_(h,j) a_j^2) + op("Var")_H (a^top mu_H). $ <eq:continuous-linear-var>
When `latent = true`, observation noise is omitted ($d_(h,j) = 0$ and future Student noise expansion is suppressed), so two queries at identical covariates share identical rows of $(mu_h, F_h)$ (and zero GP cross-variance gap) and produce a zero-variance duplicate difference $Y^*_1 - Y^*_2 = 0$ almost surely. To allow residual learning without risking catastrophic density collapse, the continuous head mixes the analytical process $P_"base"$ with a mean-shifted, gate-tilted residual copy $P_"res"$ at fixed weight $eta = 0.20$:
$ P_"rel" = (1 - eta) P_"base" + eta P_"res". $
On any measurable event where $P_"base"$ assigns strictly positive density or probability, $P_"rel" >= 0.80 P_"base"$, bounding pointwise block log-regret above by $-ln 0.80 approx 0.2231$ nats (`protected_mixture_log_regret_bound`; on `latent = true` requests, mean shifts are disabled and only component weights tilt so noiseless linear constraints remain exact).

== Dyadic De Finetti cubature and per-query predictive standardization

For applications requiring discrete integer mass accounting or Bernoulli joint tables, `DeFinettiEpistemicPFN` simultaneously constructs an $R$-state conditionally independent De Finetti mixture @definetti1937prevision:
$ q_"dyad" (y^*_(1:m) | x^*_(1:m), D, s) = sum_(r=1)^R frac(g_r (D, s), M) product_(j=1)^m q_(r,j) (y^*_j | x^*_j, D, s), $ <eq:definetti>
where $g_r in bb(Z)_(>= 1)$, $sum_(r=1)^R g_r = M = 2^24$, and each conditional law $q_(r,j)$ is a $K$-cell bar distribution ($K = 2$ for Bernoulli, $K = 34$ for 32 interior bars on $[-4, 4]$ plus two Lomax wings). Every marginal $q_j = sum_r (g_r / M) q_(r,j)$ is bitwise invariant to permuting or deleting other queries whenever the row projection for query $j$ depends only on $(x^*_j, D, s)$. Note that because @eq:definetti uses conditionally independent emissions given the finite state index $r$, noiseless duplicate latent sites with positive within-state dispersion necessarily retain positive difference variance (`duplicate_latent_independent_emission_gap`), whereas @eq:continuous-process represents singular duplicate atoms directly.

To project a linear or Laplace posterior component of latent dimension $d_h$ (with precision factor $L_h L_h^top$, precision-whitened query row $u_(h,j) = L_h^(-1) x^*_(h,j)$, and predictive variance scale $tilde(kappa)_h$ equal to $sigma_h^2$ under known noise, $b_h / (a_h - 1)$ for posterior Inverse-Gamma parameters $a_h > 1$, or the infinite-variance fallback $b_h / a_h$ when $a_h <= 1$) onto $2 K_h$ signed cubature states ($K_h >= 1$; the $K_h = 0$ single-state case uses zero shift), let $r_h = min(K_h, d_h)$ denote the retained rank, let $P_h in RR^(d_h times r_h)$ ($P_h^top P_h = I_(r_h)$, with $P_h = I_(d_h)$ when $K_h >= d_h$) collect the $r_h$ principal posterior axes (excluding any unseen raw-group coordinate), and draw a deterministic Philox-seeded frame $Q_h in RR^(K_h times r_h)$ with orthonormal columns ($Q_h^top Q_h = I_(r_h)$, `numerics::frame`). With equal antipodal weights $1 / (2 K_h)$, the signed unstandardized state shifts $plus.minus sqrt(K_h tilde(kappa)_h) Q_h P_h^top u_(h,j)$ conserve first and second moments in the retained $r_h$-dimensional subspace before per-query standardization, bar discretization and learned gate tilting (`antithetic_orthonormal_cubature_moments`), while returning the uncaptured coordinate energy $o_(h,j) = max(0, norm(u_(h,j))_2^2 - norm(P_h^top u_(h,j))_2^2)$ to the within-state conditional emission variance $v_(h,"cond",j) = tilde(kappa)_h (w_(q,j)^(-1) bb(1)_("not latent") + o_(h,j))$ (`variance_split_discarded_covariance_bound`).

Early prototypes standardized observable continuous queries using the context outcome spread $(mu_D, sigma_D)$ alone, mapping high-leverage extrapolated queries outside $[-4, 4]$ into a single tail cell. Both observable and latent continuous queries now standardize each query $j$ independently by its analytical predictive mixture mean and standard deviation $(mu_("pred",j), sigma_("pred",j))$ computed from @eq:continuous-process (`predictive_mixture_moments_and_affine`), falling back to $10^(-6) sigma_D$ only when total predictive variance vanishes. On the standardized grid, baseline cell probabilities are exact Gaussian or Student-$t$ cumulative distribution differences across the interior knots (producing a one-hot cell before dyadic anchoring when conditional emission scale is zero). Two 16-unit residual multilayer perceptrons (separate parameter sets for continuous and Bernoulli heads) adjust state log-weights and cell logits under clipped `AdamW` training on the smooth block bar log-likelihood.

== Analytical, Laplace-quadrature and GP conditioning families

Depending on the visible specification $s$, `Process::fit` conditions on $D$ using four mechanisms:
+ *Conjugate Normal-Inverse-Gamma and damped Laplace banks.* For linear candidates $(X_h, Q_h, mu_(0,h), P_(0,h), a_(0,h), b_(0,h), pi_h)$, posterior precision $P_h = P_(0,h) + X_h^top W X_h$ factors via Cholesky with a Householder-QR fallback on $mat(delim: "[", L_(0,h)^top; W^(1/2) X_h)$ whenever a pivot drops below $10^(-5)$ of the diagonal scale. A two-step Student-$t_4$ working-precision fit provides an outlier-pull diagnostic feature for the residual network. Bernoulli candidates run up to 15 damped Newton/Laplace steps (integrating grouped random-effect scales over a discrete Laplace grid when `group_ids` are present) and apply a probit-matched Newton intercept correction across signed logit states. Heavy-tailed Student-$t_nu$ candidates run up to 50 damped Newton steps with exact precision normalization $+frac(1, 2) sum_i ln w_(h,i)$ in the Laplace log-evidence; for observable predictions (`latent = false`), each Laplace component convolves with a 17-node observation scale-mixture quadrature (16 log-normal interior nodes plus one power-law Student-$t_nu$ tail component). In `EllipticalMixture`, each component draws a single shared Student multiplier for the query block; independent per-observation Student shocks remain approximated by this 17-component mixture.
+ *Exact Gaussian-process Schur conditioning.* When `gp_kernel` is declared (RBF or Matérn-$3 slash 2$), `Gp::fit` sorts context coordinates canonically so floating-point Cholesky factorization is invariant to context storage order, integrates out the inverse-gamma signal variance in closed form, and restricts the exact Schur-complement mean and covariance to arbitrary query sets (`gaussian_schur_projectivity`), selecting deterministic context-only farthest-point anchors for the dyadic projection.
+ *Simplex-donor AR(1) and positive 2-channel MMM quadrature.* For synthetic control (`simplex_donors` with `residual_ar1`), `nonlinear::ar` evaluates posterior log-density across a deterministic grid of persistence values $rho in (0.2, 0.85)$ and Laplace-approximated simplex donor weights (scaling declared relative prior precisions by $1 / sigma^2$ under known observation noise). At each quadrature node, whitened context residuals yield exact conditional forecast mean $x_h^top hat(beta) + rho^h e_n$ and innovation covariance $C_(h k) = sigma^2 rho^(|h - k|) (1 - rho^(2 min(h, k))) / (1 - rho^2)$ (`ar1_whitening_and_conditional_covariance`). Extracting the first $K = 4$ AR(1) innovations directly into the dyadic links would leave zero conditional emission variance on forecast leads $h <= 4$, collapsing early dyadic state rows into $(1, dots, M - 33, dots, 1)$ spikes with $approx ln M = 16.64$ nats of mismatch penalty. Because the lower-bidiagonal difference matrix $B = I - rho S$ satisfies $norm(B)_2 <= 1 + |rho|$, reserving
  $ delta = frac(sigma^2, (1 + |rho|)^2) $ <eq:ar-floor>
  satisfies $C - delta I succ.eq 0$ (`ar1_covariance_spectral_floor`). Factoring $C - delta I$ on fixed chronological anchors $1, dots, K$ independently of the query batch preserves cross-query projectivity while guaranteeing conditional emission variance at least $delta > 0$ at every noisy forecast lead. For two-channel adstock-Hill media-mix tasks (`positive_media`), `nonlinear::media` evaluates deterministic adstock-decay and Hill-saturation nodes under log-normal media priors (expanding a 16-warp bank to $192$ dyadic states on `pfn_mmm_grid_v1`) and computes noiseless counterfactual spend contrasts directly on the shared structural coefficients.
+ *Context-only raw-tabular discovery (`auto_discover`).* When `NumenomicsPFNAuto` receives an unlabeled raw table (`timestamps = 0`, `group_ids = 0`, no declared kernel or Student $nu$), `Candidates::discover` allocates normalized hierarchical family priors across four model classes fitted solely from context covariates and outcomes:
  - *Conjugate ridge* (prior mass $0.35$, split equally across $lambda in {0.1, 1, 10}$);
  - *Stationary and polynomial-interaction GPs* (prior mass $0.40$, split across RBF and Matérn-$3 slash 2$ length-scales, noise ratios and $K(x, x') = K_"stat" (z, z') + 0.5 (1 + z^top z' / d)^2$, whose positive semidefiniteness is certified by `polynomial_kernel_psd`);
  - *Input-dependent heteroscedastic Student-$t_3$ scale bank* (prior mass $0.15$, split equally across constant scales $c_h in {0.35, 1.0, 2.5}$ and bounded log-linear or positive-bowl shapes $ln s_h (x) = ln c_h + b_h tilde(z)_j (x) + d_h (tilde(z)_j (x)^2 - 1)$ with $tilde(z)_j = 3 tanh(z_j / 3)$ over up to eight context-standardized columns, fitted identically for `latent = false` and `latent = true` so query estimand flags never alter context posterior weights);
  - *Context-derived lattice clock with linear-plus-AR(1) GP kernel* (prior mass $0.10$ when at least one nonconstant context column forms a tie-free regular lattice $t_(i j) = (x_(i j) - x_("min", j)) / Delta_j$, renormalizing the remaining three families by $0.90$ otherwise), evaluating $K_rho (x, x') = x^top P_0^(-1) x' + rho^(|t(x) - t(x')|) / (1 - rho^2)$ across $rho in {0.35, 0.70, 0.90}$ so scrambled row order and shifted linear covariates are handled jointly.
  When raw integer `group_ids` are supplied, distinct unseen query group IDs receive independent random-effect factors rather than sharing a single unseen column.

= Dyadic tickets, TV witnesses and rank transport

== Lomax-winged bars and integer total-variation certificates

On the standardized grid $b_0 < b_1 < dots < b_K$ ($K = 32$ interior bars on $[-4, 4]$), `JointPredictiveLaw` assigns piecewise-uniform density on $[b_(i-1), b_i)$ and Lomax tail densities with scales $lambda_L, lambda_R > 0$ and integer exponents $nu_L, nu_R >= 2$ on the wings:
$ f(u) = cases(
  m_0 frac(nu_L, lambda_L) (1 + frac(b_0 - u, lambda_L))^(-nu_L - 1) & "if" u < b_0 ",",
  frac(m_i, b_i - b_(i-1)) & "if" b_(i-1) <= u < b_i ",",
  m_(K+1) frac(nu_R, lambda_R) (1 + frac(u - b_K, lambda_R))^(-nu_R - 1) & "if" u >= b_K "."
) $
Quantiles invert in closed form via `expm1`, and integrating the squared CDF error yields an exact $O(K)$ closed-form CRPS (`crps_linear_piece`, `crps_lomax_wing`). Pushing a fixed predictive law forward through a positive affine map $y mapsto c + s y$ ($s > 0$) shifts quantiles to $c + s Q(p)$, scales CRPS by $s$, and shifts log-densities by $-ln s$ (`positive_affine_predictive`; this pushforward identity applies to a fixed standardized law and does not by itself imply end-to-end invariance of learned residual tokens under arbitrary feature rescalings).

Floored cumulative softmax prefixes $0 = C_0 <= C_1 <= dots <= C_(K+2) = M$ map onto strictly positive integer counts summing to $M = 2^24$ via
$ A_i = i + floor(frac((M - K_"cells") C_i, M)), quad d_i = A_(i+1) - A_i >= 1, $
evaluated without 64-bit overflow as `i + (((M - k) * c_i) >> 24)` (`dyadic_anchor_simplex`, `unique_ticket`). Given target bin masses $N_i$ (sum $Z > 0$) and released counts $Q_i$ (sum $S > 0$) recomputed directly from the decoded dyadic table and bound to the canonical request, query index, grid partition and frozen model digest, `verify_finite_events` divides $(N, Z)$ and $(Q, S)$ by their greatest common divisors. Whenever reduced $Z, S <= M$ and $0 <= A <= B <= 32767$ ($B > 0$), finite-partition total variation $D / (2 S Z) <= A / B$ ($D = sum_i |S N_i - Q_i Z|$) is decided in 64-bit arithmetic by $B D <= 2 A S Z$ (`integer_tv_iff`). Given independent positive retained-evidence lower bound $L > 0$ and omitted-evidence upper bound $U >= 0$, full-law finite-event variation is certified in 128-bit integer arithmetic via $(2 A S Z - B D) L >= 2 S Z (B - A) U$ (`omitted_family_tv`). These certificates bound discrete cell masses on the declared partition, never continuous Lebesgue densities within cells.

== Discrete versus continuous marginal-preserving rank transport

Training-free rank coupling comes in two distinct forms in our suite:
+ *Discrete positive-ticket transport (`BalancedCoupling`).* Given dyadic cell counts $d_i >= 1$ summing to $M$, $R | M$ uniform gates, sorted state permutations $pi_j$ and $rho in [0, 1]$, reserving $w_i = floor(rho (d_i - 1))$ keeps at least one ticket per cell (`balanced_coupling_preserves_marginals`), guaranteeing finite joint log-density everywhere while preserving every 1D marginal ticket for ticket.
+ *Continuous rank transport (`PriorLabsTabPFNBalanced`).* Wrapping native `TabPFN v2`'s 5,000 half-normal-edged bars @hollmann2025tabpfn with $R = 8$ shared quantile strata and per-query coupling strength $lambda_j in {0, 1/8, dots, 1}$ multiplies marginal density at uniform rank $u in [0, 1)$ by
  $ g_(r j) (u) = 1 - lambda_j + lambda_j R bb(1){u in I_(pi_j (r))}. $
  Every marginal is preserved (`continuous_rank_coupling_preserves_marginals`), yet when variance matching selects $lambda_j = 1$ on two queries whose realized ranks fall into incompatible strata across all $R = 8$ states, every state product vanishes and joint negative log-likelihood is $+infinity$ (reported explicitly as `∞` across $#c.tabpfn_bal_inf_families$ declared families in @tab:sota-track1).

On `NIG linear` (`pfn_nig_v1`), where queries include sign-reversed, duplicated and extrapolated covariates spanning non-collinear posterior directions, 1D rank sorting concentrates mass onto $R$ quantile squares and degrades joint log-likelihood relative to smooth conditional dispersion (@tab:coupling).

= Evaluation protocol and bias corrections

We evaluate over `numenomics.pfn_worker.v2` (eliminating legacy `v1` schema retries while retaining explicit `v1` artifact deserialization) in `apin` (`apin.pfn_ppd.v1`), applying three scoring safeguards:
+ *Off-diagonal U-statistic energy on decoded laws.* Referee-drawn IID samples $X_(1:S) tilde.op P$ ($S = #data.draws$) use the unbiased $S(S - 1)$ off-diagonal pair average in the energy score @gneiting2007strictly @ferro2014fair (`AnalyticLaw`, `JointPredictiveLaw`, `NativeHalfNormalBarLaw` and observable `EpICLLaw`), while submitted `ParticleLaw` tables (`NumPyHMC`, `EpICL` `noise = False` latent function draws and comonotonic paired policy differences for `TabPFN` and `NGBoost`) are scored by their exact empirical V-statistic.
+ *Independent product-marginal sampling.* For decoded laws (`AnalyticLaw`, `JointPredictiveLaw`, `NativeHalfNormalBarLaw`), the marginal-product control draws $S$ independent rows directly from $product_(j=1)^m P_j$ (independently sampling mixture components and Student-$t$ scales per coordinate) before applying the U-statistic, avoiding column-permutation row-sharing bias. Submitted particle arrays still permute empirical columns as a descriptive diagnostic.
+ *Split-conformal versus transfer trajectory regimes.* Dyadic order-statistic thresholds (`dyadic_order_rank`) carry finite-sample coverage guarantees @lei2018distribution only when calibration and test tasks are exchangeable (`dev` single-family runs). Held-out `val`, `holdout` and `blind` evaluations calibrate exclusively on `dev` families and report `transfer` coverage without a conformal claim.

All benchmark archives serialize with `allow_nan = False`, encoding divergent $+infinity$ log losses as `null` with explicit infinity flags and recording per-task request digests (`task_digests`), worker binary SHA-256, package versions and checkpoint hashes.

== Track 1 (10 declared structural families) and Track 2 (4 blind raw tables)

Track 1 spans seven registered `dev` families (`pfn_nig_v1`, `pfn_bma_v1`, `pfn_pool_v1`, `pfn_glmm_v1`, `pfn_mmm_grid_v1`, `pfn_mmm_v1`, `pfn_robust_v1`), one `val` family (`pfn_gp_v1`) and two `holdout` families (`pfn_its_v1`, `pfn_synth_v1`), partitioned into six Grade A exact-oracle families and four quarantined Grade C non-conjugate families (`pfn_glmm_v1`, `pfn_mmm_v1`, `pfn_robust_v1`, `pfn_synth_v1`). Metered PFN contenders train on $#data.train_tasks$ tasks drawn round-robin from the seven `dev` families (`batch_size = 16`). Note that declared structural priors, kernels and lag windows are visible to Bayesian and HMC solvers by design, whereas pretrained external baselines (`TabPFN v2` @hollmann2025tabpfn, `EpICL` @braun2026epicl, `NGBoost` @duan2020ngboost) condition on the visible feature matrix or media lag histories under `inference_with_supplied_artifact` provenance. `NumPyHMC` uses BFGS mode preconditioning, 40 warmup steps and 6 leapfrog steps (whitening `pfn_gp_v1` through the exact GP covariance). Warm timing measures full conditioning, worker transport, decoding and predictive sampling (including the second contrast pass on media tasks) after dropping the cold first task.

Track 2 strips all structural declarations, group IDs and timestamps across four raw-tabular blind discovery families (`blind_gp_matern`, `blind_duplicate_latent`, `blind_hetero_heavy`, `blind_ar_shift`), evaluated on $K = #c.k_blind$ paired tasks at an independent seed (`blind_seed = ` #data.blind_seed). Because `pfn_gp_v1` is reserved for validation, `NumenomicsPFNAuto` meta-trains its residual networks on $#data.blind_train_tasks$ blinded tasks from the two unstructured continuous `dev` families (`pfn_nig_v1` and `pfn_robust_v1`).

= Empirical results

#figure(
  text(size: 7.3pt)[
    #{
      let rows = ()
      for r in data.energy_table {
        rows.push([#r.label])
        rows.push([#r.split / #r.grade])
        rows.push([#r.energy.ExactBayesOracle])
        rows.push([#r.energy.ConjugateRidge])
        rows.push([#r.energy.DiagonalPFN])
        rows.push([#r.energy.BalancedCoupling])
        rows.push([#r.energy.NumenomicsPFNDyadic])
        rows.push([#r.energy.NumenomicsPFN])
        rows.push([#r.energy.NumPyHMC])
        rows.push([#r.pfn_ms])
        rows.push([#r.hmc_ms (#r.speedup)])
      }
      table(
        columns: (1.55fr, 0.85fr, 0.62fr, 0.62fr, 0.66fr, 0.68fr, 0.70fr, 0.68fr, 0.66fr, 0.68fr, 1.25fr),
        align: (left, center, right, right, right, right, right, right, right, right, right),
        table.header(
          [Family], [Split], [Oracle], [Ridge], [Diag], [Bal.], [Dyadic], [PFN v2], [HMC], [PFN ms], [HMC ms],
        ),
        ..rows,
      )
    }
  ],
  caption: [Track 1 internal and MCMC comparison across all ten declared families ($K = #c.k_full$ tasks; `*` denotes $K = #c.k_paired$ on the two 104-week MMM families for `NumPyHMC`, `seed = ` #data.seed, $S = #data.draws$ draws). Lower joint energy is better. `--` marks non-Grade-A families without an analytical oracle.],
) <tab:energy>

@tab:energy compares our analytical, dyadic, continuous and HMC solvers on Track 1. Across all six Grade A families, `NumenomicsPFN` stays within $#c.max_grade_a_excess_nll$ nats per response of `ExactBayesOracle`: per-query predictive standardization and exact GP Schur conditioning reach $#c.bma_pfn_jnll$ joint NLL on tenfold-extrapolated `BMA quadratic` (oracle $#c.bma_oracle_jnll$) and $#c.gp_pfn_jnll$ on held-out `Gaussian process` (oracle $#c.gp_oracle_jnll$). On held-out `Synthetic control` (`pfn_synth_v1`), reserving the chronological AR(1) spectral floor @eq:ar-floor eliminates early-lead dyadic cell collapse, bringing `NumenomicsPFNDyadic` joint NLL to $#c.synth_dyadic_jnll$ alongside $#c.synth_cont_jnll$ for the continuous process while keeping 192-state media-bank warm inference at $#c.pfn_ms_max$ ms ($#c.hmc_speedup_min$ to $#c.hmc_speedup_max$ faster than `NumPyHMC`).

#figure(
  text(size: 7.2pt)[
    #{
      let rows = ()
      for r in data.sota_track1 {
        rows.push([#r.label])
        rows.push([#r.energy.ExactBayesOracle / #r.jnll.ExactBayesOracle])
        rows.push([*#r.energy.NumenomicsPFN* / *#r.jnll.NumenomicsPFN*])
        rows.push([#r.energy.NumenomicsPFNDyadic / #r.jnll.NumenomicsPFNDyadic])
        rows.push([#r.energy.EpICL / #r.jnll.EpICL])
        rows.push([#r.energy.PriorLabsTabPFNV2 / #r.jnll.PriorLabsTabPFNV2])
        rows.push([#r.energy.PriorLabsTabPFNBalanced / #r.jnll.PriorLabsTabPFNBalanced])
        rows.push([#r.energy.NGBoost / #r.jnll.NGBoost])
        rows.push([#r.pfn_ms / #r.tabpfn_ms / #r.epicl_ms])
      }
      table(
        columns: (1.32fr, 1.04fr, 1.06fr, 1.04fr, 1.04fr, 1.04fr, 1.04fr, 1.02fr, 1.32fr),
        align: (left, right, right, right, right, right, right, right, right),
        table.header(
          [Family], [Oracle (E / jNLL)], [PFN v2 (E / jNLL)], [Dyadic (E / jNLL)], [EpICL (E / jNLL)], [TabPFN v2], [TabPFN Bal.], [NGBoost], [ms (PFN / Tab / Epi)],
        ),
        ..rows,
      )
    }
  ],
  caption: [Strictly paired $K = #c.k_paired$ Track 1 comparison (`task_digests` matched task-for-task across every contender). Cells show joint Energy Score / per-response Joint NLL (`∞` denotes zero-density rank-transport support mismatch; `EpICL` evaluates native `joint_logpdf` on continuous targets and abstains on binary `Logistic GLMM`).],
) <tab:sota-track1>

In the strictly paired $K = #c.k_paired$ external benchmark (@tab:sota-track1), leveraging declared structural priors and likelihoods gives `NumenomicsPFN` lower per-response joint NLL than native `TabPFN v2` on #c.jnll_wins_vs_tabpfn of 10 families and lower than `EpICL` on #c.jnll_wins_vs_epicl of 9 continuous families, alongside lower joint energy than `TabPFN v2` on #c.energy_wins_vs_tabpfn of 10 families and `EpICL` on #c.energy_wins_vs_epicl of 9 continuous families, while running $16 times$ to $349 times$ faster than `TabPFN v2` and $281 times$ to $5,611 times$ faster than `EpICL`. That advantage reflects structural conditioning rather than universal dominance on every metric: on paired `Grouped pooling`, `TabPFN v2` edges out both `NumenomicsPFN` and `ExactBayesOracle` slightly in finite-sample point-cloud energy ($1.699$ versus $1.733$ and $1.736$) while trailing by $0.023$ nats per response ($0.28$ nats per 12-query block) in joint NLL because its factorized product law drops within-group correlation.

#figure(
  text(size: 7.7pt)[
    #{
      let rows = ()
      for r in data.decisions {
        rows.push([#r.family])
        rows.push([#r.method])
        rows.push([#r.decision_crps])
        rows.push([#r.energy])
        rows.push([#r.joint_nll])
        rows.push([#r.cov90])
        rows.push([#r.warm_ms])
      }
      table(
        columns: (1.45fr, 1.35fr, 0.9fr, 0.85fr, 0.85fr, 0.75fr, 0.85fr),
        align: (left, left, right, right, right, right, right),
        table.header(
          [Family], [Method], [Decision CRPS], [Joint energy], [Joint NLL], [Cov90], [Warm ms],
        ),
        ..rows,
      )
    }
  ],
  caption: [Paired $K = #c.k_paired$ counterfactual decision evaluation across the four media-mix and quasi-experimental causal families (`EpICL` uses `noise = False` function rollouts on media contrasts; `TabPFN v2` uses comonotonic paired policy differences on media tasks).],
) <tab:decisions>

@tab:decisions reports counterfactual linear-contrast accuracy across the four decision families. Conditioning on shared structural parameters lets `NumenomicsPFN` and `NumenomicsPFNDyadic` outperform both `EpICL` and `TabPFN v2` on every decision functional (cutting ROAS and cumulative-lift CRPS by $1.3 times$ to $5.8 times$ relative to `EpICL` and $1.4 times$ to $6.9 times$ relative to `TabPFN v2`), while `NumPyHMC` achieves slightly lower ROAS CRPS on continuous-prior `MMM nonlinear` ($0.051$ versus $0.059$) at $362 times$ higher wall time.

#figure(
  text(size: 7.4pt)[
    #{
      let rows = ()
      for r in data.blind_table {
        rows.push([#r.label])
        rows.push([*#r.energy.NumenomicsPFNAuto* / *#r.jnll.NumenomicsPFNAuto*])
        rows.push([#r.energy.PriorLabsTabPFNV2 / #r.jnll.PriorLabsTabPFNV2])
        rows.push([#r.energy.PriorLabsTabPFNBalanced / #r.jnll.PriorLabsTabPFNBalanced])
        rows.push([#r.energy.EpICL / #r.jnll.EpICL])
        rows.push([#r.energy.EpiCopula / #r.jnll.EpiCopula])
        rows.push([#r.energy.NGBoost / #r.jnll.NGBoost])
        rows.push([#r.auto_ms / #r.tabpfn_ms / #r.epicl_ms])
      }
      table(
        columns: (1.30fr, 1.10fr, 1.08fr, 1.08fr, 1.06fr, 1.06fr, 1.05fr, 1.28fr),
        align: (left, right, right, right, right, right, right, right),
        table.header(
          [Blind family], [PFN Auto (E / jNLL)], [TabPFN v2 (E / jNLL)], [TabPFN Bal. (E / jNLL)], [EpICL (E / jNLL)], [EpiCop. (E / jNLL)], [NGBoost (E / jNLL)], [ms (Auto / Tab / Epi)],
        ),
        ..rows,
      )
    }
  ],
  caption: [Track 2 prospective blind raw-tabular discovery ($K = #c.k_blind$ paired tasks, `blind_seed = ` #data.blind_seed). No structural flags, timestamps or group IDs are exposed. `Duplicate latent` has repeated noiseless query covariates, so ambient continuous joint NLL is omitted (`--`).],
) <tab:blind>

@tab:blind tests raw-table transfer when structural declarations are withheld. Discovering regular lattice clocks with linear-plus-AR(1) GP covariance, context-standardized heteroscedastic Student-$t_3$ scales, and polynomial-plus-stationary GP kernels makes `NumenomicsPFNAuto` competitive with large pretrained tabular foundation models on scrambled raw tables (`Matérn-3/2 GP` joint NLL $#c.blind_gp_auto_jnll$, `AR(1) + cov. shift` joint NLL $#c.blind_ar_auto_jnll$ versus $#c.blind_ar_tabpfn_jnll$ for `TabPFN v2`, `Hetero. Student-t` joint NLL $#c.blind_hetero_auto_jnll$ versus $#c.blind_hetero_tabpfn_jnll$ for `TabPFN v2`, and `Duplicate latent` energy $#c.blind_dup_auto_energy$ versus $#c.blind_dup_epicl_energy$ for `EpICL`) while running in $87.1$--$133.7$ ms on CPU ($3.2 times$ to $4.4 times$ faster than `TabPFN v2` and $69 times$ to $106 times$ faster than `EpICL`) and preserving exact duplicate-site latent atoms.

#figure(
  text(size: 7.5pt)[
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
        columns: (1.30fr, 1.62fr, 0.88fr, 0.88fr, 0.92fr, 0.84fr, 0.92fr),
        align: (left, left, right, right, right, right, right),
        table.header(
          [Family], [Method], [Marg. NLL], [Joint NLL], [Dep. gain], [Energy], [Prod. energy],
        ),
        ..rows,
      )
    }
  ],
  caption: [Marginal versus per-response joint negative log-likelihood (nats; dependence gain is $"Marg. NLL" - "Joint NLL"$) and joint energy versus independent product-marginal energy across four representative geometries ($K = #c.k_full$).],
) <tab:coupling>

#figure(
  text(size: 7.9pt)[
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
          [Family], [Split], [PIT KS], [PIT $W_1$], [Raw 90% traj.], [Post-cal. traj.], [Regime],
        ),
        ..rows,
      )
    }
  ],
  caption: [First-query probability integral transform (PIT) Kolmogorov--Smirnov and Wasserstein-1 distances to $op("Uniform")(0, 1)$, alongside raw and post-threshold simultaneous 90% trajectory coverage for `NumenomicsPFN` ($25$ calibration tasks).],
) <tab:calibration>

@tab:coupling and @tab:calibration summarize dependence gains and simultaneous trajectory calibration. On `BMA quadratic` and `Gaussian process`, `NumenomicsPFN` captures the full oracle dependence gain ($+0.7484$ and $+0.0438$ nats per response, compared with exact oracle gains of $+0.7465$ and $+0.0438$), alongside $+0.1298$ nats per response on held-out `Synthetic control`, whereas `BalancedCoupling` suffers negative dependence gain on `NIG linear` ($-0.1214$) from 1D quantile-band concentration. Calibrating on $25$ exchangeable `dev` tasks raises simultaneous $90%$ trajectory coverage on `NIG linear`, `BMA quadratic` and `Grouped pooling` under a finite-sample conformal guarantee, while held-out `val` (`Gaussian process`) and `holdout` (`Interrupted series`) families report `transfer` coverage calibrated strictly on `dev`.

= Limitations and future directions

Three concrete limitations remain:
+ *Shared block scale versus independent Student shocks.* `EllipticalMixture` shares one random scale $T_H$ across all $m$ queries within each component. While mathematically exact for conjugate Normal-Inverse-Gamma posteriors, heavy-tailed simulators with independent per-observation Student-$t$ measurement noise (`pfn_robust_v1`) induce mild excess tail co-movement ($approx 0.09$ nats of negative dependence gain); adding a dedicated product-Student emission variant over posterior coefficient quadrature nodes will separate shared parameter uncertainty from independent heavy-tailed shocks.
+ *Continuous training objective alignment.* Meta-training currently optimizes the smooth dyadic bar log-likelihood while continuous predictions evaluate @eq:continuous-process with an 80/20 baseline floor; optimizing out-of-fold continuous mixture log-likelihood directly will tighten calibration of the residual weight $eta$.
+ *High-dimensional raw-table discovery.* Context-only lattice-clock and univariate Student scale banks handle low-to-moderate tabular dimensions cleanly, whereas unstructured nonlinear interactions across dozens of covariates remain better served by large pretrained tabular transformers or hybrid feature extractors feeding analytical Bayesian heads.

#heading(level: 1, numbering: none)[Appendix A. Formal verification scope]

Formal verification in `pudding` spans two complementary layers: twenty-six Lean 4 theorems audited in `CascadeVNext.Phase3Audit` (`0 sorry`, standard axioms `propext`, `Classical.choice` and `Quot.sound` only) and eight captured-MIR scalar Rust equivalence proofs checked by `cargo-anneal` (`numenomics-sbi::pfn_kernels`, SHA-256 `777c70e3b8e58755476ac0bab619d2660381623ea0b7be7864bb79a2e9a31e89`).

The fifteen theorems in `CascadeVNext.PriorFittedNetwork` establish:
+ *Scoring and projectivity*: finite-space conditional block log-score KL decomposition (`conditional_log_score`; continuous densities require separate measurability and integrability hypotheses), abstract symmetric attention equivariance (`set_predict_equivariant`; direct AR conditioning assumes ordered timestamps while canonicalized GP solves sort context coordinates), finite-mixture product-emission marginal deletion invariance (`epistemic_projective`, applying directly to @eq:definetti) and total covariance decomposition (`epistemic_covariance_sum`).
+ *Lomax bar calculus*: nonnegativity and unit integral of Lomax-winged bars (`bar_law`), partition log-regret decomposition (`partition_log_regret`), closed-form CRPS integrals on linear segments and Lomax wings (`crps_linear_piece`, `crps_lomax_wing`) and pushforward equivariance of a fixed standardized law under positive affine maps (`positive_affine_predictive`).
+ *Dyadic tickets, rank order and discrete TV*: positivity and exact sum conservation $sum_i d_i = M$ of $2^24$-dyadic anchoring (`dyadic_anchor_simplex`), disjoint half-open ticket ownership (`unique_ticket`), dyadic split-conformal rank validity (`dyadic_order_rank`), integer total-variation acceptance equivalence (`integer_tv_iff`), conservative omitted-family TV bound (`omitted_family_tv`) and exact marginal ticket conservation of `BalancedCoupling` (`balanced_coupling_preserves_marginals`).

The eleven theorems in `CascadeVNext.PriorFittedNetworkV2` extend coverage to the continuous process and discovery mechanisms:
+ *Standardization, cubature and latent atoms*: scalar mixture total-variance and affine standardization (`predictive_mixture_moments_and_affine`), exact first and second moments of equal-weight orthonormal antithetic cubature in the retained subspace (`antithetic_orthonormal_cubature_moments`), diagonal variance conservation and discarded cross-covariance bound (`variance_split_discarded_covariance_bound`), and strictly positive duplicate-difference variance for conditionally independent positive-variance emissions (`duplicate_latent_independent_emission_gap`).
+ *Scale mixtures, GP Schur, AR(1) and polynomial kernels*: second- and fourth-order covariance identities for Gaussian scale mixtures under finite fourth-moment hypotheses (`scale_mixture_second_and_fourth_moments`, implying scalar excess kurtosis $frac(3 op("Var")(T), (bb(E)[T])^2)$; note $nu <= 4$ Student laws violate finite fourth moments), algebraic restriction invariance of Gaussian Schur complements (`gaussian_schur_projectivity`), stationary causal integer-step AR(1) whitening and centered conditional forecast covariance given $e_0$ under conditional innovation moment hypotheses (`ar1_whitening_and_conditional_covariance`), the chronological AR(1) spectral lower bound $C - sigma^2 / (1 + |rho|)^2 I succ.eq 0$ (`ar1_covariance_spectral_floor`), and positive semidefiniteness of the degree-2 polynomial discovery kernel $lambda (1 + z^top z' / d)^2$ (`polynomial_kernel_psd`).
+ *Continuous rank transport and baseline protection*: marginal conservation of continuous stratum rank coupling on $[0, 1)$ (`continuous_rank_coupling_preserves_marginals`, which permits zero joint density at $lambda_j = 1$) and the pointwise scalar log-regret bound $-ln((1 - eta) p + eta q) + ln p <= -ln(1 - eta)$ for strictly positive baseline density $p > 0$ (`protected_mixture_log_regret_bound`).

At the Rust level, `cargo-anneal` verifies the captured Mid-Level Intermediate Representation of all eight discrete scalar functions in `pfn_kernels.rs` (`context_key`, `prefix_step`, `positive_endpoint`, `mass_delta`, `owns_ticket`, `conformal_rank`, `tv_term` and `tv_accept`), and CI verifies SHA-256 identity against `numenomics` while rejecting two negative PFN mutants (`m5_pfn_owns_ticket_rust` and `m6_pfn_tv_accept_rust`) with `proof_failed` in phase `audit`. Floating-point linear algebra in `faer`, JSON transport, neural training dynamics and out-of-bank model misspecification remain outside the formal proof boundary and are tested empirically.

#bibliography("references.bib", title: "References", style: "ieee")

#heading(level: 1, numbering: none)[Availability]

Open-source implementations, formal proofs, benchmark runners and interactive release tables are available in #link("https://github.com/Numenomics/numenomics")[`Numenomics/numenomics`], #link("https://github.com/Numenomics/pudding")[`Numenomics/pudding`], #link("https://github.com/Numenomics/apin")[`Numenomics/apin`], and #link("https://eval.numenomics.com")[`eval.numenomics.com`].

#heading(level: 1, numbering: none)[AI Assistance Disclosure]

This work was developed with research, formal verification, software engineering and drafting assistance from automated AI coding and reasoning systems.
