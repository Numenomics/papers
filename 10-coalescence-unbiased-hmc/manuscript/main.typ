#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Running thousands of short Markov chains in parallel is natural on modern accelerators, but averaging independent short chains does not remove finite-time burn-in bias. Unbiased Markov chain Monte Carlo (MCMC) via coupled chains and the Glynn-Rhee telescoping estimator removes burn-in bias exactly, yet practical coupled Hamiltonian Monte Carlo (HMC) often suffers from slow coalescence, heavy-tailed meeting times, and high variance on anisotropic, curved, or high-dimensional hierarchical posteriors. We present a coalescence engineering framework for exact, finite-sample unbiased parallel HMC in JAX. Our design combines (1) a two-stage frozen pilot that fits a Cholesky preconditioner and calibrates step sizes in whitened coordinates while preserving exact unbiasedness under explicit integrability and meeting-time tail conditions, (2) an ordering-agnostic frozen Phase-1 lower-triangular quadratic transport map (`QTM-CE-HMC`) with constant Jacobian determinant that flattens curved nonlinear valleys without extra Jacobian-gradient cost, (3) a three-regime contractive mixture kernel pairing synchronously coupled preconditioned HMC with two-scale reflection-maximal preconditioned MALA using exact zero-tolerance overlap ratios, and (4) a streaming $L$-lag Glynn-Rhee estimator in $O(d + p)$ per-pair carry memory vectorized across $R$ parallel pairs, supporting both an uncapped exact mode and optional frozen Langevin-Stein control variates. We prove that sharing a single frozen pilot across $R$ parallel pairs introduces zero $O(1)$ variance floor when the pooled second moment is finite. Across nine synthetic, `posteriordb`, and real-world benchmarks, including a $d = 15$ Bodyfat Gamma GLM (condition number $423.2$) and a $d = 47$ nested hierarchical Linespots Beta GLMM ($N = 480$, condition numbers $1107.5$ non-centered and $698.9$ centered), coalescence engineering achieves $100%$ coalescence on eight of nine targets (and $100%$ on the ninth with `QTM-CE-HMC`), cutting median meeting times by $4.1 times$ to over $117 times$ and rollout gradient cost by up to $22.2 times$ ($14.2 times$ amortized with pilot warmup) relative to a budgeted Heng and Jacob coupled HMC baseline. On the strongly curved 10D Rosenbrock valley, `QTM-CE-HMC` achieves $100%$ coalescence and cuts realized standardized error by $83.1 times$ versus cap-truncated affine `CE-HMC` ($79.7%$ met) and $479 times$ versus cap-truncated Heng and Jacob ($71.9%$ met), generalizes to randomly permuted and non-quadratic sinusoidal valleys, and passes uncapped $R = 256$ exactness checks even under deliberate map perturbation. Evaluated on identical rollout paths, frozen Stein control variates reduce coordinatewise replicate sample variance by $1.25 times$ to $1.54 times$ across both Linespots parameterizations and `QTM-CE-HMC` on 10D Rosenbrock. We also document rapid coalescence deterioration on separated multimodal mixtures.
  ],
  keywords: (
    "Unbiased MCMC",
    "Hamiltonian Monte Carlo",
    "Coupling",
    "Reflection-Maximal MALA",
    "Parallel Sampling",
    "Glynn-Rhee Estimator",
  ),
  bib-path: "/10-coalescence-unbiased-hmc/manuscript/references.bib",
)

= Introduction

Modern array hardware makes running hundreds or thousands of Markov chains in parallel cheap, while running a single chain sequentially for $10^5$ iterations remains wall-clock bottlenecked @bradbury2018jax @cabezas2024blackjax. Recent parallel HMC methods such as ChEES-HMC @hoffman2021adaptive, MEADS @hoffman2022tuning, and Nested $hat(R)$ @margossian2025nested improve throughput in the many-short-chains regime, but they remain asymptotically biased for any fixed chain length. When $R$ independent short chains are averaged, variance shrinks as $O(1 / R)$ while initialization bias stays constant, so root-mean-squared error (RMSE) hits a flat plateau.

Unbiased MCMC via couplings and the Glynn-Rhee telescoping estimator @glynn2014exact @jacob2020unbiased eliminates this bias plateau exactly. By simulating coupled pairs $(X_t, Y_(t-L))$ with identical marginals that meet at a finite random time $tau^((L)) = inf {t >= L : X_t = Y_(t-L)}$ and remain identical thereafter, one obtains an exact unbiased estimator $H_(k:m)^((L))$ whose $R$-replicate average converges at the $O(1 / sqrt(R))$ rate as parallelism $R$ grows.

In practice, however, a wide gap separates theoretical coupling constructions from fast, low-variance parallel HMC. Heng and Jacob @heng2019unbiased paired synchronously coupled HMC with a maximal-coupled random-walk Metropolis (RWMH) kernel. While exact, isotropic RWMH coalescence degrades rapidly with dimension $d$ and posterior anisotropy: small steps yield tiny meeting probabilities, while large steps yield vanishing Metropolis-Hastings acceptance. Theoretical work on two-scale couplings @bourabee2020coupling @bourabee2021twoscale and maximal Metropolis-Hastings couplings @wang2021maximal established sharp contraction tools, and multinomial HMC couplings @xu2021couplings improved robustness on log-concave targets, yet anisotropic and curved Bayesian posteriors still trigger heavy-tailed meeting times that inflate both Glynn-Rhee variance and vectorized straggler cost.

We bridge this gap through *coalescence engineering*: designing every component of a coupled HMC sampler to compress the meeting-time distribution without breaking exact finite-sample unbiasedness. Our contributions are:

+ *Two-stage frozen pilot conditioning with zero variance floor.* We fit a shrunk Cholesky preconditioner $L = "chol"(Sigma_0)$ and calibrate whitened step sizes in a short Phase-1 pilot, then freeze all parameters before Phase 2. We prove (Theorem 1) that under explicit conditional convergence, $(2 + eta)$-moment, geometric meeting-tail, and unconditional second-moment assumptions matching @jacob2020unbiased, conditioning on the pilot preserves exact unbiasedness and introduces zero $O(1)$ between-pilot variance when amortized across $R$ parallel pairs.
+ *Ordering-agnostic frozen quadratic transport (`QTM-CE-HMC`).* For nonlinear curved valleys where global affine whitening fails, we fit a frozen lower-triangular quadratic diffeomorphism $x = T(u)$ from Phase-1 pilot samples using an empirical asymmetric quadratic-$R^2$ variable ordering. Because its Jacobian determinant is strictly constant, running `CE-HMC` on the pullback density incurs zero Jacobian-gradient overhead and preserves exact Theorem 1 unbiasedness regardless of map approximation error.
+ *Three-regime contractive whitened mixture kernel.* We replace isotropic RWMH with a frozen mixture of synchronously coupled preconditioned HMC (macro-contraction) and two-scale reflection-maximal preconditioned MALA at step scales $(sigma_"small", sigma_"big")$ in whitened coordinates (micro-coalescence and meso-bridging), using exact zero-tolerance whitened overlap ratios, scale-invariant unit reflection directions, and common Metropolis-Hastings uniforms (Proposition 1).
+ *Streaming $O(d + p)$-carry $L$-lag estimator with uncapped exact mode and optional Stein control variates.* Building on lagged multiplicity counting @biswas2019estimating @jacob2020unbiased, we give a closed-form integer multiplicity weight (Proposition 2) that accumulates arbitrary $p$-dimensional functionals $h(x, nabla log pi(x))$ in $O(d + p)$ per-pair streaming carry memory inside a `jax.vmap` loop. An uncapped exact mode (`safety_cap=None`) continues until both coalescence and window completion, while budgeted benchmarking explicitly flags censored quantiles and cap-truncated comparators. Optional frozen Langevin-Stein control variates @craiu2022double reuse Phase-2 target gradients at zero extra rollout cost.
+ *Rigorous verification and nine-target empirical evaluation.* We verify ten exactness invariants in `float64` (including dedicated regression tests for sub-$10^(-12)$ reflection-maximal coupling and non-finite initial states), benchmark against a Heng and Jacob @heng2019unbiased baseline, isotropic coupled HMC, and biased parallel short chains on nine synthetic, `posteriordb` @magnusson2025posteriordb, and real-world targets up to $d = 47$ (a nested hierarchical Linespots Beta GLMM), report paired identical-path Stein variance reductions with bootstrap confidence intervals, and characterize limitations on non-quadratic ridges and separated multimodal mixtures.

= Method and Theoretical Guarantees

Let $pi$ be a target probability density on $RR^d$ with differentiable log-density $log pi(x)$, and let $h : RR^d -> RR^p$ be an integrable test function whose expectation $pi(h) = EE_pi [h(X)]$ we wish to estimate.

== Frozen Pilot-Conditioned Whitening

Unpreconditioned coupled HMC contracts slowly along stiff directions of an anisotropic posterior with condition number $kappa(Sigma) >> 1$. Adapting a preconditioner *during* the coupled phase violates the Markov property and breaks unbiasedness. Instead, we separate execution into two strictly isolated phases:

- *Phase 1 (Frozen Pilot).* Using a dedicated PRNG key generating $sigma$-algebra $cal(F)_"pilot"$, we run four short adaptive chains (Stage 1a: BlackJAX window-adapted NUTS for preconditioned pilots; isotropic adaptive HMC for unpreconditioned baselines) to estimate an empirical mean $mu_0$ and shrunk covariance $Sigma_0 = (1 - lambda) hat(Sigma) + lambda "diag"(hat(Sigma)) + eta I_d$ with Cholesky factor $L = "chol"(Sigma_0)$ and inverse $L^(-1)$. We then run 40 Robbins-Monro calibration steps (Stage 1b) directly on the $L$-whitened HMC kernel to tune $epsilon_"HMC"$ to a target acceptance rate of $0.75$, clipping $epsilon_"HMC" in [10^(-4), 0.80]$, $sigma_"small" = "clip"(0.95 epsilon_"HMC", 10^(-4), 0.70)$, and $sigma_"big" = "clip"(2.40 epsilon_"HMC", 3 times 10^(-4), 1.80)$. All pilot parameters $theta_"pilot" = (mu_0, L, L^(-1), epsilon_"HMC", sigma_"small", sigma_"big")$ are frozen before Phase 2 starts.
- *Phase 2 (Parallel Coupled Rollout).* Conditioned on $theta_"pilot"$, we launch $R$ conditionally independent coupled pairs via `jax.vmap`, each initialized with $X_0^((r)), Y_0^((r)) ~^(text("i.i.d.")) pi_0^"valid"$, where $pi_0^"valid"$ is the Gaussian law $cal(N)(mu_0, s_0^2 L L^top)$ conditioned (via rejection sampling) on finite log-density and finite score. Using the identical valid initialization law for both marginals prevents any chain from starting at $-infinity$ log-density and stalling on invalid acceptance ratios.

#theorem(title: "Exact Unbiasedness and Zero Pilot-Variance Floor")[
  Let $cal(F)_"pilot"$ be the $sigma$-algebra generated by Phase 1, and fix lag $L >= 1$, window $0 <= k <= m$, and test function $h : RR^d -> RR^p$. Assume that almost surely given $cal(F)_"pilot"$:
  (i) the frozen coupled kernel $overline(P)_(theta_"pilot")$ has $pi$-invariant marginals $P_(theta_"pilot")$ with marginal expectation convergence $EE[h(X_t) | cal(F)_"pilot"] -> pi(h)$ as $t -> infinity$;
  (ii) there exist $eta > 0$ and an $cal(F)_"pilot"$-measurable finite random variable $D < infinity$ such that $sup_(t >= 0) EE[norm(h(X_t))^(2 + eta) | cal(F)_"pilot"] <= D$;
  (iii) the coupling is faithful ($X_t = Y_(t-L)$ for all $t >= tau^((L))$) and has a geometric conditional meeting tail $PP(tau^((L)) > t | cal(F)_"pilot") <= C delta^t$ for all $t >= 0$ with $cal(F)_"pilot"$-measurable $C < infinity$ and $delta in (0, 1)$; and
  (iv) unconditionally across pilots, $EE[norm(H_(k:m)^((L), (1)))^2] < infinity$.
  Then for any $R >= 1$ conditionally independent uncapped pairs sharing the same frozen pilot $theta_"pilot"$, the pooled estimator $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$ satisfies
  $
    EE[overline(H)_R] = pi(h)
    quad "and" quad
    "Var"(overline(H)_R) = 1 / R EE["Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")] < infinity.
  $
]

#proof[
  Conditioned on $cal(F)_"pilot"$, the valid initial law $pi_0^"valid"$ and transition kernel $overline(P)_(theta_"pilot")$ are deterministic and non-adaptive. Under assumptions (i)--(iii), the $L$-lag Glynn-Rhee telescoping theorem @glynn2014exact @biswas2019estimating @jacob2020unbiased guarantees that each $H_(k:m)^((L), (r))$ is well-defined in $L^2(PP(dot | cal(F)_"pilot"))$ with $EE[H_(k:m)^((L), (r)) | cal(F)_"pilot"] = pi(h)$ almost surely, hence $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ almost surely. Taking expectations yields $EE[overline(H)_R] = pi(h)$ by the law of total expectation. Assumption (iv) ensures that $EE["Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")] < infinity$, so the law of total variance applies:
  $
    "Var"(overline(H)_R)
    = EE["Var"(overline(H)_R | cal(F)_"pilot")] + "Var"(EE[overline(H)_R | cal(F)_"pilot"]).
  $
  Because $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ is a deterministic constant, the second term is identically zero. Conditional independence of the $R$ pairs given $cal(F)_"pilot"$ gives $"Var"(overline(H)_R | cal(F)_"pilot") = R^(-1) "Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")$, completing the proof.
]

Theorem 1 highlights a key structural advantage over biased parallel warmup: sharing one frozen pilot across $R$ uncapped unbiased pairs amortizes pilot cost over all $R$ replicates without introducing any $O(1)$ variance floor, provided unconditional second moments across pilots remain finite. Because verifying assumptions (i)--(iv) analytically for complex non-log-concave hierarchical posteriors remains open in general, our empirical conclusions on real-world targets are conditional on those regularity conditions and backed by numerical consistency checks.

== Frozen Phase-1 Triangular Quadratic Transport Map (`QTM-CE-HMC`)

Global affine whitening $x = mu_0 + L u$ cannot flatten curved nonlinear valleys such as Rosenbrock ridges $x_(2i+1) approx x_(2i)^2$, where local curvature varies across the support. Because Theorem 1 holds for *any* frozen diffeomorphism $T : RR^d -> RR^d$ learned solely from Phase-1 pilot draws $X_"pilot" in RR^(N times d)$, we introduce a closed-form ordering-agnostic lower-triangular quadratic transport map (`QTM-CE-HMC`):

+ *Empirical variable ordering:* For every pair $(j, k)$, we compute pairwise asymmetric quadratic predictability $Delta R^2_(j -> k) = R^2_"quad"(k <- j) - R^2_"quad"(j <- k)$ from pilot draws, accumulating differences exceeding $0.05$ into a per-variable out-score and sorting descending (rounding scores to four decimals and breaking ties by input index) to obtain permutation $pi$. This heuristic empirically places nonlinear valley parents before children without problem-specific hardcoding; because ties are broken by input index, strict equivariance under tied columns is not claimed.
+ *Sequential gated quadratic regression:* In permuted coordinates $y = x_pi$, we fit sequentially for $j = 0, dots, d - 1$:
  $
    y_j = b_j + a_j u_j + sum_(k < j) c_(j k) u_k + sum_(k < j) q_(j k) u_k^2, quad a_j > 0,
  $
  activating the pruned ridge-regularized quadratic terms $q_(j k)$ only when quadratic $R^2$ exceeds linear $R^2$ by at least $0.04$. Exact inversion $u = T^(-1)(x)$ follows by $O(d^2)$ forward substitution.
+ *Constant Jacobian and exact unbiasedness:* Up to permutation $pi$, the Jacobian $J_T(u)$ is lower-triangular with constant positive diagonal $a_j$, so $log |det J_T(u)| = sum_(j=1)^d log a_j$ is strictly constant (zero extra Jacobian-gradient cost). Running uncapped `CE-HMC` in $u$-space on the exact pullback density $log tilde(pi)(u) = log pi(T(u)) + sum_j log a_j$ and evaluating $h(T(u))$ in original $x$-space preserves exact finite-sample unbiasedness and zero pilot-variance floor whenever the pullback kernel and pushforward functional satisfy Theorem 1, even when $T$ is only an approximate fit.

== Optional Zero-Cost-Rollout Langevin-Stein Control Variates

Because Phase 2 already evaluates the exact score $g(x) = nabla log pi(x)$ at every accepted state, we can optionally wrap the test function with a frozen Phase-1 degree-1 Langevin-Stein control variate $tilde(h)(x, g) = h(x) - C g(x)$, where $C in RR^(p times d)$ is fit by ridge regression on Phase-1 pilot draws (costing $N_"pilot"$ pilot gradient evaluations, included in pilot totals) and frozen before Phase 2. Conditional on frozen $C$, if $nabla log pi$ is $pi$-integrable with vanishing boundary flux ($EE_pi [nabla log pi(X)] = 0$), then $EE_pi [tilde(h)(X, g(X))] = pi(h)$ identically at zero extra Phase-2 rollout gradient evaluations. For degree-2 control variates in $u$-space, appending $1 + u_j partial_j log tilde(pi)(u)$ additionally requires $u_j partial_j log tilde(pi)(u)$ to be $tilde(pi)$-integrable with vanishing boundary flux for $u_j tilde(pi)(u)$, and both degrees require Theorem 1's moment conditions for the adjusted functional $tilde(h)$.

== Three-Regime Contractive Whitened Mixture Kernel

At each coupled step, we draw a single move selector shared by both chains:

+ *Macro-contraction (probability $p_"hmc" = 0.50$): Synchronously coupled preconditioned HMC.* Draw a shared whitened momentum $p_0 ~ cal(N)(0, I_d)$ and a randomized leapfrog step count $T ~ "Unif"{T_0 - 1, T_0, T_0 + 1}$ @bourabee2017randomized (preventing periodic resonances on quadratic targets). Integrate both chains via leapfrog with mass matrix $M = (L L^top)^(-1)$, using whitened velocity updates $p <- p + epsilon L^top nabla log pi(q)$ and position updates $q <- q + epsilon L p$, and accept or reject using a common uniform $U ~ "Unif"(0, 1)$. Any trajectory encountering a non-finite log-density or gradient is rejected deterministically by setting its log acceptance ratio to $-infinity$.
+ *Meso-bridging (probability $(1 - p_"hmc") p_"big"$) and micro-coalescence (remaining probability): Two-scale reflection-maximal preconditioned MALA.* For step scale $sigma in {sigma_"big", sigma_"small"}$, define the clipped whitened drift
  $
    d_sigma(x) = "clip"(1 / 2 sigma^2 L^top nabla log pi(x), -kappa sigma, kappa sigma),
  $
  where $kappa = 1.5$ prevents drift explosion in steep tails while remaining a deterministic function of $x$. The marginal proposal is $X' = x + L(d_sigma(x) + sigma Z)$ with $Z ~ cal(N)(0, I_d)$, which has proposal density $q_sigma(x' | x) prop exp(-1 / 2 norm((L^(-1)(x' - x) - d_sigma(x)) / sigma)_2^2)$. Because both $X'$ and $Y'$ share the covariance $sigma^2 L L^top$, mapping by $(sigma L)^(-1)$ reduces maximal reflection coupling @eberle2016reflection @wang2021maximal to standard isotropic Gaussians separated by the exact whitened mean gap
  $
    beta = (L^(-1)(x - y) + d_sigma(x) - d_sigma(y)) / sigma.
  $
  We draw $Z ~ cal(N)(0, I_d)$ and $W ~ "Unif"(0, 1)$. We special-case only an *exact* zero gap ($beta = 0$). For every nonzero $beta$, we compute the exact log overlap ratio $-Z^top beta - 1 / 2 norm(beta)_2^2$; if $log W < -Z^top beta - 1 / 2 norm(beta)_2^2$, we couple proposals exactly ($Y' = X'$); otherwise we reflect $Z_"ref" = Z - 2 (e^top Z) e$ using the scale-invariant unit direction $e = (beta / norm(beta)_infinity) / norm(beta / norm(beta)_infinity)_2$ (with no positive denominator floor) and set $Y' = y + L(d_sigma(y) + sigma Z_"ref")$. Both proposals are accepted or rejected with a common uniform $U ~ "Unif"(0, 1)$ using the exact Metropolis-Hastings ratio with $q_sigma$.

#proposition(title: "Marginal Faithfulness of the Three-Regime Kernel")[
  For any fixed nonsingular $L in RR^(d times d)$, step sizes $(epsilon_"HMC", sigma_"small", sigma_"big") > 0$, drift cap $kappa > 0$, and mixture weights, the coupled kernel $overline(P)$ satisfies $overline(P)((x, y), A times RR^d) = P(x, A)$ and $overline(P)((x, y), RR^d times B) = P(y, B)$ for all measurable $A, B subset RR^d$, where $P$ is $pi$-invariant. Moreover, if $x = y$, then $overline(P)((x, x), {(u, v) : u = v}) = 1$.
]

#proof[
  In the HMC regime, leapfrog integration with mass matrix $(L L^top)^(-1)$ is volume-preserving and reversible for each fixed $T$, and sharing $(p_0, T, U)$ leaves each marginal identical to standard randomized preconditioned HMC, which is $pi$-invariant @neal2011mcmc @bourabee2017randomized. In both MALA regimes, the drift $d_sigma(x)$ is a deterministic function of $x$ used symmetrically in $q_sigma(x' | x)$ and $q_sigma(x | x')$, so the Metropolis-Hastings step is $pi$-reversible regardless of clipping. In whitened coordinates, the exact zero-tolerance reflection-maximal coupling of $cal(N)(mu_x, I_d)$ and $cal(N)(mu_y, I_d)$ with $mu_x - mu_y = beta$ preserves both Gaussian marginals for every $beta in RR^d$ @wang2021maximal, and sharing $U$ preserves both Metropolis-Hastings marginals. Finally, when $x = y$, both chains share identical $(p_0, T, U)$ in HMC and have $beta = 0$ identically (coupling $Y' = X'$ with identical acceptance ratio) in MALA, so $X_(t+1) = Y_(t+1-L)$ deterministically.
]

== Streaming $L$-Lag Glynn-Rhee Estimator

For lag $L >= 1$ and averaging window $0 <= k <= m$, the $L$-lag Glynn-Rhee estimator @biswas2019estimating averages the single-time telescoping sums over $s in {k, dots, m}$:
$
  H_(k:m)^((L))(X, Y)
  = 1 / (m - k + 1) sum_(s=k)^m h(X_s)
  + 1 / (m - k + 1) sum_(s=k)^m sum_(j=1)^(floor((tau^((L)) - 1 - s) / L)) (h(X_(s + j L)) - h(Y_(s + (j - 1) L))).
$
Storing full trajectories $(X_t, Y_(t-L))$ inside `jax.vmap` requires allocating fixed-size buffers. Regrouping terms by time index $t = s + j L$ (following the lagged multiplicity formulation of @biswas2019estimating and @jacob2020unbiased) eliminates trajectory storage.

#proposition(title: "Streaming Multiplicity Weights for L-Lag Telescoping")[
  For any integer $L >= 1$ and $0 <= k <= m$, the bias-correction sum in $H_(k:m)^((L))$ equals
  $
    sum_(t = k + L)^(tau^((L)) - 1) (c_(k,m,L)(t)) / (m - k + 1) (h(X_t) - h(Y_(t - L))),
  $
  where the integer multiplicity $c_(k,m,L)(t)$ is given in closed form by
  $
    c_(k,m,L)(t) = max(0, floor((t - k) / L) - max(1, ceil((t - m) / L)) + 1).
  $
  In particular, for $L = 1$ and all $t >= k + 1$, $c_(k,m,1)(t) / (m - k + 1) = min(1, (t - k) / (m - k + 1))$.
]

#proof[
  A pair $(s, j)$ with $s in {k, dots, m}$ and $j >= 1$ satisfies $s + j L = t$ if and only if $k <= t - j L <= m$ and $j >= 1$. Rearranging gives $j >= max(1, ceil((t - m) / L))$ and $j <= floor((t - k) / L)$. Counting integers in this closed interval yields $c_(k,m,L)(t)$. When $L = 1$ and $t >= k + 1$, $j_max = t - k >= 1$ and $j_min = max(1, t - m)$, so $c_(k,m,1)(t) = min(m - k + 1, t - k)$.
]

Proposition 2 lets us accumulate $H_(k:m)^((L))$ for a $p$-vector functional in $O(d + p)$ per-pair streaming carry memory inside `jax.lax.while_loop` (while shared dense Cholesky or QTM factors use $O(d^2)$ memory and shared Stein matrices $O(p d)$ across all $R$ pairs). In exact mode (`safety_cap=None`), the loop continues the same pair, accumulators, and PRNG stream until both coalescence ($"met" = "True"$) and window completion ($t > m$), yielding an untruncated estimator. In budgeted timing mode (`safety_cap = C`), pairs reaching $t = C$ halt and emit $"met" = "False"$; any summary containing unfinished pairs represents a cap-truncated partial correction and restricted cost rather than an untruncated unbiased estimate. Algorithm 1 summarizes the exact uncapped procedure.

#algorithm(title: "Coalescence-Engineered Unbiased Parallel HMC (CE-HMC)")[
  *Input:* Target log-density $log pi$, dimension $d$, replicates $R$, window $(k, m)$, lag $L >= 1$. \
  *Phase 1 (Frozen Pilot):* \
  1. Run 4 short adaptive chains; pool post-burn draws to compute $mu_0$, shrunk covariance $Sigma_0$, $L = "chol"(Sigma_0)$, and $L^(-1)$. \
  2. Run 40 Robbins-Monro calibration steps on $L$-whitened HMC to set clipped $epsilon_"HMC"$, $sigma_"small"$, and $sigma_"big"$. Freeze $theta_"pilot"$. \
  *Phase 2 (Vectorized Parallel Pairs via `jax.vmap` over $r = 1, dots, R$):* \
  3. Draw $X_0, Y_0 ~^(text("i.i.d.")) pi_0^"valid"$ (Gaussian conditioned on finite log-density and finite score). Initialize accumulators $A = 0, B = 0$. \
  4. For $t = 0, dots, L - 1$: if $k <= t <= m$, set $A <- A + h(X_t) / (m - k + 1)$; then advance $X_t -> X_(t+1)$ under marginal kernel $P_(theta_"pilot")$. \
  5. Set $t <- L$, $"met" <- II[X_L = Y_0]$. While $(not "met") or (t <= m)$: \
  #h(1.2em) (a) If $k <= t <= m$, set $A <- A + h(X_t) / (m - k + 1)$. \
  #h(1.2em) (b) If $(not "met") and (t >= k + L)$, compute $c_(k,m,L)(t)$ (Prop. 2) and set $B <- B + (c_(k,m,L)(t) / (m - k + 1)) (h(X_t) - h(Y_(t-L)))$. \
  #h(1.2em) (c) If $(not "met") or (t < m)$: if $"met"$, advance $X_t -> X_(t+1)$ via $P_(theta_"pilot")$ and set $Y_(t+1-L) <- X_(t+1)$; else advance $(X_t, Y_(t-L))$ via $overline(P)_(theta_"pilot")$ and update $"met" <- II[X_(t+1) = Y_(t+1-L)]$. Increment $t <- t + 1$. \
  6. Return $H_(k:m)^((L), (r)) = A + B$ and $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$.
]

= Exactness Verification

Before benchmarking performance, we run an automated ten-test verification suite (`test_unbiased_hmc.py`) in `float64`, executing all unbiasedness checks in uncapped exact mode (`safety_cap=None`):

+ *Streaming $L$-lag algebraic identity:* Across seven edge-case configurations $(L, k, m) in {(1,0,5), (1,3,12), (3,0,5), (3,2,10), (3,6,15), (7,2,5), (7,5,20)}$, the streaming estimator matches a brute-force trajectory double sum to $< 10^(-12)$.
+ *Exact zero-tolerance reflection-maximal coupling:* On a flat-interior 1D target, exact equality $x = y$ remains identical across $32 / 32$ random keys; at small gap $10^(-3)$, `step_coupled` takes the reflected branch and matches $y - z$ to $< 10^(-14)$; and the production `_reflection_maximal_proposal` helper reflects (rather than forcing coincidence) at $norm(beta)_2 = 5 times 10^(-13)$ with a deliberately chosen overlap uniform $u = 1 - 10^(-13)$, while maintaining unit-norm reflection direction at $norm(beta)_2 = 5 times 10^(-200)$.
+ *Non-finite initialization rejection:* On a half-space truncated 2D normal ($x_1 > 0$, where $50%$ of raw Gaussian draws have $-infinity$ log-density), rejection-sampled initialization yields $100%$ uncapped coalescence ($tau_50 = 7.0$, $max |z| = 1.15$) with zero stuck trajectories.
+ *Marginal faithfulness:* Starting $N = 4096$ parallel pairs at stationarity on a rotated 6D Gaussian ($kappa = 50$) with an intentionally imperfect preconditioner and running 8 steps of `step_coupled`, both $X$ and $Y$ preserve exact mean and variance ($max_j |z_("mean", j)| = 0.62$).
+ *Uncapped unbiasedness on ill-conditioned rotated 10D Gaussian ($kappa = 10^3$):* Across $R = 256$ pairs, both $EE[X]$ and $EE[X^2]$ pass all-coordinate checks for $L = 1$ ($tau_50 = 8.0$, $max |z_"mean"| = 2.07$, $max |z_"sq"| = 1.07$) and $L = 5$ ($tau_50 = 14.0$, $max |z_"mean"| = 2.20$, $max |z_"sq"| = 1.48$).
+ *Deliberately misspecified pilot ($+4 sigma$ offset):* Shifting $mu_0$ by $+4$ posterior standard deviations on a 6D Gaussian ($kappa = 25$), $R = 256$ pairs with $k = 5, m = 25, L = 4$ coalesce in $tau_50 = 10.0$ steps with $max |z_"mean"| = 0.95$.
+ *Heavy-tailed 6D anisotropic Student-$t$ ($nu = 6$):* Across $R = 256$ pairs with $L = 5$, chains meet in $tau_50 = 12.0$ steps with $max |z_"mean"| = 1.23$.
+ *QTM invertibility, constant Jacobian, and empirical order discovery:* On randomly permuted 10D Rosenbrock draws (`[1,9,0,6,8,3,5,2,7,4]`), `fit_triangular_quadratic_map` recovers all five parent-before-child orderings, satisfies round-trip inversion $max |T(T^(-1)(X)) - X| = 3.55 times 10^(-15)$, and matches exact forward-mode autodiff $log |det J_T(u)|$ to $0.00$ across random points.
+ *Uncapped exactness of `QTM-CE-HMC` ($R = 256$, fitted and perturbed):* On 10D Rosenbrock with $L = 10$, both the fitted map ($tau_50 = 31.5$, $max |z| = 2.52$) and a deliberately perturbed map (shrinking off-diagonal linear and quadratic coefficients by $15%$, scaling diagonals $a_j$ by $1 + 0.10 sin(j + 1)$, and shifting intercepts $b_j$ by $+0.2$; $tau_50 = 37.0$, $max |z| = 0.97$) achieve $100%$ uncapped coalescence.
+ *Uncapped exactness of frozen degree-1 Stein control variates ($R = 256$):* On the rotated 10D Gaussian ($kappa = 10^3, L = 5$), both the fitted control-variate matrix $C$ ($tau_50 = 13.0$, $max |z| = 1.43$) and a perturbed matrix $0.7 C$ ($tau_50 = 14.0$, $max |z| = 2.09$) achieve $100%$ coalescence.

= Experimental Evaluation

We evaluate our coupled HMC configurations in JAX (`float64`): (1) `CE-HMC (L=1)`, our full three-regime preconditioned kernel with lag $L = 1$; (2) `CE-HMC (L-lag)`, the same kernel with $L = 10$; (3) `QTM-CE-HMC` on curved-valley targets; (4) `CE-HMC (L-lag) + Stein CV` (degree-1 control variate evaluated on the exact same frozen pilot and identical Phase-2 rollout paths as `CE-HMC (L-lag)`) on the $d = 47$ hierarchical GLMMs; (5) `Iso-CHMC`, using an isotropic adaptive HMC pilot ($L = I_d$) with two-scale reflection-maximal MALA; and (6) `HJ19 (HMC+RWMH)`, our benchmark configuration of Heng and Jacob @heng2019unbiased pairing isotropic synchronous HMC ($p_"hmc" = 0.50$) with two-scale maximal-coupled RWMH under the same isotropic pilot. Note that comparing `CE-HMC` against `Iso-CHMC` evaluates the complete preconditioned NUTS-pilot pipeline (metric whitening, initial mean, and step calibration) together, whereas `Iso-CHMC` versus `HJ19` isolates MALA over RWMH under an identical pilot.

All main-benchmark runs use $R = 64$ independent pairs per method in budgeted timing mode with cap $C = 1000$ ($C = 800$ in 50D) to bound CPU time on slow baselines. Exact unbiasedness under Theorem 1 applies strictly to the uncapped algorithm (`safety_cap=None`, used in all verification tests and the $R = 256$ exactness gate); budgeted rows reaching $100%$ coalescence have no observed truncation in the realized batch (so every realized estimate equals its uncapped value), whereas whenever $"Met" < 100%$, tables explicitly mark unidentifiable quantiles (`>C`), censored-interpolation lower bounds (`>=val`), and cap-truncated partial errors and restricted costs (`†`). Gradient counts measure logical per-pair evaluations (under `jax.vmap` with `jax.lax.cond`, SIMD vectorization may execute inactive branches on hardware); we report both rollout-only and pilot-amortized ($"rollout" + "pilot" / R$, counting exact BlackJAX warmup leapfrog steps) costs in text.

== Benchmark Suite and Real-World Case Studies

Our main suite spans nine targets: rotated ill-conditioned 20D and 50D Gaussians ($kappa = 10^4$), a 10D coupled Rosenbrock banana valley (five independent pairs $x_(2i) ~ cal(N)(1, 1)$, $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2, 0.25^2)$ with exact analytic means), a rotated anisotropic 10D Student-$t$ ($nu = 5, kappa = 50$), two `posteriordb` @magnusson2025posteriordb posteriors (`eight_schools_noncentered` at $d = 10$ and `blr` at $d = 6$), and three real-world Bayesian regression posteriors across two datasets:

+ *Bodyfat Gamma(log) GLM ($d = 15$):* $N = 249$ observations (`siri > 1`), $K = 13$ standardized collinear anthropometric predictors, plus intercept and log shape. Reference moments come from 4-chain BlackJAX NUTS ($10^4$ draws, $max hat(R) = 1.0007$, $min "ESS" = 4562$, $0$ divergences), with posterior condition number $423.2$.
+ *Linespots Hierarchical Beta GLMM ($d = 47$, Non-Centered and Centered):* Real-world empirical software engineering bug-prediction benchmark (`full_evaluation.csv`, $N = 480$ observations with `FixCount > 0`, 32 open-source projects nested within 8 programming languages, 2 algorithms). Observed `AUROC` values are clipped to $[10^(-5), 1 - 10^(-5)]$ (affecting 17 boundary observations), and predicted means $mu = "clip"("sigmoid"(eta), 10^(-7), 1 - 10^(-7))$ enter $"Beta"(mu phi, (1 - mu) phi)$ with additive project and language random intercepts $eta = beta_0 + beta_"alg" "Alg" + beta_"loc" "LOC"_z + beta_"fix" "Fix"_z + u_"proj"["Project"] + u_"lang"["language"]$ ($d = 47$ unconstrained parameters). We evaluate both the non-centered parameterization (`NCP`, $kappa = 1107.5$, 4-chain NUTS reference $8000$ draws with $max hat(R) = 1.0016$, $min "ESS" = 2131$, $4$ divergences) and the centered parameterization (`CP`, $kappa = 698.9$, $max hat(R) = 1.0012$, $min "ESS" = 2096$, $0$ divergences).

#figure(
  image("../results/figures/fig_meeting_ecdf.svg", width: 100%),
  caption: [Right-censored empirical CDFs of meeting times $tau$ across six key synthetic and real-world targets ($R = 64$ pairs per kernel). Coalescence-engineered preconditioning shifts meeting times left by one to two orders of magnitude on anisotropic and $d = 47$ hierarchical posteriors, while `QTM-CE-HMC` reaches $100%$ coalescence on the 10D Rosenbrock valley.],
) <fig-ecdf>

#figure(
  image("../results/figures/fig_meeting_summary.svg", width: 96%),
  caption: [Median meeting time $tau_50$ (points) and 90th percentile $tau_90$ (upper whiskers, right-censored at cap where $"Met" < 100%$) across all nine benchmark targets on a log scale. Compressing the upper tail $tau_90$ directly reduces vectorized straggler cost under `jax.vmap`.],
) <fig-summary>

#figure(
  include "../results/tables/tab_main_benchmark.typ",
  caption: [Multi-target benchmark summary across $R = 64$ independent pairs per method (cap $C = 1000$, $800$ in 50D). Only $100%$-met rows are untruncated; `†` marks cap-truncated restricted rollout cost and partial single-batch standardized error (`Std. Err.`), `>C` marks quantiles strictly above the cap, and `>=val` marks interpolated lower bounds using a censored upper order statistic. `Max |z|` is a fixed-seed coordinatewise discrepancy diagnostic against analytic or long-NUTS reference means (omitting reference Monte Carlo uncertainty and cross-coordinate correlation).],
) <tab-main>

Table @tab-main, Figure @fig-ecdf, and Figure @fig-summary show five consistent patterns:

+ *Large gains on real-world $d = 15$ and $d = 47$ posteriors.* On *Bodyfat Gamma GLM* ($d = 15, kappa = 423.2$), `CE-HMC (L=1)` achieves $100%$ untruncated coalescence with $tau_50 = 8.5$, $tau_90 = 14.0$, and $264$ rollout gradients per replicate ($689$ amortized with its NUTS pilot; realized error $0.0241$, $max |z| = 1.47$), whereas budgeted `Iso-CHMC` coalesces in $53.1%$ ($tau_50 = 856.5$, $101 times$ slower) and budgeted `HJ19` in $15.6%$ ($tau_50 > 1000$, $> 117 times$ slower, $20.6 times$ higher restricted rollout gradients and $7.9 times$ higher amortized gradients). On the $d = 47$ *Linespots Beta GLMM (NCP)* ($kappa = 1107.5$), `CE-HMC (L=1)` achieves $100%$ coalescence with $tau_50 = 22.5$ ($20.7 times$ faster than `HJ19`'s $466.0$ and $12.4 times$ faster than `Iso-CHMC`'s $278.0$) and $352$ rollout gradients per replicate ($1469$ amortized; $9.0 times$ fewer rollout gradients and $2.2 times$ fewer amortized gradients than cap-truncated `HJ19`), while `CE-HMC (L-lag)` cuts realized error by $72.2 times$ versus cap-truncated `HJ19` ($0.1558$ vs. $11.2521^dagger$). On the centered parameterization (`CP`, $kappa = 698.9$, where all methods reach $100%$ coalescence), `CE-HMC (L=1)` meets in $tau_50 = 13.0, tau_99 = 34.7$ with $277$ rollout gradients ($935$ amortized) and realized error $0.0531$ ($13.1 times$ faster $tau_50$, $16.6 times$ faster $tau_99$, $4.5 times$ fewer rollout gradients, $1.4 times$ fewer amortized gradients, and $64.7 times$ lower realized error than untruncated `HJ19`). On `posteriordb` `blr` ($d = 6$), `CE-HMC (L=1)` meets in $tau_50 = 6.0$ steps ($258$ rollout / $406$ amortized gradients) while both unpreconditioned baselines stall at $9.4%$ coalescence ($22.2 times$ higher restricted rollout cost, $14.2 times$ higher amortized cost); on `eight_schools_noncentered` ($d = 10$, $100%$ met for all methods), `CE-HMC (L=1)` cuts $tau_50$ by $4.1 times$ and realized error by $43.9 times$ relative to `HJ19`.
+ *Paired identical-path variance reduction from frozen degree-1 Stein control variates.* Applying the frozen Phase-1 degree-1 Stein control variate to the *exact same* frozen pilot and identical Phase-2 trajectories on the $d = 47$ Linespots posteriors adds zero rollout gradients (costing $320$ pilot gradients to fit $C$) and reduces coordinatewise replicate sample variance on `NCP` from $1.061$ to $0.690$ (paired variance ratio $0.651$, bootstrap 95% CI $[0.619, 0.761]$, a $1.54 times$ variance reduction; realized error $0.1558 -> 0.1432$) and on `CP` from $0.410$ to $0.319$ (paired ratio $0.778$, 95% CI $[0.623, 0.828]$, a $1.28 times$ reduction; realized error $0.0863 -> 0.0747$), with all $max |z| <= 2.55$.
+ *Dimension and anisotropy resilience.* On rotated Gaussians with $kappa = 10^4$, `CE-HMC` achieves $100%$ untruncated coalescence at both $d = 20$ ($tau_50 = 34.0$, $tau_90 = 67.5$) and $d = 50$ ($tau_50 = 61.0$, $tau_90 = 105.5$), cutting rollout gradient evaluations by $4.3 times$ to $6.2 times$ versus cap-truncated `HJ19` ($78.1%$ to $82.8%$ met). Note that at $R = 64$, the large NUTS pilot on 50D Gaussian ($154034$ total pilot evaluations across 4 chains: $153628$ warmup and post-warmup leapfrog steps plus $402$ calibration gradients and $4$ initial evaluations) makes amortized cost higher than restricted `HJ19` cost until $R$ grows larger, illustrating the importance of reporting both rollout and amortized costs.
+ *Variance reduction via $L$-lag coupling.* Adding lag $L = 10$ slightly increases $tau_50$ (since $tau^((L)) >= L$) but sharply cuts estimator variance whenever $tau_50$ is comparable to $m$: realized error drops $7.7 times$ on 20D Gaussian ($0.4217 -> 0.0544$, replicate sample variance $5.06 -> 0.87$), $4.6 times$ on 50D Gaussian ($0.7398 -> 0.1616$, sample variance $21.77 -> 1.23$), and $4.1 times$ on Linespots `NCP` ($0.6374 -> 0.1558$, sample variance $46.22 -> 1.06$).
+ *MALA versus RWMH ablation.* Comparing `Iso-CHMC` to `HJ19` under the exact same isotropic pilot isolates two-scale reflection-maximal MALA over RWMH (reducing $tau_50$ on 20D Gaussian from $169.0$ to $122.5$, on Linespots `NCP` from $466.0$ to $278.0$, and on Linespots `CP` from $170.5$ to $93.5$).

== Conquering Curved Valleys via `QTM-CE-HMC`

On `10D Rosenbrock` in the main benchmark (Table @tab-main), global affine whitening (`CE-HMC`) cannot flatten the quadratic ridge $x_(2i+1) approx x_(2i)^2$, stalling at $79.7%$ to $82.8%$ coalescence with $tau_50 = 263.0$ ($L = 1$) and cap-truncated realized error $3.7873^dagger$ ($L$-lag). Replacing affine whitening with our frozen Phase-1 triangular quadratic map (`QTM-CE-HMC`) restores $100%$ untruncated coalescence: `QTM-CE-HMC (L=1)` meets in $tau_50 = 8.0$ ($32.9 times$ faster than affine `CE-HMC (L=1)` and $30.8 times$ faster than `HJ19`) using $337$ rollout gradients ($7.6 times$ fewer than cap-truncated `HJ19`), while `QTM-CE-HMC (L-lag)` achieves realized error $0.0456$ ($83.1 times$ lower than cap-truncated affine `CE-HMC (L-lag)` and $479 times$ lower than cap-truncated `HJ19` at $71.9%$ coalescence, $max |z| = 1.75$).

To test ordering discovery and generalization beyond canonical Rosenbrock, Table @tab-qtm reports four dedicated curved-valley experiments: (1) standard 10D Rosenbrock with a paired identical-path degree-2 Stein control-variate ablation, (2) randomly permuted 10D Rosenbrock (`[1,9,0,6,8,3,5,2,7,4]`), (3) a non-quadratic sinusoidal valley $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2 + 0.35 sin(2 x_(2i)), 0.25^2)$ with exact analytic mean $EE[x_(2i+1)] = 2 + 0.35 sin(2) e^(-2)$, and (4) an uncapped $R = 256$ exactness gate including the deliberately perturbed QTM defined in Section 3.

#figure(
  include "../results/tables/tab_qtm_valleys.typ",
  caption: [Curved-valley stress tests and uncapped $R = 256$ exactness gate for `QTM-CE-HMC`. `Rep. Var` reports coordinatewise standardized sample variance across replicates; `†`, `>1000`, and `>=val` mark cap-truncated comparators (`Met < 100%`).],
) <tab-qtm>

Four findings stand out in Table @tab-qtm: (a) on randomly permuted 10D Rosenbrock, the NUTS-pilot ordering heuristic discovers permutation `[7,9,4,3,2,0,8,1,6,5]`, recovering all $5 / 5$ parent-before-child pairs and achieving $100%$ coalescence ($tau_50 = 25.0$, realized error $0.0466$, $70.7 times$ lower than cap-truncated affine `CE-HMC` at $89.1%$ met and $376 times$ lower than cap-truncated `HJ19` at $78.1%$ met); (b) on the non-quadratic sinusoidal valley, `QTM-CE-HMC (L-lag)` still achieves $100%$ coalescence and cuts realized error by $7.6 times$ versus cap-truncated affine `CE-HMC` ($0.5047$ vs. $3.8412^dagger$ at $95.3%$ met) and $53.9 times$ versus cap-truncated `HJ19` ($27.2305^dagger$ at $73.4%$ met); (c) on standard 10D Rosenbrock (Table @tab-qtm run), evaluating degree-2 Stein CV on *identical* rollout paths reduces coordinatewise replicate sample variance from $0.101$ to $0.081$ (paired ratio $0.803$, 95% CI $[0.719, 0.880]$, a $1.25 times$ reduction; realized error $0.0268 -> 0.0242$); and (d) in the uncapped $R = 256$ exactness gate, both fitted (`Std. Err. = 0.0203`, $max |z| = 1.01$) and perturbed (`Std. Err. = 0.0290`, $max |z| = 1.31$) maps achieve $100%$ coalescence with no detectable bias.

== Parallel Scaling: $O(1 / sqrt(R))$ Decay vs. Biased Short-Chain Plateau

To test the many-short-chains scaling regime, we run $R_max = 512$ independent replicates (sharing one frozen pilot per target) on `20D Gaussian (k=1e4)` and `Bodyfat Gamma GLM (d=15)`. Every sampler starts from the *same* shifted initialization $pi_0^"shift" = cal(N)(mu_0 + 2.5 "diag"(Sigma_0)^(1 / 2), 0.2^2 Sigma_0)$ and uses a short window ($k = 3, m = 18$, lag $L = 6$ for `CE-HMC (L-lag)` and uncorrected `Biased Short-Chain HMC`, and 8 warmup + 15 sampling steps for `Biased Short-Chain NUTS`, counting exact warmup and sampling leapfrog evaluations). All four coupled 512-pair pools achieved $100%$ coalescence. Using a consistent bootstrap design (40 resamples with replacement at every $R in {4, 8, 16, 32, 64, 128, 256, 512}$), we report root-mean-squared standardized error (computed from mean squared error before taking square roots) in Table @tab-scaling and mean subsample error with $plus.minus 1$ SD ribbons in Figure @fig-scaling.

#figure(
  image("../results/figures/fig_rmse_scaling.svg", width: 100%),
  caption: [Standardized posterior-mean error versus parallel replicate count $R$ (log-log scale) under a shared $+2.5 sigma$ initialization shift ($100%$-met pools, 40 bootstrap resamples with replacement). Uncorrected short-chain HMC and short-warmup NUTS hit flat bias plateaus, whereas `CE-HMC (L=1)` and `CE-HMC (L-lag)` track the $O(1 / sqrt(R))$ slope (dotted line).],
) <fig-scaling>

#figure(
  include "../results/tables/tab_scaling_summary.typ",
  caption: [Parallel scaling summary from $R = 4$ to $R = 512$ replicates (computed as root-mean-squared error over 40 bootstrap resamples with replacement; theoretical unbiased gain $sqrt(512 / 4) = 11.31 times$). All coupled pools reached $100%$ coalescence; NUTS gradient counts include exact warmup leapfrog evaluations.],
) <tab-scaling>

Figure @fig-scaling and Table @tab-scaling provide a fixed-pool illustration consistent with Theorem 1's conditional scaling rate. On `20D Gaussian (k=1e4)`, `Biased Short-Chain HMC` plateaus immediately at RMSE $0.8049$ ($1.08 times$ gain over a $128 times$ increase in $R$), and `Biased Short-Chain NUTS` plateaus at $0.2730$ ($1.40 times$ gain, spending $2027$ total warmup and sampling gradients per chain). Meanwhile, `CE-HMC (L-lag)` drops from $1.5320$ to $0.1664$ ($9.21 times$ gain), overtaking both biased parallel baselines. On `Bodyfat Gamma GLM (d=15)`, `CE-HMC (L-lag)` achieves a $10.16 times$ reduction ($3.9554 -> 0.3894$) while uncorrected short-chain HMC stalls at $4.9470$ ($1.03 times$ gain). At $R = 512$ on Bodyfat, `CE-HMC (L=1)` exhibits higher per-replicate variance (gaining $6.71 times$, ending at $3.1653$) and `CE-HMC (L-lag)` ($0.3894$) has not yet crossed short-chain NUTS's lower bias plateau ($0.0945$, $1.76 times$ gain, $499$ gradients/rep), underscoring that unbiasedness wins in the large-$R$ parallel regime once $R$ is large enough to beat a biased method's residual bias.

= Honest Failure Modes and Limitations

Coalescence engineering does not solve every posterior geometry, and exact unbiasedness does not protect against heavy meeting-time tails. Two limitations stand out in our experiments:

+ *Higher-order nonlinear manifolds.* While `QTM-CE-HMC` solves globally lower-triangular quadratic ridges (`10D Rosenbrock`, Table @tab-qtm: $tau_50 = 22.0$, realized error $0.0268$), non-quadratic residual curvature such as the sinusoidal valley in Table @tab-qtm increases $tau_50$ to $97.5$ and realized error to $0.5047$ ($100%$ met). General non-triangular curved manifolds will require richer frozen normalizing flows.
+ *Separated multimodal posteriors.* Local gradient-based kernels rarely cross deep low-density energy barriers over finite budgets (even though the transition has positive crossing probability). To quantify this limit directly, we sweep a 2D symmetric Gaussian mixture $1 / 2 cal(N)(-delta bold(1), I_2) + 1 / 2 cal(N)(+delta bold(1), I_2)$ for $delta in [1.0, 3.5]$ using an overdispersed symmetric initial law $pi_0 = cal(N)(0, (delta^2 + 1) I_2)$ ($R = 48$ pairs, cap $C = 2000$). We assign each initial state $x_0, y_0$ to its nearest component center by the exact Voronoi boundary $"sign"(x_1 + x_2)$.

#figure(
  image("../results/figures/fig_multimodal_failure.svg", width: 92%),
  caption: [Rapid coalescence deterioration on a 2D symmetric Gaussian mixture as mode separation increases ($R = 48$ pairs, cap $C = 2000$). At $delta = 3.5$ (distance $9.90$), all $28 / 28$ same-mode pairs meet (median $6.0$) whereas only $1 / 20$ opposite-mode pairs meets (at step $7$), leaving $tau_90 > 2000$ despite an aggregate median of $8.0$.],
) <fig-multi>

#figure(
  include "../results/tables/tab_multimodal_failure.typ",
  caption: [Meeting-time quantiles, capped mean $EE[min(tau, 2000)]$, and Voronoi initial-mode subgroup coalescence counts on the 2D bimodal Gaussian mixture ($R = 48$ pairs, cap $C = 2000$).],
) <tab-multi>

As shown in Figure @fig-multi and Table @tab-multi, $tau_90$ rises sharply from $10.5$ at $delta = 1.0$ to $1557.8$ at $delta = 2.5$ and exceeds the $2000$-step cap for $delta >= 3.0$. At $delta = 3.5$, the meeting-time distribution splits sharply by initial mode assignment: all $28 / 28$ same-mode pairs coalesce rapidly with subgroup median $6.0$, whereas only $1 / 20$ opposite-mode pairs coalesces before the cap (at step $7$), giving $29 / 48$ ($60.4%$) overall coalescence, an aggregate median of $8.0$, and a capped mean $EE[min(tau, 2000)] = 795.1$. This illustrates a critical practical diagnostic: *small aggregate median $tau_50$ never guarantees fast global mixing on multimodal targets*; practitioners must inspect upper quantiles ($tau_90, tau_99$) and ensure $pi_0$ is overdispersed.

Even when the observed coalescence rate is near $100%$ and median meeting time is small, one or two heavy-tailed straggler pairs can still dominate the Glynn-Rhee telescoping correction and inflate posterior moment estimates. Practitioners should therefore jointly inspect upper meeting-time quantiles (`p95_tau`, `max_tau`), coordinatewise replicate MCSE, and single-replicate leverage $max_(r, j) |H_(r, j) - overline(H)_j| / (R dot "MCSE"_j)$ (flagging dominance above $0.5$) alongside `met_rate` and `median_tau`, and use overdispersed initial scales (e.g., `init_scale_factor = 1.0`) when screening potentially multimodal targets.

= Conclusion

Coalescence engineering turns unbiased coupled HMC into a practical parallel estimator for anisotropic, curved, and real-world hierarchical Bayesian posteriors. By combining a two-stage frozen pilot (which preserves exact unbiasedness with zero pilot-variance floor under Theorem 1's regularity conditions), an ordering-agnostic frozen lower-triangular quadratic transport map (`QTM-CE-HMC`) with constant Jacobian determinant, a three-regime whitened mixture of synchronous HMC and exact zero-tolerance two-scale reflection-maximal MALA, and a streaming $L$-lag Glynn-Rhee estimator with optional frozen Stein control variates, our framework achieves $100%$ coalescence and one- to two-order-of-magnitude reductions in meeting times across ill-conditioned Gaussians, curved valleys, `posteriordb` models, the $d = 15$ Bodyfat Gamma GLM, and the $d = 47$ nested hierarchical Linespots Beta GLMM, while tracking $O(1 / sqrt(R))$ scaling past the bias plateau of short parallel chains. Extending coalescence engineering with tempered couplings for separated multimodal posteriors remains a natural next step.

= AI Assistance Disclosure

Portions of the JAX implementation, experimental harness, R visualization scripts, and manuscript drafting were assisted by Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs, statistical verification tests, empirical results, and final claims were verified by the author.
