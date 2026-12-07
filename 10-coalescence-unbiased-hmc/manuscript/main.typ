#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Averaging many independent short Markov chains reduces variance as $O(1 / R)$ but leaves finite-time initialization bias unchanged. Unbiased Markov chain Monte Carlo (MCMC) via coupled chains and the Glynn-Rhee telescoping estimator removes burn-in bias, yet coupled Hamiltonian Monte Carlo (HMC) can suffer from slow meeting times and high variance on anisotropic or curved posteriors. We implement and evaluate a preconditioned coupled HMC sampler (`CE-HMC`) in JAX. The method combines a frozen Phase-1 pilot (fitting a shrunk Cholesky preconditioner via NUTS or an L-BFGS/Laplace approximation and calibrating step sizes in whitened coordinates), an optional frozen lower-triangular quadratic transport map (`QTM-CE-HMC`) with constant Jacobian determinant for curved valleys, a mixture of synchronously coupled preconditioned HMC and two-scale reflection-maximal preconditioned MALA, and a streaming $L$-lag Glynn-Rhee estimator in $O(d + p)$ per-pair carry memory with optional frozen Stein control variates. Sharing one frozen pilot across $R$ parallel pairs preserves unbiasedness with zero between-pilot variance floor under standard coupling and moment conditions. Across nine synthetic, `posteriordb`, and real-world targets up to $d = 47$ at $R = 64$ pairs and $s_0 = 0.20$, `CE-HMC` reaches $100%$ coalescence on eight targets (and on 10D Rosenbrock with `QTM-CE-HMC`). Because the main table confounds preconditioning and $s_0 = 0.20$ with the coupling kernel, an unconfounded verification at overdispersed $s_0 = 1.0$ comparing `CE-HMC` against fair preconditioned `HJ19` (sharing the exact same frozen Cholesky pilot and matched $(k, m)$) isolates the true gain of two-scale reflection-maximal MALA: $1.25 times$ to $1.65 times$ lower $tau_50$, $1.54 times$ to $1.84 times$ lower $tau_90$, and $1.65 times$ to $5.62 times$ lower variance-cost product on 20D/50D ill-conditioned Gaussians and 10D Student-$t$ (with comparable variance-cost on 10D Eight Schools). Replacing the sequential 4-chain NUTS pilot with an L-BFGS/Laplace pilot on the 50D Gaussian ($s_0 = 1.0$) cuts pilot cost from $81.2%$ ($161{,}198$ gradients) to $3.9%$ ($713$ gradients, $226 times$ fewer) while reducing $tau_50$ from $95.0$ to $20.0$. We also document remaining limits: lag $L = 10$ increases variance on Linespots CP, affine `CE-HMC` underperforms isotropic coupling on Rosenbrock, and local coupled kernels fail across separated multimodal barriers.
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

Running hundreds or thousands of Markov chains in parallel suits vectorized hardware, whereas running one chain sequentially for $10^5$ iterations is slow in wall-clock time @bradbury2018jax @cabezas2024blackjax. Parallel HMC methods such as ChEES-HMC @hoffman2021adaptive, MEADS @hoffman2022tuning, and Nested $hat(R)$ @margossian2025nested improve throughput in the many-short-chains regime, but remain asymptotically biased for any fixed chain length. When $R$ independent short chains are averaged, variance shrinks as $O(1 / R)$ while initialization bias stays constant, so root-mean-squared error (RMSE) hits a flat plateau.

Unbiased MCMC via couplings and the Glynn-Rhee telescoping estimator @glynn2014exact @jacob2020unbiased removes this bias plateau. By simulating coupled pairs $(X_t, Y_(t-L))$ with identical marginals that meet at a finite random time $tau^((L)) = inf {t >= L : X_t = Y_(t-L)}$ and remain identical thereafter, one obtains an unbiased estimator $H_(k:m)^((L))$ whose $R$-replicate average converges at rate $O(1 \/ sqrt(R))$ as $R$ grows.

In practice, theoretical couplings can mix or coalesce slowly on realistic posteriors. Heng and Jacob @heng2019unbiased paired synchronously coupled HMC with a maximal-coupled random-walk Metropolis (RWMH) kernel. Isotropic RWMH coalescence degrades rapidly with dimension $d$ and posterior anisotropy: small steps give tiny meeting probabilities, while large steps give vanishing Metropolis-Hastings acceptance. Two-scale couplings @bourabee2020coupling @bourabee2021twoscale @bourabee2023mixing and maximal Metropolis-Hastings couplings @wang2021maximal established sharper contraction tools, and multinomial HMC couplings @xu2021couplings improved performance on log-concave targets, yet anisotropic and curved Bayesian posteriors still produce heavy-tailed meeting times that inflate Glynn-Rhee variance and vectorized straggler cost. Transport-map preconditioning for MCMC @parno2018transport @hoffman2019neutra flattens curved geometry, though standard adaptive variants break the fixed-kernel assumption needed for simple unbiasedness.

We implement and study a preconditioned coupled HMC pipeline (`CE-HMC`) in JAX designed to compress meeting times while preserving unbiasedness under standard regularity conditions. We split execution into a short Phase-1 adaptive pilot (using BlackJAX window-adapted NUTS @hoffman2014nuts) that fits a shrunk Cholesky preconditioner $S = "chol"(Sigma_0)$ and calibrates whitened step sizes, followed by a frozen Phase-2 coupled rollout. Proposition 1 notes that under the conditional convergence, $(2 + eta)$-moment, geometric meeting-tail, and unconditional second-moment assumptions of @jacob2020unbiased (relaxed to polynomial tails in @middleton2020unbiased), sharing one frozen pilot across $R$ parallel pairs preserves unbiasedness with zero between-pilot variance floor. For curved valleys where affine whitening fails, we fit a frozen lower-triangular quadratic transport map (`QTM-CE-HMC`) from pilot draws; its constant Jacobian determinant avoids extra Jacobian-gradient cost and preserves unbiasedness whenever the pullback kernel satisfies Proposition 1's assumptions.

In Phase 2, we pair synchronously coupled preconditioned HMC with two-scale reflection-maximal preconditioned MALA at whitened step scales $(sigma_"small", sigma_"big")$, using zero-tolerance whitened overlap ratios, scale-invariant unit reflection directions, and common Metropolis-Hastings uniforms (Proposition 2; we call this a contractive mixture kernel descriptively, without proving a formal contraction rate). Using lagged multiplicity counting @biswas2019estimating @jacob2020unbiased, Remark 1 gives a closed-form integer weight that accumulates $p$-dimensional functionals in $O(d + p)$ per-pair carry memory inside `jax.vmap`. An uncapped mode runs until coalescence and window completion, while budgeted benchmarking flags censored quantiles and cap-truncated comparators. Optional frozen Langevin-Stein control variates @craiu2022double reuse Phase-2 gradients at zero extra rollout cost.

We verify twelve consistency and invariance tests in `float64` (`test_unbiased_hmc.py`) and benchmark on CPU against an unpreconditioned, fixed-trajectory Heng and Jacob @heng2019unbiased baseline, isotropic coupled HMC (`Iso-CHMC`), and biased parallel short chains across nine synthetic, `posteriordb` @magnusson2025posteriordb, and real-world targets up to $d = 47$. We report paired identical-path Stein variance reductions and document where the method fails or loses, including sequential pilot dominance in 50D, increased variance with $L = 10$ on Linespots CP, affine `CE-HMC` degradation on Rosenbrock, and rapid coalescence loss on separated multimodal mixtures.

= Method and Theoretical Guarantees

Let $pi$ be a target probability density on $RR^d$ with differentiable log-density $log pi(x)$, and let $h : RR^d -> RR^p$ be an integrable test function whose expectation $pi(h) = EE_pi [h(X)]$ we wish to estimate.

== Frozen Pilot-Conditioned Whitening

Unpreconditioned coupled HMC contracts slowly along stiff directions of an anisotropic posterior with condition number $kappa(Sigma) >> 1$. Adapting a preconditioner during the coupled phase violates the Markov property and breaks unbiasedness. We therefore split execution into two isolated phases.

In Phase 1 (the frozen pilot), using a dedicated PRNG key generating $sigma$-algebra $cal(F)_"pilot"$, we run four short adaptive chains (Stage 1a: BlackJAX window-adapted NUTS for preconditioned pilots; 120 iterations of 4-step isotropic adaptive HMC from $cal(N)(0, 0.25^2 I_d)$ for unpreconditioned baselines) to estimate an empirical mean $mu_0$ and shrunk covariance $Sigma_0 = (1 - lambda) hat(Sigma) + lambda "diag"(hat(Sigma)) + epsilon_"jit" I_d$ (with shrinkage $lambda = 0.15$ and jitter $epsilon_"jit" = 10^(-6)$) with Cholesky factor $S = "chol"(Sigma_0)$ and inverse $S^(-1)$. We then run 40 Robbins-Monro calibration steps (Stage 1b) on the $S$-whitened HMC kernel to tune $epsilon_"HMC"$ to a target acceptance rate of $0.75$, clipping $epsilon_"HMC" in [10^(-4), 0.80]$, $sigma_"small" = "clip"(0.95 epsilon_"HMC", 10^(-4), 0.70)$, and $sigma_"big" = "clip"(2.40 epsilon_"HMC", 3 times 10^(-4), 1.80)$. All pilot parameters $theta_"pilot" = (mu_0, S, S^(-1), epsilon_"HMC", sigma_"small", sigma_"big")$ are frozen before Phase 2 starts.

In Phase 2 (the parallel coupled rollout), conditioned on $theta_"pilot"$, we launch $R$ conditionally independent coupled pairs via `jax.vmap`, each initialized with $X_0^((r)), Y_0^((r)) ~^(text("i.i.d.")) pi_0^"valid"$, where $pi_0^"valid"$ is the Gaussian law $cal(N)(mu_0, s_0^2 S S^top)$ conditioned (via rejection sampling) on finite log-density and finite score. In the main benchmark (Section 4), preconditioned methods use $s_0 = 0.20$ (`init_scale_factor = 0.20`, starting chains within a fifth of a posterior standard deviation of $mu_0$), whereas unpreconditioned baselines start from $cal(N)(mu_"iso", 0.04 I_d)$ around their isotropic pilot mean. Using a common valid initial law prevents any chain from starting at $-infinity$ log-density and stalling on invalid acceptance ratios.

#proposition(title: "Pilot-Conditioned Unbiasedness and Variance Decomposition")[
  Let $cal(F)_"pilot"$ be the $sigma$-algebra generated by Phase 1, and fix lag $L >= 1$, window $0 <= k <= m$, and test function $h : RR^d -> RR^p$. Assume that almost surely given $cal(F)_"pilot"$:
  (i) the frozen coupled kernel $overline(P)_(theta_"pilot")$ has $pi$-invariant marginals $P_(theta_"pilot")$ with marginal expectation convergence $EE[h(X_t) | cal(F)_"pilot"] -> pi(h)$ as $t -> infinity$;
  (ii) there exist $eta > 0$ and an $cal(F)_"pilot"$-measurable finite random variable $D < infinity$ such that $sup_(t >= 0) EE[norm(h(X_t))^(2 + eta) | cal(F)_"pilot"] <= D$;
  (iii) the coupling is faithful ($X_t = Y_(t-L)$ for all $t >= tau^((L))$) and has a geometric conditional meeting tail $PP(tau^((L)) > t | cal(F)_"pilot") <= C_0 delta^t$ for all $t >= 0$ with $cal(F)_"pilot"$-measurable $C_0 < infinity$ and $delta in (0, 1)$; and
  (iv) unconditionally across pilots, $EE[norm(H_(k:m)^((L), (1)))^2] < infinity$.
  Then for any $R >= 1$ conditionally independent uncapped pairs sharing the same frozen pilot $theta_"pilot"$, the pooled estimator $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$ satisfies
  $
    EE[overline(H)_R] = pi(h)
    quad "and" quad
    "Var"(overline(H)_R) = 1 / R EE["Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")] < infinity.
  $
]

#proof[
  This is a direct corollary of @jacob2020unbiased via the tower property and the law of total variance. Conditioned on $cal(F)_"pilot"$, the initial law $pi_0^"valid"$ and transition kernel $overline(P)_(theta_"pilot")$ are deterministic and non-adaptive. Under assumptions (i)--(iii), the $L$-lag Glynn-Rhee telescoping theorem @glynn2014exact @biswas2019estimating @jacob2020unbiased gives $H_(k:m)^((L), (r)) in L^2(PP(dot | cal(F)_"pilot"))$ with $EE[H_(k:m)^((L), (r)) | cal(F)_"pilot"] = pi(h)$ almost surely, hence $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ almost surely and $EE[overline(H)_R] = pi(h)$ unconditionally. Assumption (iv) permits the law of total variance:
  $
    "Var"(overline(H)_R)
    = EE["Var"(overline(H)_R | cal(F)_"pilot")] + "Var"(EE[overline(H)_R | cal(F)_"pilot"]).
  $
  Because $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ is constant, the second term is zero. Conditional independence of the $R$ pairs given $cal(F)_"pilot"$ gives $"Var"(overline(H)_R | cal(F)_"pilot") = R^(-1) "Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")$.
]

Proposition 1 shows that sharing one frozen pilot across $R$ uncapped pairs introduces no between-pilot variance floor, provided unconditional second moments across pilots remain finite. Several caveats apply. First, Proposition 1 does not bound the realized conditional variance of the single pilot a practitioner observes, which can be large if that pilot is poor. Second, the geometric meeting-tail condition (iii) is unverified on non-log-concave hierarchical targets and very likely fails on polynomial-tailed targets such as Student-$t$ ($nu = 5, 6$), where @middleton2020unbiased relax the assumption to polynomial tails. Third, unbiasedness is conditional on never re-tuning the pilot, $s_0$, or truncation cap after observing Phase-2 meeting times; the kernel hyperparameters ($0.95$, $2.40$, $p_"big" = 0.35$, $c_"drift" = 1.5$, QTM thresholds $0.05$ and $0.04$, $s_0 = 0.20$) were fixed across benchmarks, making benchmark performance in-sample for `CE-HMC` and out-of-sample for baselines.

== Frozen Phase-1 Triangular Quadratic Transport Map (`QTM-CE-HMC`)

Global affine whitening $x = mu_0 + S u$ cannot flatten curved nonlinear valleys such as Rosenbrock ridges $x_(2i+1) approx x_(2i)^2$, where local curvature varies across the support. Following transport-map MCMC preconditioning @parno2018transport @hoffman2019neutra, we fit a closed-form lower-triangular quadratic transport map $x = Phi(u)$ (`QTM-CE-HMC`) solely from Phase-1 pilot draws $X_"pilot" in RR^(N times d)$ in three steps.

First, we estimate a variable ordering empirically. For every pair $(j, k)$, we compute pairwise asymmetric quadratic predictability $Delta R^2_(j -> k) = R^2_"quad"(k <- j) - R^2_"quad"(j <- k)$ from pilot draws, accumulate differences exceeding $0.05$ into a per-variable out-score, and sort descending (rounding scores to four decimals and breaking ties by input index) to obtain permutation $sigma_"perm"$. Because ties break by input index, strict equivariance under tied columns is not claimed.

Second, in permuted coordinates $y = x_(sigma_"perm")$, we fit sequential gated quadratic regressions for $j = 0, dots, d - 1$:
$
  y_j = b_j + a_j u_j + sum_(k < j) c_(j k) u_k + sum_(k < j) q_(j k) u_k^2, quad a_j > 0,
$
using ridge penalties $10^(-2)$ on linear terms and $10^(-1)$ on quadratic terms, and activating $q_(j k)$ only when quadratic $R^2$ exceeds linear $R^2$ by at least $0.04$. Inversion $u = Phi^(-1)(x)$ follows by $O(d^2)$ forward substitution.

Third, up to permutation $sigma_"perm"$, the Jacobian $J_Phi(u)$ is lower-triangular with constant positive diagonal $a_j$, so $log |det J_Phi(u)| = sum_(j=1)^d log a_j$ is constant with no extra Jacobian-gradient cost. Running uncapped `CE-HMC` in $u$-space on the pullback density $log tilde(pi)(u) = log pi(Phi(u)) + sum_j log a_j$ and evaluating $h(Phi(u))$ in $x$-space preserves unbiasedness provided the pullback kernel and pushforward functional satisfy Proposition 1's assumptions (note that pulling a Gaussian-tailed density back through a quadratic map can produce quartic-exponent tails where fixed-step HMC stability and geometric ergodicity are not assured).

== Optional Frozen Langevin-Stein Control Variates

Because Phase 2 evaluates $g(x) = nabla log pi(x)$ at every accepted state, we can optionally wrap the test function with a frozen Phase-1 degree-1 Langevin-Stein control variate $tilde(h)(x, g) = h(x) - C_"cv" g(x)$, where $C_"cv" in RR^(p times d)$ is fit by ridge regression on Phase-1 pilot draws (with ridge penalty $0.25$, costing $N_"pilot"$ pilot gradient evaluations included in pilot totals) and frozen before Phase 2. Conditional on frozen $C_"cv"$, if $nabla log pi$ is $pi$-integrable with vanishing boundary flux ($EE_pi [nabla log pi(X)] = 0$), then $EE_pi [tilde(h)(X, g(X))] = pi(h)$ at zero extra Phase-2 rollout gradient evaluations. For degree-2 control variates in $u$-space (fit with ridge penalty $0.10$), appending $1 + u_j partial_j log tilde(pi)(u)$ additionally requires $u_j partial_j log tilde(pi)(u)$ to be $tilde(pi)$-integrable with vanishing boundary flux for $u_j tilde(pi)(u)$, and both degrees require Proposition 1's moment conditions for $tilde(h)$.

== Three-Component Whitened Mixture Kernel

At each coupled step, both chains share a single move selector.

With probability $p_"hmc" = 0.50$, the sampler takes a synchronously coupled preconditioned HMC step. We draw a shared whitened momentum $p_0 ~ cal(N)(0, I_d)$ and a randomized leapfrog step count $T ~ "Unif"{T_0 - 1, T_0, T_0 + 1}$ with $T_0 = 5$ @bourabee2017randomized to avoid periodic resonances on quadratic targets. Both chains integrate via leapfrog with mass matrix $M = (S S^top)^(-1)$, using whitened velocity updates $p <- p + epsilon S^top nabla log pi(q)$ and position updates $q <- q + epsilon S p$, and accept or reject with a common uniform $U ~ "Unif"(0, 1)$. Any trajectory encountering a non-finite log-density or gradient is rejected deterministically by setting its log acceptance ratio to $-infinity$.

With the remaining probability $0.50$, the sampler takes a two-scale reflection-maximal preconditioned MALA step, choosing scale $sigma_"big"$ with probability $p_"big" = 0.35$ and $sigma_"small"$ with probability $1 - p_"big" = 0.65$. For step scale $sigma in {sigma_"big", sigma_"small"}$, define the clipped whitened drift
$
  d_sigma(x) = "clip"(1 / 2 sigma^2 S^top nabla log pi(x), -c_"drift" sigma, c_"drift" sigma),
$
where $c_"drift" = 1.5$ prevents drift explosion in steep tails while remaining a deterministic function of $x$. The marginal proposal is $X' = x + S(d_sigma(x) + sigma Z)$ with $Z ~ cal(N)(0, I_d)$, which has proposal density $q_sigma(x' | x) prop exp(-1 / 2 norm((S^(-1)(x' - x) - d_sigma(x)) / sigma)_2^2)$. Because both $X'$ and $Y'$ share covariance $sigma^2 S S^top$, mapping by $(sigma S)^(-1)$ reduces maximal reflection coupling @eberle2016reflection @wang2021maximal to isotropic Gaussians separated by the whitened mean gap
$
  beta = (S^(-1)(x - y) + d_sigma(x) - d_sigma(y)) / sigma.
$
We draw $Z ~ cal(N)(0, I_d)$ and $W ~ "Unif"(0, 1)$. We special-case only an exact zero gap ($beta = 0$). For every nonzero $beta$, we compute the log overlap ratio $-Z^top beta - 1 / 2 norm(beta)_2^2$; if $log W < -Z^top beta - 1 / 2 norm(beta)_2^2$, we couple proposals ($Y' = X'$); otherwise we reflect $Z_"ref" = Z - 2 (e^top Z) e$ using the scale-invariant unit direction $e = (beta / norm(beta)_infinity) / norm(beta / norm(beta)_infinity)_2$ (with no positive denominator floor) and set $Y' = y + S(d_sigma(y) + sigma Z_"ref")$. Both proposals are accepted or rejected with a common uniform $U ~ "Unif"(0, 1)$ using the Metropolis-Hastings ratio with $q_sigma$.

#proposition(title: "Marginal Faithfulness of the Mixture Kernel")[
  For any fixed nonsingular $S in RR^(d times d)$, step sizes $(epsilon_"HMC", sigma_"small", sigma_"big") > 0$, drift cap $c_"drift" > 0$, and mixture weights, the coupled kernel $overline(P)$ satisfies $overline(P)((x, y), A times RR^d) = P(x, A)$ and $overline(P)((x, y), RR^d times B) = P(y, B)$ for all measurable $A, B subset RR^d$, where $P$ is $pi$-invariant. Moreover, if $x = y$, then $overline(P)((x, x), {(u, v) : u = v}) = 1$.
]

#proof[
  In the HMC component, leapfrog integration with mass matrix $(S S^top)^(-1)$ is volume-preserving and reversible for each fixed $T$, and sharing $(p_0, T, U)$ leaves each marginal identical to standard randomized preconditioned HMC, which is $pi$-invariant @neal2011mcmc @bourabee2017randomized. In both MALA components, $d_sigma(x)$ is a deterministic function of $x$ used symmetrically in $q_sigma(x' | x)$ and $q_sigma(x | x')$, so the Metropolis-Hastings step is $pi$-reversible regardless of clipping. In whitened coordinates, the zero-tolerance reflection-maximal coupling of $cal(N)(mu_x, I_d)$ and $cal(N)(mu_y, I_d)$ with $mu_x - mu_y = beta$ preserves both Gaussian marginals for every $beta in RR^d$ @wang2021maximal, and sharing $U$ preserves both Metropolis-Hastings marginals. Finally, when $x = y$, both chains share $(p_0, T, U)$ in HMC and have $beta = 0$ (coupling $Y' = X'$ with the same acceptance ratio) in MALA, so $X_(t+1) = Y_(t+1-L)$ deterministically.
]

== Streaming $L$-Lag Glynn-Rhee Estimator

For lag $L >= 1$ and averaging window $0 <= k <= m$, the $L$-lag Glynn-Rhee estimator @biswas2019estimating averages the single-time telescoping sums over $s in {k, dots, m}$:
$
  H_(k:m)^((L))(X, Y)
  = 1 / (m - k + 1) sum_(s=k)^m h(X_s)
  + 1 / (m - k + 1) sum_(s=k)^m sum_(j=1)^(floor((tau^((L)) - 1 - s) / L)) (h(X_(s + j L)) - h(Y_(s + (j - 1) L))).
$
Storing full trajectories $(X_t, Y_(t-L))$ inside `jax.vmap` requires allocating fixed-size buffers. Regrouping terms by time index $t = s + j L$ (following the lagged multiplicity formulation of @biswas2019estimating and @jacob2020unbiased) eliminates trajectory storage.

*Remark 1 (Streaming Multiplicity Weights).* For any integer $L >= 1$ and $0 <= k <= m$, the bias-correction sum in $H_(k:m)^((L))$ equals
$
  sum_(t = k + L)^(tau^((L)) - 1) (c_(k,m,L)(t)) / (m - k + 1) (h(X_t) - h(Y_(t - L))),
$
where the integer multiplicity $c_(k,m,L)(t)$ is $max(0, floor((t - k) / L) - max(1, ceil((t - m) / L)) + 1)$, which simplifies for $L = 1$ and $t >= k + 1$ to $c_(k,m,1)(t) / (m - k + 1) = min(1, (t - k) / (m - k + 1))$. Indeed, $(s, j)$ with $s in {k, dots, m}$ and $j >= 1$ satisfies $s + j L = t$ if and only if $max(1, ceil((t - m) / L)) <= j <= floor((t - k) / L)$, and counting integers in this interval gives $c_(k,m,L)(t)$.

Remark 1 lets us accumulate $H_(k:m)^((L))$ for a $p$-vector functional in $O(d + p)$ per-pair streaming carry memory inside `jax.lax.while_loop` (while shared dense Cholesky or QTM factors use $O(d^2)$ memory and shared Stein matrices $O(p d)$ across all $R$ pairs). In uncapped mode, the loop continues the same pair, accumulators, and PRNG stream until both coalescence ($"met" = "True"$) and window completion ($t > m$), yielding an untruncated estimator. In budgeted timing mode with safety cap $tau_"max"$, pairs reaching $t = tau_"max"$ halt and emit $"met" = "False"$; any summary containing unfinished pairs is a cap-truncated partial correction with restricted cost, not an untruncated unbiased estimate. Algorithm 1 summarizes the uncapped procedure.

#algorithm(title: "Preconditioned Unbiased Parallel HMC (CE-HMC)")[
  *Input:* Target log-density $log pi$, dimension $d$, replicates $R$, window $(k, m)$, lag $L >= 1$. \
  *Phase 1 (Frozen Pilot):* \
  1. Run 4 short adaptive chains; pool post-burn draws to compute $mu_0$, shrunk covariance $Sigma_0$, $S = "chol"(Sigma_0)$, and $S^(-1)$. \
  2. Run 40 Robbins-Monro calibration steps on $S$-whitened HMC to set clipped $epsilon_"HMC"$, $sigma_"small"$, and $sigma_"big"$. Freeze $theta_"pilot"$. \
  *Phase 2 (Vectorized Parallel Pairs via `jax.vmap` over $r = 1, dots, R$):* \
  3. Draw $X_0, Y_0 ~^(text("i.i.d.")) pi_0^"valid"$ (Gaussian conditioned on finite log-density and finite score). Initialize accumulators $A = 0, B = 0$. \
  4. For $t = 0, dots, L - 1$: if $k <= t <= m$, set $A <- A + h(X_t) / (m - k + 1)$; then advance $X_t -> X_(t+1)$ under marginal kernel $P_(theta_"pilot")$. \
  5. Set $t <- L$, $"met" <- II[X_L = Y_0]$. While $(not "met") or (t <= m)$: \
  #h(1.2em) (a) If $k <= t <= m$, set $A <- A + h(X_t) / (m - k + 1)$. \
  #h(1.2em) (b) If $(not "met") and (t >= k + L)$, compute $c_(k,m,L)(t)$ (Remark 1) and set $B <- B + (c_(k,m,L)(t) / (m - k + 1)) (h(X_t) - h(Y_(t-L)))$. \
  #h(1.2em) (c) If $(not "met") or (t < m)$: if $"met"$, advance $X_t -> X_(t+1)$ via $P_(theta_"pilot")$ and set $Y_(t+1-L) <- X_(t+1)$; else advance $(X_t, Y_(t-L))$ via $overline(P)_(theta_"pilot")$ and update $"met" <- II[X_(t+1) = Y_(t+1-L)]$. \
  #h(1.2em) (d) Increment $t <- t + 1$. \
  6. Return $H_(k:m)^((L), (r)) = A + B$ and $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$.
]

= Verification Tests

Before benchmarking performance, we run a twelve-test verification suite (`test_unbiased_hmc.py`) in `float64`, executing all unbiasedness checks in uncapped mode (`safety_cap = None`). The $R = 256$ bias checks assert $max |z| < 3.5$, which detects gross bias rather than proving zero bias at arbitrary precision.

Across seven edge-case configurations $(L, k, m) in {(1,0,5), (1,3,12), (3,0,5), (3,2,10), (3,6,15), (7,2,5), (7,5,20)}$, the streaming $L$-lag estimator matches a brute-force trajectory double sum to $< 10^(-12)$. For zero-tolerance reflection-maximal coupling on a flat-interior 1D target, equality $x = y$ stays identical across random keys; at gap $10^(-3)$, `step_coupled` takes the reflected branch and matches $y - z$ to $< 10^(-14)$; and the reflection helper reflects (instead of forcing coincidence) at $norm(beta)_2 = 5 times 10^(-13)$ with overlap uniform $1 - 10^(-13)$, while keeping a unit-norm reflection direction at $norm(beta)_2 = 5 times 10^(-200)$. On a half-space truncated 2D normal ($x_1 > 0$, where $50%$ of raw Gaussian draws have $-infinity$ log-density), rejection-sampled initialization gives $100%$ uncapped coalescence ($tau_50 = 7.0$, $max |z| = 1.11$) with no stuck trajectories; the suite also tests rare initialization and the single-replicate leverage diagnostic. Starting $N = 4096$ parallel pairs at stationarity on a rotated 6D Gaussian ($kappa = 50$) with an imperfect preconditioner and running 8 coupled steps shows no detectable bias in mean or variance ($max_j |z_("mean", j)| = 0.62$).

On uncapped $R = 256$ runs, a rotated 10D Gaussian ($kappa = 10^3$) passes all-coordinate checks for $EE[X]$ and $EE[X^2]$ at $L = 1$ ($tau_50 = 8.0$, $max |z_"mean"| = 2.07$, $max |z_"sq"| = 1.07$) and $L = 5$ ($tau_50 = 14.0$, $max |z_"mean"| = 2.20$, $max |z_"sq"| = 1.48$). Shifting $mu_0$ by $+4$ posterior standard deviations on a 6D Gaussian ($kappa = 25$) with $k = 5, m = 25, L = 4$ gives $tau_50 = 10.0$ with $max |z_"mean"| = 0.95$. On a 6D anisotropic Student-$t$ ($nu = 6$) with $L = 5$ (outside Proposition 1's geometric-tail assumption), chains meet in $tau_50 = 12.0$ steps with $max |z_"mean"| = 1.23$.

On randomly permuted 10D Rosenbrock draws (`[1,9,0,6,8,3,5,2,7,4]`), the QTM fitter recovers all $5\/5$ parent-before-child orderings, satisfies round-trip inversion $max |Phi(Phi^(-1)(X)) - X| = 3.55 times 10^(-15)$, and matches forward-mode autodiff $log |det J_Phi(u)|$ to $0.00$. On 10D Rosenbrock with $R = 256$ and $L = 10$, both the fitted map ($tau_50 = 31.5$, $max |z| = 2.52$) and a perturbed map (shrinking off-diagonal linear and quadratic coefficients by $15%$, scaling diagonals $a_j$ by $1 + 0.10 sin(j + 1)$, and shifting intercepts $b_j$ by $+0.2$; $tau_50 = 37.0$, $max |z| = 0.97$) reach $100%$ uncapped coalescence. On the rotated 10D Gaussian ($kappa = 10^3, L = 5, R = 256$), both the fitted degree-1 Stein matrix $C_"cv"$ ($tau_50 = 13.0$, $max |z| = 1.43$) and $0.7 C_"cv"$ ($tau_50 = 14.0$, $max |z| = 2.09$) reach $100%$ coalescence.

= Experimental Evaluation

We evaluate six coupled HMC configurations in JAX (`float64`) on CPU: (1) `CE-HMC (L=1)`, our preconditioned kernel with lag $L = 1$; (2) `CE-HMC (L-lag)`, the same kernel with $L = 10$; (3) `QTM-CE-HMC` on curved-valley targets; (4) `CE-HMC (L-lag) + Stein CV` (degree-1 control variate on the same frozen pilot and Phase-2 rollout paths as `CE-HMC (L-lag)`) on the $d = 47$ hierarchical GLMMs; (5) `Iso-CHMC`, using an isotropic adaptive HMC pilot ($S = I_d$) with two-scale reflection-maximal MALA; and (6) `HJ19 (HMC+RWMH)`, our fixed-budget baseline inspired by @heng2019unbiased pairing isotropic synchronous HMC ($p_"hmc" = 0.50, T_0 = 5$) with two-scale maximal-coupled RWMH (scales $0.95 epsilon, 2.40 epsilon$) under the same weak isotropic pilot (1,686 to 2,326 gradients). Note two limitations of this comparator: first, @heng2019unbiased tune trajectory length per target and use a small RWMH mixture weight and tiny proposal scale, and nothing forbids equipping their kernel with the same Cholesky preconditioner and NUTS pilot; second, we do not run the multinomial HMC coupling of @xu2021couplings. Comparing `CE-HMC` against `Iso-CHMC` therefore evaluates the full preconditioned NUTS-pilot pipeline (whitening, initial mean, 13 to 77 times larger pilot budget, and step calibration) together, whereas `Iso-CHMC` versus `HJ19` isolates MALA over RWMH under the isotropic pilot.

All main-benchmark runs use $R = 64$ pairs per method from a single frozen pilot seed and single rollout seed per row (so Table 1 and Table 2 do not report between-pilot or within-pilot uncertainty intervals), in budgeted timing mode with cap $tau_"max" = 1000$ ($tau_"max" = 800$ in 50D). Estimator windows are $(k, m) = (20, 80)$ on all targets except 10D Rosenbrock, which uses $(25, 100)$. Setting $k = 20$ suits `CE-HMC` ($tau_90 = 13$ to $106$) but sits far below the baselines' meeting times ($tau_50 = 29$ to $> 1000$), inflating baseline bias-correction variance (e.g., per-replicate variance $513$ for `HJ19` on Eight Schools and $928$ on Linespots CP). Unbiasedness under Proposition 1 applies only to the uncapped algorithm. Budgeted rows reaching $100%$ coalescence have no observed truncation in the batch; whenever $"Met" < 100%$, tables mark unidentifiable quantiles (`>C`), censored-interpolation lower bounds (`>=val`), and cap-truncated partial errors and restricted costs (`†`). Note that the `Std. Err.` column in @tab-main and @tab-qtm reports single-batch standardized RMSE against the reference, not a standard error; we also report the standard figure of merit `var_cost` (per-replicate standardized variance times mean gradient cost) from the benchmark CSV for uncapped comparisons. Gradient counts measure logical per-pair evaluations (under `jax.vmap` with `jax.lax.cond`, hardware execution runs until the slowest straggler finishes, which is $1.2 times$ to $4.2 times$ the mean per-pair cost across `CE-HMC` rows).

== Benchmark Suite and Real-World Case Studies

Our main suite spans nine targets: rotated ill-conditioned 20D and 50D Gaussians ($kappa = 10^4$), a 10D coupled Rosenbrock banana valley (five independent pairs $x_(2i) ~ cal(N)(1, 1)$, $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2, 0.25^2)$ with analytic means), a rotated anisotropic 10D Student-$t$ ($nu = 5, kappa = 50$), two `posteriordb` @magnusson2025posteriordb posteriors (`eight_schools_noncentered` at $d = 10$ and `blr` at $d = 6$), and three real-world Bayesian regression posteriors across two datasets.

The first real-world target is a Bodyfat Gamma(log) GLM ($d = 15$) with $N = 249$ observations (`siri > 1`), $K = 13$ standardized predictors, intercept, and log shape (weakly informative normal priors on regression coefficients and log shape). Reference moments come from 4-chain BlackJAX NUTS ($10^4$ draws, $max hat(R) = 1.0007$, $min "ESS" = 4562$, $0$ divergences; MCSE $approx 0.015$ posterior SDs), with condition number $423.2$.

The remaining two targets are non-centered and centered parameterizations of a Linespots Hierarchical Beta GLMM ($d = 47$), a software engineering bug-prediction benchmark (`full_evaluation.csv`, $N = 480$ observations with `FixCount > 0`, 32 projects nested in 8 languages, 2 algorithms). Observed `AUROC` values are clipped to $[10^(-5), 1 - 10^(-5)]$ (17 boundary observations), and $mu = "clip"("sigmoid"(eta_"lin"), 10^(-7), 1 - 10^(-7))$ enters $"Beta"(mu phi, (1 - mu) phi)$ with additive project and language random intercepts $eta_"lin" = beta_0 + beta_"alg" "Alg" + beta_"loc" "LOC"_z + beta_"fix" "Fix"_z + u_"proj"["Project"] + u_"lang"["language"]$ (normal priors on fixed effects and log-scale/precision parameters). We evaluate both `NCP` ($kappa = 1107.5$, 4-chain NUTS reference $8000$ draws, $max hat(R) = 1.0016$, $min "ESS" = 2131$, $4$ divergences) and `CP` ($kappa = 698.9$, $max hat(R) = 1.0012$, $min "ESS" = 2096$, $0$ divergences; reference MCSE $approx 0.022$ SDs, near `CE-HMC`'s realized errors of $0.024$ to $0.053$).

#figure(
  image("../results/figures/fig_meeting_ecdf.svg", width: 100%),
  caption: [Right-censored empirical CDFs of meeting times $tau$ across six synthetic and real-world targets ($R = 64$ pairs per kernel, $s_0 = 0.20$ for preconditioned methods). Preconditioning shifts meeting times left on anisotropic and $d = 47$ hierarchical posteriors, while `QTM-CE-HMC` reaches $100%$ coalescence on 10D Rosenbrock.],
) <fig-ecdf>

#figure(
  image("../results/figures/fig_meeting_summary.svg", width: 96%),
  caption: [Median meeting time $tau_50$ (points) and 90th percentile $tau_90$ (upper whiskers, right-censored at cap where $"Met" < 100%$) across all nine benchmark targets on a log scale.],
) <fig-summary>

#figure(
  include "../results/tables/tab_main_benchmark.typ",
  caption: [Multi-target benchmark summary across $R = 64$ pairs per method (single pilot and rollout seed; $(k, m) = (20, 80)$, $(25, 100)$ on Rosenbrock; $s_0 = 0.20$; cap $1000$, $800$ in 50D). `†` marks cap-truncated restricted rollout cost and partial single-batch standardized RMSE (`Std. Err.`); `>C` marks quantiles above cap; `>=val` marks censored lower bounds. `Max |z|` omits reference Monte Carlo uncertainty and cross-coordinate correlation.],
) <tab-main>

In @tab-main, @fig-ecdf, and @fig-summary, preconditioning yields large gains on the real-world $d = 15$ and $d = 47$ posteriors under the $s_0 = 0.20$ start. On Bodyfat Gamma GLM ($d = 15, kappa = 423.2$), `CE-HMC (L=1)` reaches $100%$ coalescence with $tau_50 = 8.5$, $tau_90 = 14.0$, $264$ rollout gradients ($689$ amortized), single-batch RMSE $0.0241$, and `var_cost` $18.4$, whereas budgeted `Iso-CHMC` coalesces in $53.1%$ ($tau_50 = 856.5$) and `HJ19` in $15.6%$ ($tau_50 > 1000$). On Linespots `NCP` ($d = 47, kappa = 1107.5$), `CE-HMC (L=1)` reaches $100%$ coalescence with $tau_50 = 22.5$ ($352$ rollout / $1469$ amortized gradients) vs $466.0$ ($84.4%$ met) for `HJ19` and $278.0$ ($89.1%$ met) for `Iso-CHMC`. On Linespots `CP` ($kappa = 698.9$, where all methods reach $100%$ coalescence), `CE-HMC (L=1)` meets in $tau_50 = 13.0, tau_99 = 34.7$ with $277$ rollout gradients ($935$ amortized), RMSE $0.0531$, and `var_cost` $46.0$, compared with `HJ19`'s $tau_50 = 170.5$, $1249$ rollout gradients, RMSE $3.4395$, and `var_cost` $1{,}155{,}338$ (partly inflated by $k = 20 << 170.5$). On `posteriordb` `blr` ($d = 6$), `CE-HMC (L=1)` meets in $tau_50 = 6.0$ ($258$ rollout / $406$ amortized gradients; `var_cost` $13.7$) while both unpreconditioned baselines stall at $9.4%$ coalescence ($22.2 times$ higher restricted rollout cost for `HJ19`, $21.4 times$ for `Iso-CHMC`); on `eight_schools_noncentered` ($d = 10$, $100%$ met), `CE-HMC (L=1)` gives $tau_50 = 7.0$ and `var_cost` $16.0$ vs `HJ19`'s $tau_50 = 29.0$ and `var_cost` $257{,}549$.

Applying the frozen Phase-1 degree-1 Stein control variate to the same frozen pilot and identical Phase-2 trajectories on Linespots adds zero rollout gradients ($320$ pilot gradients to fit $C_"cv"$). On `NCP`, it reduces per-replicate variance from $1.061$ to $0.690$ (paired ratio $0.651$, bootstrap 95% CI $[0.619, 0.761]$; `var_cost` $410.2 -> 268.7$; RMSE $0.1558 -> 0.1432$). On `CP`, it reduces per-replicate variance from $0.410$ to $0.319$ (paired ratio $0.778$, 95% CI $[0.623, 0.828]$; RMSE $0.0863 -> 0.0747$), though both $L = 10$ variants on `CP` remain noisier than `CE-HMC (L=1)` (`rep_var` $0.166$, `var_cost` $46.0$).

On rotated Gaussians with $kappa = 10^4$, `CE-HMC` reaches $100%$ coalescence at $d = 20$ ($tau_50 = 34.0$, $tau_90 = 67.5$) and $d = 50$ ($tau_50 = 61.0$, $tau_90 = 105.5$). However, at $R = 64$ on the 50D Gaussian, the sequential NUTS pilot costs $154{,}034$ evaluations ($153{,}628$ warmup/post-warmup leapfrog steps plus $402$ calibration and $4$ initial evaluations) compared with $approx 30{,}400$ total rollout evaluations for 64 pairs ($84%$ of the total budget is sequential NUTS; on Linespots `NCP`, the pilot is $71{,}526$ vs $approx 24{,}569$ rollout evaluations). Consequently, amortized cost in 50D ($2882$ to $3005$ gradients/pair) exceeds restricted `HJ19` cost ($2064$) at $R = 64$.

The ablation results are mixed across targets. First, lag $L = 10$ reduces RMSE on 20D Gaussian ($0.4217 -> 0.0544$, `var_cost` $1842 -> 348$), 50D Gaussian ($0.7398 -> 0.1616$, `var_cost` $10{,}437 -> 740$), and Linespots `NCP` ($0.6374 -> 0.1558$, `var_cost` $16{,}144 -> 410$), but increases per-replicate variance on Linespots `CP` ($0.166 -> 0.410$, `var_cost` $46.0 -> 126.4$) and increases single-batch RMSE on Eight Schools ($0.0294 -> 0.0468$), BLR ($0.0315 -> 0.0371$), and Bodyfat ($0.0241 -> 0.0326$). Second, comparing `Iso-CHMC` to `HJ19` under the isotropic pilot shows MALA improves $tau_50$ on Linespots `CP` ($170.5 -> 93.5$), Linespots `NCP` ($466.0 -> 278.0$), Bodyfat ($> 1000 -> 856.5$), and 20D Gaussian ($169.0 -> 122.5$), but is slower on 50D Gaussian ($248.0 -> 310.5$), tied on BLR ($9.4%$ met) and 10D Student-$t$ ($44.5$ vs $42.0$), and has higher single-batch RMSE on Eight Schools ($3.45$ vs $1.29$), Student-$t$ ($3.72$ vs $2.08$), and 50D Gaussian ($1.37$ vs $1.16$). Third, on 10D Rosenbrock, affine `CE-HMC (L=1)` is worse than unpreconditioned `Iso-CHMC` ($tau_50 = 263.0$ vs $52.0$, met $82.8%$ vs $90.6%$), showing that global whitening hurts on the curved ridge.

== Unconfounded Preconditioned Baseline ($s_0 = 1.0$) and L-BFGS/Laplace Pilot

To remove the two largest confounds in @tab-main—comparing against an unpreconditioned `HJ19` baseline and initializing at $s_0 = 0.20$—we run a clean verification benchmark (`results/tier2_unconfounded_verification.json`) on four representative targets (`20D Gaussian`, `50D Gaussian`, `Eight Schools NC`, and `10D Student-t`, $R = 64$, matched $(k, m) = (20, 80)$, $L = 10$) at overdispersed initialization $s_0 = 1.0$. Both `Precond-HJ19` (same frozen Cholesky mass matrix $S$, two-scale maximal RWMH without MALA drift) and `CE-HMC` (two-scale reflection-maximal MALA) share the exact same frozen Phase-1 pilot on each target.

#figure(
  table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    [*Target*], [*Method ($s_0 = 1.0$)*], [*Met*], [$tau_50$], [$tau_90$], [*Grads*], [*Var$times$Cost*], [*RMSE*],
    [20D Gauss ($kappa = 10^4$)], [`Precond-HJ19 (L=1)`], [100%], [77.0], [159.0], [554.0], [59,679], [1.186],
    [20D Gauss ($kappa = 10^4$)], [`CE-HMC (L=1)`], [100%], [52.5], [86.4], [410.2], [10,626], [0.623],
    [20D Gauss ($kappa = 10^4$)], [`Precond-HJ19 (L=10)`], [100%], [85.0], [134.6], [525.1], [781.2], [0.139],
    [20D Gauss ($kappa = 10^4$)], [`CE-HMC (L=10)`], [100%], [68.0], [113.2], [452.1], [474.5], [0.148],
    [50D Gauss ($kappa = 10^4$)], [`Precond-HJ19 (L=1)`], [100%], [138.5], [252.7], [896.5], [230,314], [1.808],
    [50D Gauss ($kappa = 10^4$)], [`CE-HMC (L=1)`], [100%], [89.0], [138.7], [576.6], [51,449], [1.226],
    [50D Gauss ($kappa = 10^4$)], [`Precond-HJ19 (L=10)`], [100%], [154.0], [255.5], [977.8], [3,266], [0.216],
    [50D Gauss ($kappa = 10^4$)], [`CE-HMC (L=10)`], [100%], [95.0], [143.8], [605.6], [1,010], [0.102],
    [Eight Schools NC ($d=10$)], [`Precond-HJ19 (L=1)`], [100%], [12.5], [24.4], [282.9], [16.2], [0.024],
    [Eight Schools NC ($d=10$)], [`CE-HMC (L=1)`], [100%], [8.0], [13.7], [262.8], [13.0], [0.039],
    [Eight Schools NC ($d=10$)], [`Precond-HJ19 (L=10)`], [100%], [20.0], [28.7], [269.0], [14.3], [0.034],
    [Eight Schools NC ($d=10$)], [`CE-HMC (L=10)`], [100%], [17.5], [26.0], [269.4], [16.2], [0.018],
    [10D Student-$t$ ($nu=5$)], [`Precond-HJ19 (L=1)`], [100%], [16.5], [36.9], [293.0], [62.2], [0.045],
    [10D Student-$t$ ($nu=5$)], [`CE-HMC (L=1)`], [100%], [10.0], [23.0], [271.9], [29.3], [0.061],
    [10D Student-$t$ ($nu=5$)], [`Precond-HJ19 (L=10)`], [100%], [27.0], [42.7], [292.3], [45.1], [0.073],
    [10D Student-$t$ ($nu=5$)], [`CE-HMC (L=10)`], [100%], [17.0], [27.7], [266.3], [16.6], [0.031],
  ),
  caption: [Unconfounded verification at overdispersed initialization $s_0 = 1.0$ ($R = 64$, matched $(k, m) = (20, 80)$): `Precond-HJ19` and `CE-HMC` share the exact same frozen Phase-1 Cholesky pilot on each target, isolating two-scale reflection-maximal MALA over RWMH.],
) <tab-unconfounded>

In @tab-unconfounded, every configuration reaches $100%$ coalescence even from the overdispersed $s_0 = 1.0$ start. Once `HJ19` is given the same frozen preconditioner, the true unconfounded advantage of two-scale reflection-maximal MALA over RWMH is a consistent $1.25 times$ to $1.65 times$ reduction in $tau_50$, $1.54 times$ to $1.84 times$ reduction in $tau_90$, and $1.65 times$ to $5.62 times$ reduction in variance-cost product across 20D/50D Gaussians and 10D Student-$t$ (e.g., on 50D Gaussian at $L = 10$, `var_cost` drops from $3{,}266$ to $1{,}010$, a $3.23 times$ gain; on 10D Student-$t$ at $L = 10$, from $45.1$ to $16.6$, a $2.72 times$ gain). On 10D Eight Schools NC, where both preconditioned kernels meet well before $k = 20$, `CE-HMC` still reduces $tau_50$ ($12.5 -> 8.0$ at $L = 1$, $20.0 -> 17.5$ at $L = 10$) while `var_cost` is comparable ($13.0$–$16.2$ vs $14.3$–$16.2$).

_Eliminating the sequential Phase-1 NUTS bottleneck with an L-BFGS/Laplace pilot._ On smooth unimodal targets, replacing the sequential 4-chain NUTS pilot with a fast L-BFGS MAP search plus forward-over-reverse Hessian inverse (`run_laplace_pilot`, counting L-BFGS gradients + $2 d$ gradient equivalents for the Hessian + 40-step whitened calibration) eliminates the $81%$–$84%$ sequential Phase-1 cost bottleneck at $R = 64$ ($s_0 = 1.0$, `CE-HMC (L=10)`):
- On `20D Gaussian (k=1e4)`, pilot cost drops $140 times$ from $92{,}636$ gradients ($77.9%$ of total) to $662$ gradients ($3.8%$ of total), while exact inverse-Hessian preconditioning improves $tau_50$ from $57.0$ to $16.0$, $tau_90$ from $85.7$ to $20.7$, `var_cost` from $241.9$ to $17.1$ ($14.1 times$ lower), and RMSE from $0.0539$ to $0.0264$.
- On `50D Gaussian (k=1e4)`, pilot cost drops $226 times$ from $161{,}198$ gradients ($81.2%$ of total) to $713$ gradients ($3.9%$ of total), while improving $tau_50$ from $95.0$ to $20.0$, $tau_90$ from $143.5$ to $27.7$, `var_cost` from $1{,}044.1$ to $27.1$ ($38.5 times$ lower), and RMSE from $0.1977$ to $0.0352$.

== Curved Valleys with `QTM-CE-HMC`

On `10D Rosenbrock` in the main benchmark (@tab-main), global affine whitening (`CE-HMC`) stalls at $79.7%$ to $82.8%$ coalescence with $tau_50 = 263.0$ ($L = 1$, `var_cost` $3.05 times 10^8$) and cap-truncated RMSE $3.7873^dagger$ ($L$-lag), performing worse than unpreconditioned `Iso-CHMC` ($tau_50 = 52.0$, $90.6%$ met). Replacing affine whitening with the frozen Phase-1 triangular quadratic map (`QTM-CE-HMC`) restores $100%$ coalescence: `QTM-CE-HMC (L=1)` meets in $tau_50 = 8.0$ using $337$ rollout gradients (`var_cost` $174.9$), while `QTM-CE-HMC (L-lag)` reaches RMSE $0.0456$ (`var_cost` $27.8$, $max |z| = 1.75$). Note that Rosenbrock ($x_(2i+1) = x_(2i)^2 + "noise"$) lies directly inside the quadratic map's model class, and `QTM-CE-HMC` has not been tested on targets without a quadratic ridge.

To test ordering discovery and non-quadratic ridge perturbations, @tab-qtm reports four curved-valley experiments: (1) standard 10D Rosenbrock with a paired identical-path degree-2 Stein control-variate ablation, (2) randomly permuted 10D Rosenbrock (`[1,9,0,6,8,3,5,2,7,4]`), (3) a sinusoidal perturbation of the quadratic ridge $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2 + 0.35 sin(2 x_(2i)), 0.25^2)$ with analytic mean $EE[x_(2i+1)] = 2 + 0.35 sin(2) e^(-2)$, and (4) an uncapped $R = 256$ check including the deliberately perturbed QTM defined in Section 3.

#figure(
  include "../results/tables/tab_qtm_valleys.typ",
  caption: [Curved-valley stress tests and uncapped $R = 256$ bias check for `QTM-CE-HMC` (single pilot and rollout seed; $(k, m) = (25, 100)$). `Rep. Var` reports coordinatewise standardized sample variance across replicates; `†`, `>1000`, and `>=val` mark cap-truncated comparators (`Met < 100%`).],
) <tab-qtm>

In @tab-qtm, on randomly permuted 10D Rosenbrock, the NUTS-pilot ordering heuristic discovers permutation `[7,9,4,3,2,0,8,1,6,5]`, recovering all $5\/5$ parent-before-child pairs and reaching $100%$ coalescence ($tau_50 = 25.0$, RMSE $0.0466$). On the sinusoidal valley, `QTM-CE-HMC (L-lag)` reaches $100%$ coalescence with RMSE $0.5047$ ($tau_50 = 97.5$). On standard 10D Rosenbrock, evaluating degree-2 Stein CV on identical rollout paths reduces replicate sample variance from $0.101$ to $0.081$ (paired ratio $0.803$, 95% CI $[0.719, 0.880]$, a $1.25 times$ reduction; RMSE $0.0268 -> 0.0242$). In the uncapped $R = 256$ check, both fitted (`Std. Err. = 0.0203`, $max |z| = 1.01$) and perturbed (`Std. Err. = 0.0290`, $max |z| = 1.31$) maps reach $100%$ coalescence with no detectable bias.

== Parallel Scaling: $O(1 \/ sqrt(R))$ Decay vs. Biased Short-Chain Plateau

To test the many-short-chains regime, we draw one fixed pool of $R_max = 512$ independent replicates (sharing one frozen pilot per target) on `20D Gaussian (k=1e4)` and `Bodyfat Gamma GLM (d=15)`. Every sampler starts from the shifted initialization $pi_0^"shift" = cal(N)(mu_0 + 2.5 "diag"(Sigma_0)^(1 / 2), 0.2^2 Sigma_0)$ and uses window $(k = 3, m = 18)$, lag $L = 6$ for `CE-HMC (L-lag)` and uncorrected `Biased Short-Chain HMC`, and 8 warmup + 15 sampling steps for `Biased Short-Chain NUTS`. Note that adding $2.5$ marginal standard deviations to every coordinate simultaneously on the rotated $kappa = 10^4$ 20D Gaussian produces an initial shift of roughly $88$ posterior standard deviations in Mahalanobis distance, which an 18-step chain cannot traverse; with the main benchmark's unshifted $s_0 = 0.20$ start, short chains from the same pilot would show minimal bias. All four coupled 512-pair pools reached $100%$ coalescence. Using 40 bootstrap resamples with replacement from the single fixed 512-pair pool at each $R in {4, 8, 16, 32, 64, 128, 256, 512}$ (note that bootstrap resampling a fixed pool does not independently test the $O(1 \/ sqrt(R))$ rate, because the $R = 512$ error reflects the single pool mean), we report RMSE in @tab-scaling and mean subsample error with $plus.minus 1$ SD ribbons in @fig-scaling.

#figure(
  image("../results/figures/fig_rmse_scaling.svg", width: 100%),
  caption: [Standardized posterior-mean error versus parallel replicate count $R$ (log-log scale) under a $+2.5$ marginal-SD coordinate shift ($approx 88$ posterior SDs in Mahalanobis distance on 20D Gaussian; $100%$-met fixed pools, 40 bootstrap resamples with replacement; Bodyfat ribbon is clamped at $10^(-4)$). Uncorrected short-chain HMC and short-warmup NUTS hit flat bias plateaus, whereas on 20D Gaussian `CE-HMC` tracks the $O(1 \/ sqrt(R))$ slope; on Bodyfat, `CE-HMC (L=1)` is nearly flat from $R = 16$ to $R = 128$ and `CE-HMC (L-lag)` remains above short-chain NUTS at $R = 512$.],
) <fig-scaling>

#figure(
  include "../results/tables/tab_scaling_summary.typ",
  caption: [Parallel scaling summary from $R = 4$ to $R = 512$ replicates (RMSE over 40 bootstrap resamples from one 512-pair pool; NUTS gradient counts include warmup leapfrog evaluations, and `Grads/Rep` shows integer-truncated means).],
) <tab-scaling>

In @fig-scaling and @tab-scaling, on `20D Gaussian (k=1e4)`, `Biased Short-Chain HMC` plateaus at RMSE $0.8049$ ($1.08 times$ gain) and `Biased Short-Chain NUTS` plateaus at $0.2730$ ($1.40 times$ gain, $2027$ gradients per chain), while `CE-HMC (L-lag)` drops from $1.5320$ to $0.1664$ ($9.21 times$ gain). On `Bodyfat Gamma GLM (d=15)`, `CE-HMC (L-lag)` drops $10.16 times$ ($3.9554 -> 0.3894$) while uncorrected short-chain HMC stalls at $4.9470$. However, `CE-HMC (L=1)` on Bodyfat has high variance (flat from $R = 16$ to $R = 128$, ending at $3.1653$, $6.71 times$ gain), and `CE-HMC (L-lag)` ($0.3894$) remains four times worse than short-chain NUTS ($0.0945$, $499$ gradients/rep) at $R = 512$ (matching NUTS would require roughly $512 times (0.3894 \/ 0.0945)^2 approx 8{,}700$ pairs). Unbiasedness outperforms a biased method in the parallel regime only once $R$ is large enough to beat that method's residual bias.

= Failure Modes and Limitations

Two geometric failure modes and several practical limitations bound the method.

First, higher-order nonlinear manifolds remain difficult. While `QTM-CE-HMC` flattens lower-triangular quadratic ridges (`10D Rosenbrock`, @tab-qtm: $tau_50 = 22.0$, RMSE $0.0268$), sinusoidal curvature increases $tau_50$ to $97.5$ and RMSE to $0.5047$ ($100%$ met), and general non-triangular manifolds are untested.

Second, on separated multimodal posteriors, local gradient-based kernels rarely cross deep low-density barriers over finite budgets. We sweep a 2D symmetric Gaussian mixture $1 / 2 cal(N)(-delta bold(1), I_2) + 1 / 2 cal(N)(+delta bold(1), I_2)$ for $delta in [1.0, 3.5]$ using an overdispersed initial law $pi_0 = cal(N)(0, (delta^2 + 1) I_2)$ ($R = 48$ pairs, cap $tau_"max" = 2000$, hand-set step sizes $epsilon_"HMC" = 0.35, sigma_"small" = 0.35, sigma_"big" = 0.95$ without a pilot). We assign each initial state $x_0, y_0$ to its nearest mode by $"sign"(x_1 + x_2)$.

#figure(
  image("../results/figures/fig_multimodal_failure.svg", width: 92%),
  caption: [Rapid coalescence deterioration on a 2D symmetric Gaussian mixture as mode separation increases ($R = 48$ pairs, cap $tau_"max" = 2000$). At $delta = 3.5$ (distance $9.90$), all $28\/28$ same-mode pairs meet (median $6.0$) whereas only $1\/20$ opposite-mode pairs meets (at step $7$), leaving $tau_90 > 2000$ despite an aggregate median of $8.0$.],
) <fig-multi>

#figure(
  include "../results/tables/tab_multimodal_failure.typ",
  caption: [Meeting-time quantiles, capped mean $EE[min(tau, 2000)]$, and Voronoi initial-mode subgroup coalescence counts on the 2D bimodal Gaussian mixture ($R = 48$ pairs, cap $tau_"max" = 2000$).],
) <tab-multi>

In @fig-multi and @tab-multi, $tau_90$ rises from $10.5$ at $delta = 1.0$ to $1557.8$ at $delta = 2.5$ and exceeds $2000$ for $delta >= 3.0$ (the non-monotone met rate from $52.1%$ at $delta = 3.0$ to $60.4%$ at $delta = 3.5$ reflects finite-sample noise at $R = 48$). At $delta = 3.5$, all $28\/28$ same-mode pairs coalesce (median $6.0$), whereas only $1\/20$ opposite-mode pairs coalesces before the cap (at step $7$), giving $29\/48$ ($60.4%$) overall coalescence, aggregate median $8.0$, and capped mean $795.1$.

Even when the coalescence rate is $100%$ and median meeting time is small, heavy-tailed straggler pairs can dominate the Glynn-Rhee estimator and inflate variance (seen in the lopsided Linespots NCP Stein CI $[0.619, 0.761]$ around $0.651$). Practitioners should inspect upper meeting-time quantiles ($tau_95$, $tau_max$), coordinatewise replicate MCSE, and single-replicate leverage $max_(r, j) |H_(r, j) - overline(H)_j| / (R dot "MCSE"_j)$ (flagging dominance above $0.5$), and use overdispersed initial scales ($s_0 >= 1.0$) when screening potentially multimodal targets. Three concrete architectural extensions address the remaining gaps: (i) pairing local coupled HMC with tempered or mode-hopping multimodal couplings (e.g., coupled parallel tempering or independence proposals across discovered modes) for separated multimodal mixtures; (ii) adding a Student-$t$ maximal-coupled independence Metropolis-Hastings (IMH) mixture component on polynomial-tailed targets so geometric meeting tails hold even when fixed-step HMC/MALA loses geometric ergodicity; and (iii) dynamic slot compaction (refilling finished `jax.vmap` lanes with fresh coupled pairs rather than padding to $tau_max$) to eliminate the $1.2 times$–$4.2 times$ vectorized straggler overhead. Finally, all benchmarks were run on CPU at $R <= 512$ with a single pilot seed; GPU wall-clock scaling and between-pilot variance remain unmeasured.

= Conclusion

Preconditioning coupled HMC with a frozen Phase-1 Cholesky metric compresses meeting times across anisotropic and hierarchical posteriors up to $d = 47$, while a frozen lower-triangular quadratic map (`QTM-CE-HMC`) handles quadratic-ridge valleys such as 10D Rosenbrock where affine whitening fails. In our unconfounded verification at overdispersed $s_0 = 1.0$ against fair preconditioned `HJ19` sharing the exact same frozen pilot, two-scale reflection-maximal MALA delivers a consistent $1.25 times$–$1.65 times$ reduction in $tau_50$ and $1.65 times$–$5.62 times$ reduction in variance-cost product on 20D/50D ill-conditioned Gaussians and 10D Student-$t$ (with comparable variance-cost on 10D Eight Schools). Replacing the sequential 4-chain NUTS pilot with a fast L-BFGS/Laplace pilot on 20D and 50D Gaussians cuts Phase-1 cost by $140 times$–$226 times$ (from $78%$–$81%$ down to $3.8%$–$3.9%$ of total gradients at $R = 64$) while also tightening meeting times. At the same time, our experiments show clear boundaries: lag $L = 10$ can raise variance relative to $L = 1$ (as on Linespots CP), short-chain NUTS retains lower RMSE on Bodyfat at $R = 512$, and local coupled kernels fail to mix across separated multimodal barriers.

= AI Assistance Disclosure

Portions of the JAX implementation, experimental harness, R visualization scripts, and manuscript drafting were assisted by Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs, statistical verification tests, empirical results, and final claims were verified by the author.
