#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Averaging many independent short Markov chains shrinks variance as $O(1 / R)$ but leaves initialization bias unchanged. Unbiased Markov chain Monte Carlo via coupled chains and the Glynn-Rhee estimator removes this bias, yet coupled Hamiltonian Monte Carlo (HMC) suffers slow coalescence and high variance on anisotropic or curved posteriors. We introduce a preconditioned coupled HMC sampler (CE-HMC) separating a frozen pilot phase from a parallel coupled rollout. The pilot fits a shrunk Cholesky preconditioner, calibrates whitened step sizes, and optionally builds a constant-Jacobian quadratic transport map for curved valleys; the coupled phase pairs synchronous preconditioned HMC with two-scale reflection-maximal MALA and accumulates $L$-lag Glynn-Rhee estimates in $O(d + p)$ streaming memory. Under standard coupling and moment conditions, sharing one frozen pilot across $R$ pairs preserves unbiasedness with zero between-pilot variance floor. In unconfounded overdispersed comparisons with matched pilots, reflection-maximal MALA cuts variance-cost products by 1.65x to 5.62x over preconditioned random-walk coupling on anisotropic Gaussian and heavy-tailed targets, while a Laplace pilot reduces 50-dimensional pilot cost 226x. However, local coupled kernels still fail across separated multimodal barriers, and affine whitening degrades on curved ridges without quadratic transport.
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

Running hundreds or thousands of short Markov chains in parallel matches vectorized hardware, whereas a single sequential chain of $10^5$ steps is wall-clock slow @bradbury2018jax @cabezas2024blackjax. Parallel HMC schemes such as ChEES-HMC @hoffman2021adaptive, MEADS @hoffman2022tuning, and Nested $hat(R)$ @margossian2025nested raise throughput, yet remain biased for any fixed chain length: averaging $R$ short chains shrinks variance as $O(1 / R)$ while initialization bias stays fixed, causing RMSE to plateau.

Unbiased MCMC via coupled chains and the Glynn-Rhee telescoping estimator @glynn2014exact @jacob2020unbiased removes this plateau. Simulating coupled pairs $(X_t, Y_(t-L))$ with identical marginals that coalesce at a finite time $tau^((L)) = inf {t >= L : X_t = Y_(t-L)}$ yields an unbiased estimator $H_(k:m)^((L))$ whose $R$-replicate average converges at $O(1 \/ sqrt(R))$. However, isotropic couplings such as Heng and Jacob @heng2019unbiased (synchronous HMC paired with maximal-coupled RWMH) degrade sharply with dimension and anisotropy. Two-scale couplings @bourabee2020coupling @bourabee2021twoscale @bourabee2023mixing, maximal MH couplings @wang2021maximal, and multinomial HMC couplings @xu2021couplings improve contraction, while transport-map preconditioning @parno2018transport @hoffman2019neutra flattens curved geometry, though online adaptation breaks fixed-kernel unbiasedness.

We develop and benchmark a preconditioned coupled HMC pipeline (CE-HMC) in JAX that separates a frozen Phase-1 pilot (fitting a shrunk Cholesky metric $S$, whitened step sizes, and optionally a constant-Jacobian quadratic transport map, QTM-CE-HMC, or frozen Langevin-Stein control variate @craiu2022double) from a vectorized Phase-2 rollout pairing synchronous preconditioned HMC with two-scale reflection-maximal MALA. Under the regularity conditions of @jacob2020unbiased (relaxed to polynomial tails in @middleton2020unbiased), sharing one frozen pilot across $R$ pairs preserves unbiasedness with zero between-pilot variance floor (Proposition 1), while lagged multiplicity weights @biswas2019estimating accumulate $p$-dimensional functionals in $O(d + p)$ streaming memory (Remark 1). We verify 12 exactness tests in double precision and evaluate CE-HMC across nine synthetic, PosteriorDB @magnusson2025posteriordb, and real-world targets up to $d = 50$, including unconfounded overdispersed ($s_0 = 1.0$) matched-pilot comparisons against preconditioned HJ19, an L-BFGS/Laplace pilot eliminating the sequential Phase-1 bottleneck, and explicit failure modes on curved ridges and multimodal barriers. Proofs, pilot hyperparameters, and detailed verification checks appear in Appendices A and B.

= Method and Theoretical Guarantees

Let $pi$ be a target density on $RR^d$ with differentiable $log pi(x)$, and let $h : RR^d -> RR^p$ be an integrable observable with expectation $pi(h) = EE_pi [h(X)]$.

== Frozen Pilot-Conditioned Whitening and Transport

To precondition anisotropic posteriors without breaking the Markov property, we split execution into two isolated phases. In Phase 1 (generating $sigma$-algebra $cal(F)_"pilot"$), four short adaptive chains (BlackJAX window-adapted NUTS @hoffman2014nuts for preconditioned pilots, or 120 isotropic adaptive HMC steps for baselines) estimate $mu_0$ and shrunk covariance $Sigma_0 = (1 - lambda) hat(Sigma) + lambda "diag"(hat(Sigma)) + epsilon_"jit" I_d$ ($lambda = 0.15, epsilon_"jit" = 10^(-6)$) with Cholesky factor $S = "chol"(Sigma_0)$ and inverse $S^(-1)$, followed by 40 Robbins-Monro calibration steps setting $epsilon_"HMC"$ and whitened MALA scales $(sigma_"small", sigma_"big")$ (Appendix A). All parameters $theta_"pilot" = (mu_0, S, S^(-1), epsilon_"HMC", sigma_"small", sigma_"big")$ are frozen before Phase 2. In Phase 2, $R$ conditionally independent pairs initialize i.i.d. from $pi_0^"valid"$, the Gaussian $cal(N)(mu_0, s_0^2 S S^top)$ conditioned via rejection sampling on finite log-density and finite score.

#proposition(title: "Pilot-Conditioned Unbiasedness and Variance Decomposition")[
  Let $cal(F)_"pilot"$ be the $sigma$-algebra generated by Phase 1, and fix $L >= 1$, $0 <= k <= m$, and $h : RR^d -> RR^p$. Assume almost surely given $cal(F)_"pilot"$:
  (i) the frozen coupled kernel $overline(P)_(theta_"pilot")$ has $pi$-invariant marginals $P_(theta_"pilot")$ with $EE[h(X_t) | cal(F)_"pilot"] -> pi(h)$;
  (ii) $sup_(t >= 0) EE[norm(h(X_t))^(2 + eta) | cal(F)_"pilot"] <= D < infinity$ for some $eta > 0$ and $cal(F)_"pilot"$-measurable $D$;
  (iii) the coupling is faithful ($X_t = Y_(t-L)$ for all $t >= tau^((L))$) with geometric meeting tail $PP(tau^((L)) > t | cal(F)_"pilot") <= C_0 delta^t$ ($C_0 < infinity, delta in (0, 1)$); and
  (iv) unconditionally, $EE[norm(H_(k:m)^((L), (1)))^2] < infinity$.
  Then for any $R >= 1$ conditionally independent uncapped pairs sharing $theta_"pilot"$, the pooled estimator $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$ satisfies
  $ EE[overline(H)_R] = pi(h) quad "and" quad "Var"(overline(H)_R) = 1 / R EE["Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")] < infinity. $
]

Three caveats apply: (1) Proposition 1 does not bound the conditional variance of a single poor pilot; (2) geometric meeting tails (iii) are unverified on non-log-concave hierarchical targets and likely fail on polynomial-tailed Student-$t$ targets (where @middleton2020unbiased relax to polynomial tails); and (3) unbiasedness requires never re-tuning $theta_"pilot"$, $s_0$, or truncation caps after seeing Phase-2 meeting times (fixed CE-HMC hyperparameters make main-benchmark results in-sample for CE-HMC).

*Quadratic Transport Map (QTM-CE-HMC) and Frozen Stein CV.* Where global affine whitening fails on curved ridges, we fit a closed-form lower-triangular quadratic map $x = Phi(u)$ from Phase-1 draws: (1) order coordinates by asymmetric pairwise quadratic predictability $Delta R^2_(j -> k)$ into permutation $sigma_"perm"$; (2) fit gated ridge-regularized regressions $y_j = b_j + a_j u_j + sum_(k < j) (c_(j k) u_k + q_(j k) u_k^2)$ ($a_j > 0$, $O(d^2)$ forward-substitution inverse); and (3) run CE-HMC in $u$-space on $log tilde(pi)(u) = log pi(Phi(u)) + sum_j log a_j$ with constant $log |det J_Phi(u)| = sum_j log a_j$ (Appendix A). Unbiasedness is preserved whenever the pullback kernel satisfies Proposition 1 (note that pulling a Gaussian tail through a quadratic map can yield quartic tails where fixed-step HMC stability is not assured). Optionally, we wrap $h$ with a frozen Phase-1 Langevin-Stein control variate $tilde(h)(x, g) = h(x) - C_"cv" nabla log pi(x)$ (zero extra Phase-2 gradients; degree-2 in $u$-space appends $1 + u_j partial_j log tilde(pi)(u)$), preserving expectation under vanishing boundary flux and Proposition 1's moment conditions.

== Three-Component Whitened Mixture Kernel

At each coupled step, both chains share a single move selector. With probability $p_"hmc" = 0.50$, they take a synchronously coupled preconditioned HMC step with shared momentum $p_0 ~ cal(N)(0, I_d)$, randomized leapfrog count $T ~ "Unif"{T_0 - 1, T_0, T_0 + 1}$ ($T_0 = 5$) @bourabee2017randomized, mass matrix $M = (S S^top)^(-1)$, and common uniform $U ~ "Unif"(0, 1)$ (non-finite trajectories are deterministically rejected). With probability $0.50$, they take a two-scale reflection-maximal preconditioned MALA step, picking $sigma_"big"$ with probability $p_"big" = 0.35$ and $sigma_"small"$ with probability $0.65$. Using clipped whitened drift
$ d_sigma(x) = "clip"(1 / 2 sigma^2 S^top nabla log pi(x), -c_"drift" sigma, c_"drift" sigma), quad c_"drift" = 1.5, $
the marginal proposal $X' = x + S(d_sigma(x) + sigma Z)$ ($Z ~ cal(N)(0, I_d)$) reduces under $(sigma S)^(-1)$ to maximal reflection coupling @eberle2016reflection @wang2021maximal of isotropic Gaussians separated by
$ beta = (S^(-1)(x - y) + d_sigma(x) - d_sigma(y)) / sigma. $
Drawing $Z ~ cal(N)(0, I_d)$ and $W ~ "Unif"(0, 1)$, we special-case only exact $beta = 0$. For $beta != 0$, if $log W < -Z^top beta - 1 / 2 norm(beta)_2^2$, we set $Y' = X'$; otherwise we reflect $Z_"ref" = Z - 2 (e^top Z) e$ using the scale-invariant unit vector $e = (beta / norm(beta)_infinity) / norm(beta / norm(beta)_infinity)_2$ and set $Y' = y + S(d_sigma(y) + sigma Z_"ref")$, accepting both with common $U ~ "Unif"(0, 1)$.

#proposition(title: "Marginal Faithfulness of the Mixture Kernel")[
  For any nonsingular $S in RR^(d times d)$, $(epsilon_"HMC", sigma_"small", sigma_"big") > 0$, $c_"drift" > 0$, and mixture weights, $overline(P)$ has $pi$-invariant marginals $P$ on both coordinates, and $overline(P)((x, x), {(u, v) : u = v}) = 1$.
]

== Streaming $L$-Lag Glynn-Rhee Estimator

For lag $L >= 1$ and window $0 <= k <= m$, the $L$-lag Glynn-Rhee estimator @biswas2019estimating averages telescoping sums over $s in {k, dots, m}$:
$ H_(k:m)^((L))(X, Y) = 1 / (m - k + 1) sum_(s=k)^m h(X_s) + 1 / (m - k + 1) sum_(s=k)^m sum_(j=1)^(floor((tau^((L)) - 1 - s) / L)) (h(X_(s + j L)) - h(Y_(s + (j - 1) L))). $
*Remark 1 (Streaming Multiplicity Weights).* Regrouping by $t = s + j L$ @biswas2019estimating @jacob2020unbiased expresses the bias correction as $sum_(t = k + L)^(tau^((L)) - 1) (c_(k,m,L)(t) \/ (m - k + 1)) (h(X_t) - h(Y_(t - L)))$, where $c_(k,m,L)(t) = max(0, floor((t - k) / L) - max(1, ceil((t - m) / L)) + 1)$ (reducing to $min(1, (t - k) / (m - k + 1))$ for $L = 1$). This accumulates $p$-dimensional functionals in $O(d + p)$ per-pair carry memory inside a compiled while-loop (shared dense $S$/QTM factors use $O(d^2)$ and Stein matrices $O(p d)$). Uncapped mode runs until coalescence and $t > m$; budgeted mode halts at $tau_"max"$ and flags unfinished pairs ($"Met" < 100%$) as cap-truncated comparators. Algorithm 1 summarizes the uncapped procedure.

#algorithm(title: "Preconditioned Unbiased Parallel HMC (CE-HMC)")[
  *Input:* $log pi$, dimension $d$, replicates $R$, window $(k, m)$, lag $L >= 1$. \
  *Phase 1 (Frozen Pilot):* Run 4 short adaptive chains to compute $mu_0$, shrunk $Sigma_0$, $S = "chol"(Sigma_0)$, $S^(-1)$; run 40 Robbins-Monro calibration steps to set $epsilon_"HMC", sigma_"small", sigma_"big"$; freeze $theta_"pilot"$. \
  *Phase 2 (Vectorized Parallel Pairs $r = 1, dots, R$):* \
  1. Draw $X_0, Y_0 ~^(text("i.i.d.")) pi_0^"valid"$; initialize $A = 0, B = 0$. \
  2. For $t = 0, dots, L - 1$: if $k <= t <= m$, $A <- A + h(X_t) / (m - k + 1)$; advance $X_t -> X_(t+1)$ via $P_(theta_"pilot")$. \
  3. Set $t <- L$, $"met" <- II[X_L = Y_0]$. While $(not "met") or (t <= m)$: \
  #h(1.2em) (a) If $k <= t <= m$, $A <- A + h(X_t) / (m - k + 1)$. \
  #h(1.2em) (b) If $(not "met") and (t >= k + L)$, $B <- B + (c_(k,m,L)(t) / (m - k + 1)) (h(X_t) - h(Y_(t-L)))$. \
  #h(1.2em) (c) If $(not "met") or (t < m)$: advance coupled $(X_t, Y_(t-L))$ via $overline(P)_(theta_"pilot")$ (or marginal $P_(theta_"pilot")$ if $"met"$) and update $"met" <- II[X_(t+1) = Y_(t+1-L)]$; increment $t <- t + 1$. \
  4. Return $H_(k:m)^((L), (r)) = A + B$ and $overline(H)_R = R^(-1) sum_(r=1)^R H_(k:m)^((L), (r))$.
]

= Experimental Evaluation

Before benchmarking, a 12-test double-precision verification suite confirms streaming vs. brute-force agreement ($< 10^(-12)$ across 7 $(L, k, m)$ tuples), zero-tolerance reflection fidelity down to $norm(beta)_2 = 5 times 10^(-200)$, half-space rejection initialization, stationarity preservation ($N = 4096$, $max |z| = 0.62$), QTM round-trip inversion ($3.55 times 10^(-15)$) and exact autodiff $log |det J_Phi|$, and $100%$ uncapped $R = 256$ coalescence with $max |z| < 3.5$ across 10D Gaussian, $+4$-SD shifted 6D Gaussian, 6D Student-$t$, 10D Rosenbrock (fitted and perturbed QTM), and Stein CV targets (Appendix B).

We benchmark six configurations in double-precision JAX on CPU: CE-HMC ($L = 1$ and $L = 10$), QTM-CE-HMC, CE-HMC ($L = 10$) + degree-1 Stein CV (on identical Phase-2 paths), Iso-CHMC (isotropic adaptive HMC pilot, $S = I_d$, reflection-maximal MALA), and HJ19 (fixed-budget isotropic synchronous HMC + two-scale maximal RWMH inspired by @heng2019unbiased; note @heng2019unbiased tune trajectory length per target and can also be preconditioned, as tested in Section 3.2, and we do not run @xu2021couplings). Main-benchmark runs use $R = 64$ pairs from one pilot and rollout seed with cap $tau_"max" = 1000$ ($800$ in 50D), $s_0 = 0.20$ for preconditioned methods, and $(k, m) = (20, 80)$ ($(25, 100)$ on Rosenbrock). Setting $k = 20$ suits CE-HMC ($tau_90 = 13$ to $106$) but sits far below baseline meeting times ($tau_50 = 29$ to $> 1000$), inflating baseline variance. Logical per-pair gradient counts exclude vectorized straggler padding ($1.2 times$ to $4.2 times$ mean cost across CE-HMC rows).

== Main Multi-Target Suite and Real-World Case Studies

Our nine targets span rotated ill-conditioned 20D and 50D Gaussians ($kappa = 10^4$), 10D Rosenbrock (five pairs $x_(2i) ~ cal(N)(1, 1)$, $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2, 0.25^2)$), rotated 10D Student-$t$ ($nu = 5, kappa = 50$), PosteriorDB @magnusson2025posteriordb non-centered Eight Schools ($d = 10$) and BLR ($d = 6$), and three real-world posteriors: Bodyfat Gamma(log) GLM ($d = 15, N = 249, kappa = 423.2$, NUTS reference MCSE $approx 0.015$ SDs) and non-centered (NCP, $kappa = 1107.5$, 4 divergences) and centered (CP, $kappa = 698.9$, 0 divergences, MCSE $approx 0.022$ SDs) parameterizations of a Linespots Hierarchical Beta GLMM ($d = 47, N = 480$, 32 projects in 8 languages).

#figure(
  image("../results/figures/fig_meeting_ecdf.svg", width: 84%),
  caption: [Right-censored meeting-time ECDFs across six targets ($R = 64$, $s_0 = 0.20$ for preconditioned methods). Preconditioning compresses meeting times on anisotropic and $d = 47$ hierarchical posteriors; QTM-CE-HMC reaches $100%$ coalescence on 10D Rosenbrock.],
) <fig-ecdf>

#figure(
  include "../results/tables/tab_main_benchmark.typ",
  caption: [Multi-target benchmark ($R = 64$, single pilot/rollout seed, $(k, m) = (20, 80)$, $(25, 100)$ on Rosenbrock, $s_0 = 0.20$, cap $1000$ / $800$ in 50D). $dagger$ marks cap-truncated restricted cost and partial RMSE; $>C$ and $>="val"$ mark censored quantiles.],
) <tab-main>

In @fig-ecdf and @tab-main, preconditioning delivers large gains on the real-world and PosteriorDB targets. On Bodyfat ($d = 15$), CE-HMC ($L = 1$) reaches $100%$ coalescence ($tau_50 = 8.5$, $264$ rollout / $689$ amortized gradients, variance-cost $18.4$) while Iso-CHMC ($53.1%$ met) and HJ19 ($15.6%$ met) stall. On Linespots NCP ($d = 47$), CE-HMC ($L = 1$) meets in $tau_50 = 22.5$ ($100%$ met) vs. $278.0$ ($89.1%$) for Iso-CHMC and $466.0$ ($84.4%$) for HJ19; on Linespots CP ($100%$ met for all), CE-HMC ($L = 1$) cuts variance-cost to $46.0$ ($tau_50 = 13.0$) vs. $1{,}155{,}338$ ($tau_50 = 170.5$, partly inflated by $k = 20$) for HJ19. On BLR ($d = 6$), CE-HMC ($L = 1$) meets in $tau_50 = 6.0$ (variance-cost $13.7$) while unpreconditioned baselines stall at $9.4%$ met; on Eight Schools ($d = 10$), variance-cost drops from $257{,}549$ (HJ19) to $16.0$. Pairing degree-1 Stein CV with identical Phase-2 trajectories on Linespots ($320$ pilot gradients, zero rollout cost) cuts replicate variance by $0.651 times$ on NCP (95% CI $[0.619, 0.761]$, variance-cost $410.2 -> 268.7$) and $0.778 times$ on CP (CI $[0.623, 0.828]$), though $L = 10$ on CP stays noisier than $L = 1$ (variance-cost $46.0$).

Three honest caveats emerge in @tab-main. First, on 50D Gaussian at $R = 64$, the sequential 4-chain NUTS pilot costs $154{,}034$ evaluations vs. $approx 30{,}400$ total rollout evaluations ($84%$ sequential pilot; $71{,}526$ vs. $24{,}569$ on Linespots NCP), making amortized 50D cost ($2882$ to $3005$) exceed restricted HJ19 ($2064$). Second, lag $L = 10$ sharply cuts variance-cost on 20D/50D Gaussians and Linespots NCP ($16{,}144 -> 410$), yet *raises* variance-cost on Linespots CP ($46.0 -> 126.4$) and single-batch RMSE on Eight Schools, BLR, and Bodyfat. Third, under the isotropic pilot, MALA beats RWMH on four targets but is slower on 50D Gaussian ($310.5$ vs. $248.0$), and on 10D Rosenbrock affine CE-HMC ($tau_50 = 263.0$, $82.8%$ met) is worse than isotropic Iso-CHMC ($52.0$, $90.6%$ met).

== Unconfounded Preconditioned Baseline ($s_0 = 1.0$) and L-BFGS/Laplace Pilot

To remove the two main confounds in @tab-main (unpreconditioned HJ19 and $s_0 = 0.20$), we run an unconfounded benchmark on four targets ($R = 64$, $(k, m) = (20, 80)$) at overdispersed initialization $s_0 = 1.0$, where Precond-HJ19 (matched Cholesky $S$, two-scale maximal RWMH) and CE-HMC share the exact same frozen Phase-1 pilot (@tab-unconfounded).

#figure(
  table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    [*Target*], [*Method ($s_0 = 1.0$)*], [*Met*], [$tau_50$], [$tau_90$], [*Grads*], [*Var$times$Cost*], [*RMSE*],
    [20D Gauss ($kappa = 10^4$)], [Precond-HJ19 ($L = 1$)], [100%], [77.0], [159.0], [554.0], [59,679], [1.186],
    [20D Gauss ($kappa = 10^4$)], [CE-HMC ($L = 1$)], [100%], [52.5], [86.4], [410.2], [10,626], [0.623],
    [20D Gauss ($kappa = 10^4$)], [Precond-HJ19 ($L = 10$)], [100%], [85.0], [134.6], [525.1], [781.2], [0.139],
    [20D Gauss ($kappa = 10^4$)], [CE-HMC ($L = 10$)], [100%], [68.0], [113.2], [452.1], [474.5], [0.148],
    [50D Gauss ($kappa = 10^4$)], [Precond-HJ19 ($L = 1$)], [100%], [138.5], [252.7], [896.5], [230,314], [1.808],
    [50D Gauss ($kappa = 10^4$)], [CE-HMC ($L = 1$)], [100%], [89.0], [138.7], [576.6], [51,449], [1.226],
    [50D Gauss ($kappa = 10^4$)], [Precond-HJ19 ($L = 10$)], [100%], [154.0], [255.5], [977.8], [3,266], [0.216],
    [50D Gauss ($kappa = 10^4$)], [CE-HMC ($L = 10$)], [100%], [95.0], [143.8], [605.6], [1,010], [0.102],
    [Eight Schools NC ($d=10$)], [Precond-HJ19 ($L = 1$)], [100%], [12.5], [24.4], [282.9], [16.2], [0.024],
    [Eight Schools NC ($d=10$)], [CE-HMC ($L = 1$)], [100%], [8.0], [13.7], [262.8], [13.0], [0.039],
    [Eight Schools NC ($d=10$)], [Precond-HJ19 ($L = 10$)], [100%], [20.0], [28.7], [269.0], [14.3], [0.034],
    [Eight Schools NC ($d=10$)], [CE-HMC ($L = 10$)], [100%], [17.5], [26.0], [269.4], [16.2], [0.018],
    [10D Student-$t$ ($nu=5$)], [Precond-HJ19 ($L = 1$)], [100%], [16.5], [36.9], [293.0], [62.2], [0.045],
    [10D Student-$t$ ($nu=5$)], [CE-HMC ($L = 1$)], [100%], [10.0], [23.0], [271.9], [29.3], [0.061],
    [10D Student-$t$ ($nu=5$)], [Precond-HJ19 ($L = 10$)], [100%], [27.0], [42.7], [292.3], [45.1], [0.073],
    [10D Student-$t$ ($nu=5$)], [CE-HMC ($L = 10$)], [100%], [17.0], [27.7], [266.3], [16.6], [0.031],
  ),
  caption: [Unconfounded overdispersed ($s_0 = 1.0$) comparison ($R = 64$, $(k, m) = (20, 80)$): Precond-HJ19 and CE-HMC share the exact same frozen Cholesky pilot, isolating two-scale reflection-maximal MALA over RWMH.],
) <tab-unconfounded>

Every configuration reaches $100%$ coalescence at $s_0 = 1.0$. Isolating MALA over preconditioned RWMH yields a consistent $1.25 times$ to $1.65 times$ reduction in $tau_50$, $1.54 times$ to $1.84 times$ reduction in $tau_90$, and $1.65 times$ to $5.62 times$ reduction in variance-cost product on 20D/50D Gaussians and 10D Student-$t$ (e.g., $3{,}266 -> 1{,}010$, a $3.23 times$ gain on 50D Gaussian at $L = 10$; $45.1 -> 16.6$, a $2.72 times$ gain on Student-$t$), with faster $tau_50$ and comparable variance-cost ($13.0$ to $16.2$) on Eight Schools.

*L-BFGS/Laplace Pilot.* On smooth unimodal targets, replacing 4-chain NUTS with L-BFGS MAP plus forward-over-reverse Hessian inverse (counting L-BFGS gradients $+ 2d$ Hessian equivalents $+ 40$ calibration steps; $R = 64, s_0 = 1.0, L = 10$) eliminates the Phase-1 bottleneck:
- *20D Gaussian ($kappa = 10^4$):* pilot cost drops $140 times$ from $92{,}636$ ($77.9%$ of total) to $662$ ($3.8%$), while exact inverse-Hessian whitening improves $tau_50$ ($57.0 -> 16.0$), $tau_90$ ($85.7 -> 20.7$), variance-cost ($241.9 -> 17.1$, $14.1 times$ lower), and RMSE ($0.0539 -> 0.0264$).
- *50D Gaussian ($kappa = 10^4$):* pilot cost drops $226 times$ from $161{,}198$ ($81.2%$ of total) to $713$ ($3.9%$), improving $tau_50$ ($95.0 -> 20.0$), $tau_90$ ($143.5 -> 27.7$), variance-cost ($1{,}044.1 -> 27.1$, $38.5 times$ lower), and RMSE ($0.1977 -> 0.0352$).

== Curved Valleys (QTM-CE-HMC) and Parallel Scaling

On 10D Rosenbrock (@tab-main), QTM-CE-HMC restores $100%$ coalescence where affine CE-HMC stalls ($82.8%$ met, $tau_50 = 263.0$), achieving $tau_50 = 8.0$ ($L = 1$, variance-cost $174.9$) and RMSE $0.0456$ ($L = 10$, variance-cost $27.8$, $max |z| = 1.75$). @tab-qtm stress-tests QTM-CE-HMC on (1) standard 10D Rosenbrock with paired degree-2 Stein CV, (2) randomly permuted 10D Rosenbrock, (3) a sinusoidal ridge $x_(2i+1) | x_(2i) ~ cal(N)(x_(2i)^2 + 0.35 sin(2 x_(2i)), 0.25^2)$, and (4) an uncapped $R = 256$ check with a deliberately perturbed map. The ordering heuristic recovers all $5\/5$ parent-before-child pairs on permuted Rosenbrock ($100%$ met, $tau_50 = 25.0$, RMSE $0.0466$), degree-2 Stein CV cuts replicate variance $1.25 times$ (paired ratio $0.803$, CI $[0.719, 0.880]$), and both fitted (RMSE $0.0203, max |z| = 1.01$) and perturbed (RMSE $0.0290, max |z| = 1.31$) maps pass uncapped checks. However, Rosenbrock lies inside QTM's quadratic model class, and sinusoidal curvature raises $tau_50$ to $97.5$ and RMSE to $0.5047$.

#figure(
  include "../results/tables/tab_qtm_valleys.typ",
  caption: [Curved-valley stress tests and uncapped $R = 256$ bias check for QTM-CE-HMC (single pilot/rollout seed, $(k, m) = (25, 100)$). $dagger$, $>1000$, and $>="val"$ mark cap-truncated comparators.],
) <tab-qtm>

To test parallel $O(1 \/ sqrt(R))$ decay against biased short chains, we draw $R_max = 512$ replicates from a shifted start $pi_0^"shift" = cal(N)(mu_0 + 2.5 "diag"(Sigma_0)^(1/2), 0.2^2 Sigma_0)$ ($approx 88$ posterior SDs in Mahalanobis distance on 20D Gaussian) using window $(k = 3, m = 18)$, $L = 6$ for CE-HMC and uncorrected short-chain HMC, and 8 warmup $+ 15$ draws for short-chain NUTS (@fig-scaling; 40 bootstrap resamples from one $100%$-met pool, which does not independently test the asymptotic rate at $R = 512$). On 20D Gaussian, biased HMC plateaus at RMSE $0.8049$ and biased NUTS at $0.2730$ ($2027$ grads/chain), while CE-HMC ($L$-lag) drops $9.21 times$ from $1.5320$ to $0.1664$. On Bodyfat ($d = 15$), CE-HMC ($L$-lag) drops $10.16 times$ ($3.9554 -> 0.3894$) while biased HMC stalls at $4.9470$; however, CE-HMC ($L = 1$) stalls with high variance ($3.1653$), and CE-HMC ($L$-lag) ($0.3894$) remains four times worse than short-chain NUTS ($0.0945$, $499$ grads/rep) at $R = 512$ (matching NUTS would require $approx 8{,}700$ pairs).

#figure(
  image("../results/figures/fig_rmse_scaling.svg", width: 82%),
  caption: [Standardized RMSE vs. replicate count $R$ under a $+2.5$ marginal-SD shift (40 bootstrap resamples from one 512-pair pool; Bodyfat ribbon clamped at $10^(-4)$). CE-HMC tracks $O(1 \/ sqrt(R))$ on 20D Gaussian, whereas on Bodyfat $L = 1$ has high variance and $L$-lag trails short-chain NUTS at $R = 512$.],
) <fig-scaling>

= Failure Modes, Limitations, and Conclusion

Preconditioning coupled HMC with a frozen Phase-1 Cholesky metric compresses meeting times up to $d = 50$, QTM-CE-HMC recovers $100%$ coalescence on quadratic-ridge valleys where affine whitening fails, two-scale reflection-maximal MALA beats matched preconditioned HJ19 by $1.65 times$ to $5.62 times$ in variance-cost at $s_0 = 1.0$, and an L-BFGS/Laplace pilot cuts 50D Phase-1 cost $226 times$ (from $81.2%$ to $3.9%$ of total gradients). Five clear limitations bound where CE-HMC applies:

1. *Separated multimodal barriers:* Local gradient-based kernels rarely cross deep low-density barriers. Sweeping a 2D Gaussian mixture $1 / 2 cal(N)(-delta bold(1), I_2) + 1 / 2 cal(N)(+delta bold(1), I_2)$ for $delta in [1.0, 3.5]$ from $pi_0 = cal(N)(0, (delta^2 + 1) I_2)$ ($R = 48$, cap $2000$, hand-set $epsilon_"HMC" = sigma_"small" = 0.35, sigma_"big" = 0.95$) drives $tau_90$ from $10.5$ ($delta = 1.0$) to $1557.8$ ($delta = 2.5$) and $> 2000$ for $delta >= 3.0$ (@tab-multi). At $delta = 3.5$, all $28\/28$ same-mode pairs meet (median $6.0$) whereas only $1\/20$ opposite-mode pairs meets, leaving aggregate $tau_50 = 8.0$ misleadingly small while capped mean reaches $795.1$.
2. *Non-quadratic curved manifolds:* Global affine whitening hurts on 10D Rosenbrock, QTM-CE-HMC degrades under sinusoidal perturbations ($tau_50 = 97.5$), and non-triangular manifolds are untested.
3. *Lag selection and small-$R$ crossover:* Lag $L = 10$ can increase variance over $L = 1$ (Linespots CP: $46.0 -> 126.4$), and unbiased chains outperform low-bias short-chain NUTS only once $R$ is large enough to beat NUTS's residual bias (above $approx 8{,}700$ pairs on Bodyfat).
4. *Heavy-tailed stragglers and diagnostics:* Even at $100%$ coalescence, straggler pairs inflate Glynn-Rhee variance (e.g., lopsided Linespots NCP Stein CI $[0.619, 0.761]$). Practitioners should monitor $tau_95, tau_max$, coordinatewise MCSE, and single-replicate leverage $max_(r, j) |H_(r, j) - overline(H)_j| / (R dot "MCSE"_j)$ (flagging $> 0.5$), using $s_0 >= 1.0$ when screening multimodal targets.
5. *Hardware and architectural gaps:* Benchmarks ran on CPU ($R <= 512$, single pilot seed), leaving GPU wall-clock scaling and between-pilot variance unmeasured. Three natural extensions address the remaining gaps: (i) tempered or mode-hopping multimodal couplings; (ii) a Student-$t$ maximal-coupled IMH mixture component for polynomial tails; and (iii) dynamic slot compaction to eliminate the $1.2 times$ to $4.2 times$ vectorized straggler overhead.

#figure(
  include "../results/tables/tab_multimodal_failure.typ",
  caption: [Coalescence breakdown on a 2D symmetric Gaussian mixture vs. mode separation $delta$ ($R = 48$, cap $tau_"max" = 2000$). At $delta = 3.5$, $28\/28$ same-mode pairs meet vs. $1\/20$ opposite-mode pairs.],
) <tab-multi>

= AI Assistance Disclosure

Portions of the JAX implementation, experimental harness, R visualization scripts, and manuscript drafting were assisted by Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs, statistical verification tests, empirical results, and final claims were verified by the author.

= Appendix A: Proofs and Implementation Details

*Proof of Proposition 1.* Conditioned on $cal(F)_"pilot"$, $pi_0^"valid"$ and $overline(P)_(theta_"pilot")$ are deterministic and non-adaptive. By @glynn2014exact @biswas2019estimating @jacob2020unbiased, assumptions (i) to (iii) yield $H_(k:m)^((L), (r)) in L^2(PP(dot | cal(F)_"pilot"))$ with $EE[H_(k:m)^((L), (r)) | cal(F)_"pilot"] = pi(h)$ a.s., so $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ a.s. and $EE[overline(H)_R] = pi(h)$. By assumption (iv) and the law of total variance, $"Var"(overline(H)_R) = EE["Var"(overline(H)_R | cal(F)_"pilot")] + "Var"(EE[overline(H)_R | cal(F)_"pilot"])$; the second term vanishes because $EE[overline(H)_R | cal(F)_"pilot"] = pi(h)$ is constant, and conditional independence of the $R$ pairs gives $"Var"(overline(H)_R | cal(F)_"pilot") = R^(-1) "Var"(H_(k:m)^((L), (1)) | cal(F)_"pilot")$. #h(1fr) $square$

*Proof of Proposition 2.* In the HMC component, leapfrog with mass matrix $(S S^top)^(-1)$ is volume-preserving and reversible for each fixed $T$, and sharing $(p_0, T, U)$ preserves standard $pi$-invariant randomized HMC marginals @neal2011mcmc @bourabee2017randomized. In MALA, $d_sigma(x)$ is deterministic and enters $q_sigma(x' | x)$ and $q_sigma(x | x')$ symmetrically, ensuring $pi$-reversibility regardless of clipping; zero-tolerance reflection-maximal coupling preserves both Gaussian marginals for every $beta in RR^d$ @wang2021maximal, and sharing $U$ preserves both MH marginals. When $x = y$, both chains share $(p_0, T, U)$ in HMC and have $beta = 0$ ($Y' = X'$, identical MH ratio) in MALA, giving $X_(t+1) = Y_(t+1-L)$ deterministically. #h(1fr) $square$

*Pilot, QTM, and Stein CV Hyperparameters.* In Stage 1a, unpreconditioned baselines run 120 steps of 4-step isotropic adaptive HMC from $cal(N)(0, 0.25^2 I_d)$ (1,686 to 2,326 gradients) and start Phase 2 from $cal(N)(mu_"iso", 0.04 I_d)$. In Stage 1b, 40 Robbins-Monro steps target HMC acceptance $0.75$, clipping $epsilon_"HMC" in [10^(-4), 0.80]$, $sigma_"small" = "clip"(0.95 epsilon_"HMC", 10^(-4), 0.70)$, and $sigma_"big" = "clip"(2.40 epsilon_"HMC", 3 times 10^(-4), 1.80)$. For QTM-CE-HMC, pairwise differences $Delta R^2_(j -> k) > 0.05$ accumulate into out-scores rounded to 4 decimals (ties broken by input index, so strict tie equivariance is not claimed); gated regressions use ridge penalties $10^(-2)$ (linear) and $10^(-1)$ (quadratic), activating $q_(j k)$ only when quadratic $R^2$ exceeds linear $R^2$ by $>= 0.04$. Frozen Stein CV uses ridge penalty $0.25$ (degree 1) and $0.10$ (degree 2 in $u$-space).

= Appendix B: Verification Suite Summary

All 12 double-precision tests pass (uncapped $R = 256$ checks assert $max |z| < 3.5$, detecting gross bias rather than proving exact zero bias):
- *Streaming weights:* Exact match ($< 10^(-12)$) against brute-force trajectory double sums across $(L, k, m) in {(1,0,5), (1,3,12), (3,0,5), (3,2,10), (3,6,15), (7,2,5), (7,5,20)}$.
- *Reflection-maximal fidelity:* On a flat-interior 1D target, $x = y$ stays identical; at gap $10^(-3)$, reflection matches $y - z$ to $< 10^(-14)$; at $norm(beta)_2 = 5 times 10^(-13)$ with $W = 1 - 10^(-13)$, the step reflects instead of forcing coincidence; at $norm(beta)_2 = 5 times 10^(-200)$, $e$ keeps unit norm.
- *Support and stationarity:* Half-space truncated 2D normal ($x_1 > 0$) achieves $100%$ uncapped coalescence ($tau_50 = 7.0$, $max |z| = 1.11$); $N = 4096$ stationary pairs on rotated 6D Gaussian ($kappa = 50$, imperfect $S$) over 8 coupled steps give $max |z_"mean"| = 0.62$.
- *Uncapped $R = 256$ targets:* Rotated 10D Gaussian ($kappa = 10^3$) passes $EE[X]$ and $EE[X^2]$ at $L = 1$ ($tau_50 = 8.0$, $max |z_"mean"| = 2.07$, $max |z_"sq"| = 1.07$) and $L = 5$ ($tau_50 = 14.0$, $2.20$, $1.48$); $+4$-SD shifted 6D Gaussian ($kappa = 25, k = 5, m = 25, L = 4$) gives $tau_50 = 10.0, max |z| = 0.95$; 6D Student-$t$ ($nu = 6, L = 5$) gives $tau_50 = 12.0, max |z| = 1.23$.
- *QTM and Stein CV:* Permuted 10D Rosenbrock recovers $5\/5$ parent-before-child pairs, round-trip inversion $3.55 times 10^(-15)$, and $0.00$ autodiff $log |det J_Phi|$ error; uncapped 10D Rosenbrock ($L = 10$) passes for fitted ($tau_50 = 31.5, max |z| = 2.52$) and perturbed ($tau_50 = 37.0, max |z| = 0.97$) maps; 10D Gaussian Stein CV passes for $C_"cv"$ ($tau_50 = 13.0, max |z| = 1.43$) and $0.7 C_"cv"$ ($tau_50 = 14.0, max |z| = 2.09$).
