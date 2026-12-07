#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Euclidean Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) struggle on posteriors with strongly varying curvature, such as hierarchical funnels and nonlinear ridges. Existing remedies require high-level generative syntax, costly per-step metric adaptation, or expensive variational flows. We present a compiler-pass reparameterization pipeline that inspects traced automatic-differentiation graphs of target log-densities containing exponential-family scales or axis-aligned quadratic ridges. Before sampling, a frozen compilation phase composes three layers into a global $C^2$-diffeomorphism: graph taint analysis with second-order probing for partial non-centering, depth-1 quadratic ridge flattening from third- and fourth-order derivatives under an accept/reject gate, and symmetric square-root Laplace whitening with a score-discrepancy gate and tiered warmup. Freezing the map before sampling preserves exact post-warmup target invariance for Euclidean NUTS without per-step adaptation overhead. Across eleven benchmarks charging all compilation and warmup evaluations to total cost, the pipeline matches diagonal NUTS on non-centered Eight Schools, improves bulk effective sample size per 1,000 gradients by 5.1x to 157x over converged diagonal baselines, and resolves four funnels where baselines fail. On two real-world models, dense NUTS remains slightly more efficient per sampling gradient after warmup.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "NUTS",
    "Automatic Reparameterization",
    "Partial Non-Centering",
    "Compiler Passes",
    "Measure Transport",
  ),
  bib-path: "/07-compiler-reparam-hmc/manuscript/references.bib",
)

#show figure: set block(breakable: true)

= Introduction

Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc @betancourt2017conceptual and the No-U-Turn Sampler (NUTS) @hoffman2014nuts power Stan @carpenter2017stan, NumPyro @phan2019numpyro, and BlackJAX @cabezas2024blackjax. Euclidean HMC uses a constant mass matrix, which fails when local curvature varies by orders of magnitude across the typical set, as in centered hierarchical funnels @neal2003slice @betancourt2015hamiltonian or curved ridges. A single step size cannot resolve both narrow necks and wide tails, causing divergent transitions, low effective sample size (ESS), and biased tails.

Existing remedies carry clear trade-offs. Partial non-centering theory @roberts1997updating @papaspiliopoulos2003noncentered @papaspiliopoulos2007general @yu2011center underpins SlicStan @gorinova2019slicstan, VIP @gorinova2020automatic, and Pyro/NumPyro effect handlers @bingham2019pyro @phan2019numpyro, but all require a generative AST with explicit location-scale primitives and cannot inspect compiled log-density callables or flatten ridges. Riemannian HMC @girolami2011riemann @betancourt2013general @brofos2021evaluating adapts a metric tensor at every leapfrog step at $O(d^3)$ cost, while Delayed Rejection HMC @modi2024delayed, autoMALA @bironlattes2024automala, and WALNUTS @bourabee2025walnuts pay ongoing per-step sub-stepping overhead. Triangular transport @marzouk2016sampling @parno2018transport @baptista2024representation and NeuTra @hoffman2019neutra @gabrie2022adaptive spend $10^3$ to $10^5$ variational gradients learning structure already visible in the computation graph and risk distorting funnel tails. Linear preconditioners like Pathfinder @zhang2022pathfinder and Fisher-divergence adaptation in `nutpie` @seyboldt2026fisher whiten PosteriorDB targets well @magnusson2025posteriordb, yet affine maps cannot flatten state-dependent funnel or ridge curvature.

We inspect the traced automatic-differentiation graph (`jaxpr`) @frostig2018compiling of a JAX log-density callable targeting axis-aligned exponential-family scales and axis-aligned quadratic ridges near the origin. In a frozen Phase 1 before sampling, the compiler composes a global $C^2$-diffeomorphism $T = T_"nc" compose T_"flat" compose T_"aff" : RR^d -> RR^d$ with closed-form inverse and log-Jacobian: (i) graph taint analysis and second-order probing for Laplace-anchored partial non-centering, (ii) depth-1 quadratic ridge flattening under an accept/reject gate, and (iii) symmetric square-root Laplace whitening with a score-discrepancy gate and tiered warmup. Phase 2 runs Euclidean NUTS in $z = T^(-1)(theta)$ with no per-step adaptation overhead and post-warmup target invariance. We evaluate the pipeline across 11 benchmarks under total-cost accounting (charging every Phase-1 AD call, probe, optimizer step, Hessian, and warmup gradient), a matched warmup ablation, and a 4-engine comparison against `nutpie`, `CmdStan`, and `BlackJAX`.

= Method and Theoretical Guarantees

Let $pi(theta) prop exp(ell(theta))$ be a smooth target on $RR^d$ (the Linespots Beta GLMM is piecewise smooth due to interior clipping). Phase 1 builds a frozen map $T : RR^d -> RR^d$ from flattened coordinates $z$ to target coordinates $theta = T(z)$:
$
  theta = T(z) = (T_"nc" compose T_"flat" compose T_"aff")(z),
  quad z mapsto^(T_"aff") w mapsto^(T_"flat") u mapsto^(T_"nc") theta.
$ <eq:comp>

#theorem(title: "Diffeomorphism Invariance and Phase Separation")[
  Suppose $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^2$-diffeomorphisms from $RR^d$ onto $RR^d$ frozen at the end of Phase 1. Define the pullback log-density
  $
    ell_z(z) = ell(T(z)) + log |det D T(z)|,
  $
  where $log |det D T(z)| = log |det D T_"aff"(z)| + log |det D T_"flat"(T_"aff"(z))| + log |det D T_"nc"(T_"flat"(T_"aff"(z)))|$.
  Then any Markov kernel $K$ leaving $pi_z(d z) prop exp(ell_z(z)) d z$ invariant induces stationary distribution $T_\# pi_z = pi$ on $RR^d$, with no diminishing-adaptation condition needed.
]

Proofs appear in Appendix A. Stationarity applies to the post-warmup kernel $K$ at $O(d^2)$ deterministic map cost per step; ergodicity still depends on regularity of $ell_z$.

== Pass 1: Computation-Graph Taint Analysis and Partial Non-Centering

Pass 1 traces `jaxpr` @frostig2018compiling at $theta = 0$ (0 target gradients). If no scale primitive (`exp`, `exp2`, `expm1`, `pow`) appears directly or in nested sub-expressions (e.g., JIT-wrapped `softplus`), Pass 1 exits with $T_"nc" = "Id"$ at zero cost. Otherwise, it builds a subgraph returning all non-literal inputs of scale-invoking equations and runs one reverse-mode subgraph gradient at $x_"probe" = 0.13 bold(1)$ (1 metered subgraph AD call), pruning zero-gradient coordinates. This single-point probe can miss stationary dependencies (e.g., $-exp((x_0 - 0.13)^2 + x_1) - ||x||^2$ drops $x_0$). On 47D Linespots Beta GLMM, tainting narrows 47 coordinates to 3 ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$) in 1 call; on 10D `softplus` and $10^(v/2)$ funnels, it isolates coordinate 0; on log-link GLMs like Bodyfat Gamma, the exponential touches all 15 coordinates, so Phase 1 spends 27 Hessians (999 gradient equivalents) before disabling Pass 1.

For a centered group with log-scale parent $theta_k$, optional location parent $theta_m$ (weight $c_(i m)$), and child $theta_i$ having diagonal precision $P_(i i)(theta) = -(partial^2 ell)/(partial theta_i^2)(theta) = A_i exp(-2 alpha_i theta_k) + B_i$, probing $P(t e_k)$ at $t in {-2, -1, 0, +1}$ cancels $B_i$ in consecutive differences $Delta_i(t) = P_(i i)(t e_k) - P_(i i)((t+1) e_k) = A_i (1 - e^(-2 alpha_i)) e^(-2 alpha_i t)$. Under this assumed form, $r_i = Delta_i(-2)/Delta_i(-1) = Delta_i(-1)/Delta_i(0) = e^(2 alpha_i)$ yields $alpha_i = 1/2 log r_i$, $A_i = Delta_i(-1)/(e^(2 alpha_i) - 1)$, and $B_i = max(P_(i i)(0) - A_i, 0)$. Exact-exponential candidates require $r > 1.15$, $|log r_1 - log r_2| <= 0.05$, and $alpha_i in [0.15, 3.0]$ (snapped to $\{0.5, 1, 1.5, 2\}$ within $10^(-3)$), capped at 8. For sub-exponential links like $"softplus"(v)$, a fallback triggers when $r_1 > 2.0$, $r_2 > 1.5$, $r_1 >= r_2$, and $|log r_1 - log r_2| <= 0.35$, setting $alpha_i = 1/2 log r_2$. Location hubs require at least 3 children, 2 negative couplings in $P(-2 e_k) - P(-1 e_k)$, and coupling magnitude $> 1.5$ times the median, with $c_(i m) = -(P_(i m)(-2 e_k) - P_(i m)(-1 e_k)) / Delta_i(-2)$ snapped to $plus.minus 1$ within $0.02$.

#theorem(title: "1D Diagonal Curvature-Stationarity Partial Non-Centering")[
  Let child $theta_i$ have local diagonal precision $P_(i i)(theta) = A_i e^(-2 alpha_i theta_k) + B_i$ with $A_i > 0, B_i >= 0$, depending on $theta$ only through $theta_k$. Under the partial non-centering bijection
  $
    theta_i = c_(i m) u_m + exp(lambda_i (u_k - c_k)) u_i,
    quad theta_k = u_k, quad theta_m = u_m,
  $ <eq:pnc>
  centered at $c_k in RR$, the transformed diagonal precision $tilde(P)_(i i)(u) = -(partial^2 ell_u)/(partial u_i^2)$ satisfies
  $
    lr((partial log tilde(P)_(i i))/(partial u_k) |)_(u_k = c_k) = 0
    quad <==> quad
    lambda_i^* = alpha_i (A_i e^(-2 alpha_i c_k)) / (A_i e^(-2 alpha_i c_k) + B_i) in [0, alpha_i].
  $ <eq:lambda_opt>
]

Theorem 2 governs only $tilde(P)_(i i)$ at $u_k = c_k$ (not off-diagonal couplings), and @eq:pnc applies full location weight $c_(i m)$ regardless of $lambda_i$ (unlike @papaspiliopoulos2007general). Still, $f_i = A_i e^(-2 alpha_i c_k) / (A_i e^(-2 alpha_i c_k) + B_i)$ tracks Bayesian shrinkage: data-poor children move toward $lambda_i^* -> alpha_i$ while data-rich children stay centered ($lambda_i^* -> 0$), relying on the origin lying near the mode for non-Gaussian likelihoods.

To avoid joint-MAP collapse ($tau -> 0$ centered, $tau -> infinity$ non-centered), Pass 1 anchors $c_k$ by maximizing the diagonal-block Laplace-marginalized objective in fully non-centered coordinates via L-BFGS-B (60-iteration cap; 35 or 100 in other Phase-1 fits, without requiring strict convergence),
$
  ell_"marg"(u) = ell_"full_nc"(u) - 1/2 sum_i log(A_i + B_i e^(2 alpha_i u_(k(i)))),
$ <eq:marg>
and clips $c_k in [-4, 4]$. Scale parents with marginal Laplace SD $alpha_k sigma_k < 0.20$ are gated off. Remaining children drop out if $f_i < 0.08$, snap to $lambda_i = alpha_i$ if $f_i > 0.80$, and otherwise set $lambda_i = alpha_i f_i$ (exercised only on Linespots, $lambda in [0.12, 0.21]$). When centered or partial children remain ($lambda_i < alpha_i$), the diagonal volume penalty stays active during Phase-1 mode/Hessian estimation for Pass 2b (and Pass 2a's check alongside unpenalized $nabla ell_u$); Phase 2 always targets the unpenalized pullback. The inverse is $u_i = exp(-lambda_i (theta_k - c_k)) (theta_i - c_(i m) theta_m)$ with $log |det D T_"nc"(u)| = sum_i lambda_i (u_(k(i)) - c_(k(i)))$. Float64 stability safeguards appear in Appendix B.

== Pass 2a: Third/Fourth-Order Ridge Flattening with Depth-1 Safety

For $d > 40$ (Linespots, 100D Gaussian), Pass 2a exits immediately. For $2 <= d <= 40$, a 3-gradient score-nonlinearity test around $u^*$ skips Pass 2a when the relative score residual is below $0.25$. Otherwise, Pass 2a screens $T_(i, j, j) = -(partial^3 ell_u)/(partial u_j^2 partial u_i)(u^*)$ via centered second differences ($h = 10^(-4)$, $2 d$ gradients), selects asymmetric edges $j -> i$ with $|T_(i, j, j)| > 5 (|T_(j, i, i)| + 10^(-3))$ and $|T_(i, j, j)| / (2 P_(i i)) > 0.15$, and extracts $q$ via nested directional AD. To block spurious shears on hierarchical models, a Pass-2a accept/reject gate forbids Pass-1 scale parents ($j in cal(S)_"scale" subset.eq cal(S)_"exp"$) from acting as ridge parents and requires the edge set $E$ to strictly reduce ($rho_"multi"^("after") < 0.95 rho_"multi"^("before")$) a permutation-equivariant multi-direction score discrepancy $rho_"multi"$ in whitened $z$-space at $plus.minus u_bold(1)$ and $plus.minus 1.5 e_p$ ($p$ over parents in $E$). On rejection, $T_"flat" = "Id"$.

#proposition(title: "Local Third/Fourth-Order Ridge Recovery and Unit Jacobian")[
  Suppose $-ell_u(u) = b (u_c - q u_p^2)^2 + R(u)$ near $u^*$, with $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$, $(partial^4 R)/(partial u_p^4)(u^*) = 0$, and $T_(c, p, p)(u^*) = -4 b q != 0$. Then $T_(c, p, p) = -4 b q$ and $Q_(p, p, p, p) = -(partial^4 ell_u)/(partial u_p^4) = 24 b q^2$, so $q = -Q_(p, p, p, p) / (6 T_(c, p, p))$ independently of $b$. For $m > 1$ children with constant $b_r q_r^2$, $q_r = -Q_(p, p, p, p) / (6 m T_(c_r, p, p))$ recovers each $q_r$. Independently of exactness (after clipping $hat(q) in [-5, 5]$ and dropping $|hat(q)| <= 0.15$), for any acyclic edge set $E$ assigning at most one parent $p(c)$ per child $c$, $u_c = w_c + hat(q)_(p(c) -> c) u_(p(c))^2$ has unit triangular Jacobian ($log |det D T_"flat"| = 0$) and $O(d)$ inverse $w_c = u_c - hat(q)_(p(c) -> c) u_(p(c))^2$. Capping $E$ at DAG depth 1 bounds total degree by 2 and prevents $2^L$ overflow.
]

== Pass 2b and Pass 3: Symmetric Whitening, Score Gate, and Tiered Warmup

Pass 2b finds $w^*$ via L-BFGS-B (100-iteration cap; 100D Gaussian and Linespots hit 105 and 111 evaluations), clips eigenvalues of $P = -1/2 (H(w^*) + H(w^*)^T)$ to $[max(10^(-4), 10^(-6) lambda_"max"), 10^8]$ (silently clipping indefinite Hessians), and forms the order-independent symmetric square root
$
  S = V "diag"(lambda_j^(-1/2)) V^T,
  quad w = T_"aff"(z) = w^* + S z,
  quad log |det D T_"aff"(z)| = -1/2 sum_(j=1)^d log lambda_j.
$
On non-centered hierarchical models with heavy-tailed scale priors (e.g., non-centered Eight Schools), joint MAP inflates the log-scale mode and over-shrinks standardized effects. Pass 3 probes $nabla ell_z(z)$ at $0$ and $plus.minus u_bold(1)$ ($u_bold(1) = bold(1)/sqrt(d)$, 3 gradients) against the standard-normal score $-z$:
$
  rho_"aff" = sqrt(1/2 sum_(s in {-1, +1}) ||nabla ell_z(s u_bold(1)) - nabla ell_z(0) + s u_bold(1)||_2^2).
$ <eq:rho_aff>
An exact Gaussian gives $rho_"aff" = 0$, but the converse fails: on $ell(x) = -||v||^2/2 - 10^4 (v_1 - v_2)^4$ ($v = x - (2, 2)$), the quartic term vanishes along $plus.minus u_bold(1)$, giving $rho_"aff" = 0$ and selecting $W = 150$. Subtracting $nabla ell_z(0)$ also hides constant offsets, and $||u_bold(1)||_2 = 1 != sqrt(d)$. We therefore treat Pass 3 as an empirical gate: keep $T_"aff"$ when $rho_"aff" <= 0.40$ and either $kappa(P) >= 2.0$ or $||w^*||_2 / sqrt(d) >= 0.5$, else set $T_"aff" = "Id"$. Warmup uses $W = 150$ when $T_"aff"$ is active with $rho_"aff" <= 0.10$, and $W = 400$ otherwise; when $T = "Id"$, the sampler bypasses the wrapper.

#proposition(title: "Conditional Permutation Equivariance")[
  Let $Pi$ be any $d times d$ permutation matrix and $tilde(ell)(tilde(theta)) = ell(Pi^T tilde(theta))$. If (i) $d <= 64$ (full-axis screening rather than fixed Rademacher probes) and (ii) Passes 1 and 2a make tie-free equivariant selections ($tilde(T)_"nc"(Pi u) = Pi T_"nc"(u)$, $tilde(T)_"flat"(Pi w) = Pi T_"flat"(w)$), then in exact arithmetic (tested to $10^(-6)$ under iteration-capped L-BFGS-B), Pass 2b and Pass 3 preserve permutation equivariance: $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ and $T_(tilde(ell))(Pi z) = Pi T_ell(z)$.
]

Equivariance breaks on ties (e.g., $ell(x, y, c) = -(x^2 + y^2)/2 - 4(c - x^2 - y^2)^2$) and for $d > 64$ (6 fixed-seed Rademacher probes); the pipeline also lacks translation, scale, and rotation equivariance (rotating Rosenbrock by 10 degrees or using $y = x^3$ triggers Pass-2a fallback, and rescaling data by $0.01$ or $100$ pushes anchors toward $[-4, 4]$). By Theorem 1, $T_\# pi_z = pi$ still holds unconditionally.

#algorithm(title: "Compiler-Pass Reparameterization Pipeline")[
  *Input:* Traceable JAX log-density callable, dimension $d$. \
  *Phase 1 (Frozen Compilation; all gradient evaluations metered):*
  + Trace `jaxpr` at $0$. If no scale primitive (`exp`, `exp2`, `expm1`, `pow`) exists, set $T_"nc" = "Id"$ (0 grads); else run 1-pass nested subgraph taint analysis to find candidates $cal(S)_"exp"$.
  + Probe $P(t e_k)$ at $t in {-2, -1, 0, +1}$ for $k in cal(S)_"exp"$; extract $(alpha_i, A_i, B_i, c_(i m))$ (with sub-exponential fallback), maximize @eq:marg for $(c_k, sigma_k)$, gate by $alpha_k sigma_k >= 0.20$, and build $T_"nc"$ via @eq:lambda_opt.
  + Compute mode $u^*$ and Hessian $H_u$ of $ell_u$ (Laplace-penalized if centered/partial children remain).
  + For $d <= 40$, run 3-grad nonlinearity gate; if triggered, screen depth-1 ridges forbidding Pass-1 scale parents ($p in.not cal(S)_"scale"$), fit $q = -Q_(p,p,p,p)/(6 T_(c,p,p))$, and accept $T_"flat"$ only if it lowers $rho_"multi"$ at $plus.minus u_bold(1)$ and $plus.minus 1.5 e_p$.
  + Fit symmetric whitening $T_"aff"(z) = w^* + S z$; evaluate $rho_"aff"$ @eq:rho_aff. Gate off $T_"aff"$ if $rho_"aff" > 0.40$ (or $kappa(P) < 2$ and $||w^*||_2/sqrt(d) < 0.5$). Freeze $T$ and set $W = 150$ if $T_"aff"$ is active with $rho_"aff" <= 0.10$, else $W = 400$.
  *Phase 2 (Sampling):* Run Euclidean NUTS ($W$ warmup steps) on $ell_z(z) = ell(T(z)) + log |det D T(z)|$; return $theta = T(z)$.
]

= Experimental Setup

A 17-test float64 verification suite (Appendix B) confirms invertibility ($<= 10^(-13)$), analytical vs. `jax.jacfwd` log-Jacobians ($<= 10^(-11)$), target invariance ($<= 10^(-11)$), tie-free permutation equivariance ($<= 10^(-6)$), multi-parent detection, identity bypass, and diagnostic accounting.

We compare four `BlackJAX` (v1.7.1, JAX v0.12.1, CPU float64) samplers across 3 seeds, 4 chains, and 600 post-warmup draws (7,200 draws total, target acceptance 0.8; reported ratios are ratios of 3-seed means): *NUTS (Diag)* ($W = 400$), *NUTS (Dense)* ($W = 400$), *Laplace + NUTS* (ungated $T_"aff"$ alone, $W = 400$, diagonal mass), and *Compiler-Reparam + NUTS* (tiered $W in {150, 400}$, diagonal mass; bypasses wrapper on $T = "Id"$). Baselines use $W = 400$ (below Stan's 1,000-step default, without Pathfinder init). Initialization is asymmetric: each sampler draws from $cal(N)(0, 0.25 I)$ in its own input space ($z$-space near the Phase-1 mode vs. raw unconstrained space).

Total-cost accounting charges every Phase-1 evaluation in weighted gradient equivalents (1 value/grad = 1, 1 subgraph AD = 1, 1 directional AD = 4, 1 Hessian or trace-Hessian gradient = $2 d$, a lower bound for third-order trace-Hessians; raw counts are also logged) plus warmup initializations (4/seed) and leapfrog steps, once per 4-chain seed. Wall times include init, XLA JIT (3 to 5 s constant on fast runs), adaptation, sampling, and inverse mapping. Diagnostics follow @vehtari2021rank: average-tie rank normalization, folded split-$hat(R)$ ($<= 1.01$), bulk-ESS capped at $10 C N$ (allowing antithetic chains to exceed $C N$, e.g. 4,828 from 2,400 draws on Bodyfat at $W = 400$), and 5%/95% tail-ESS. Ratios over non-converged baselines ($hat(R) > 1.01$ or NaN) reflect baseline failure under the fixed budget.

The 11 benchmarks (details in Appendix B) span: *6 synthetic pathologies* (10D/20D Neal's funnel, 12D mixed funnel, 100D two-parent mixed funnel, 10D block Rosenbrock $b = 50$, 100D rotated Gaussian $kappa = 10^4$; four lie inside the compiler's exact map family); *3 PosteriorDB models* @magnusson2025posteriordb (centered/non-centered Eight Schools $d = 10$, BLR $d = 6$, scored against reference moments); and *2 real-world models* without reference posteriors (47D Linespots Beta GLMM with $N = 480$, 32 projects, 8 languages; 15D Bodyfat Gamma-log GLM with $N = 249$, 13 collinear predictors).

= Results

== Compiler Pass Behavior

@tab:passes reports pass activations, $rho_"aff"$, warmup tiers, and Phase-1 costs across all 11 targets (117 to 1,957 compile gradient equivalents, 0.44 to 4.23 s). Graph inspection skips Pass 1 at zero cost on 100D Gaussian and 10D Rosenbrock; the $d > 40$ guard skips Pass 2a on 100D Gaussian and 47D Linespots. Pass 1 selectively non-centers only data-poor groups on 12D mixed funnel (5/10, $lambda = 1.00$), isolates the 2 scale parents out of 100 on the 100D two-parent funnel (88 data-poor non-centered, 8 data-rich centered), and isolates 3/47 coordinates on Linespots ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$), applying partial non-centering ($lambda in [0.12, 0.21]$) to 7/8 languages while keeping all 32 projects and Java (120 rows) centered. Pass 3 separates non-centered Eight Schools ($rho_"aff" = 0.549 > 0.40$, gated to identity) from the other 10 targets ($rho_"aff" in [0.000, 0.344]$), choosing $W = 150$ on 8 targets and $W = 400$ on Linespots and centered Eight Schools.

#figure(
  text(size: 8.0pt)[#set par(leading: 0.48em); #include "../results/tables/table1_compiler_passes.typ"],
  caption: [Compiler pass activations, Pass-3 discrepancy $rho_"aff"$, warmup tier $W$, and metered Phase-1 gradient/wall-time costs across all 11 targets.],
) <tab:passes>

== Total-Cost and Sampling-Phase Efficiency

@fig:bulk, @tab:main, and @tab:acc report 3-seed total-cost efficiency, accuracy, divergences, and wall time across all 11 targets.

#figure(
  image("../results/figures/fig1_ess_per_1k_grads.svg", width: 80%),
  caption: [Total-cost-accounted minimum rank-normalized split bulk-ESS per 1,000 total gradients (mean +/- SD across 3 seeds, log scale), charging all Phase-1 probes, Hessians, optimizer steps, and warmup gradients.],
) <fig:bulk>

*Hierarchical funnels.* Diagonal and dense NUTS fail on 10D and 20D Neal's funnel ($hat(R) in [1.126, 1.545]$), and Laplace NUTS collapses ($hat(R) = 2.785$ in 10D; NaN in 20D). Compiler-Reparam + NUTS reaches 100.90 (10D) and 93.44 (20D) bulk ESS/1k with 0 divergences and $hat(R) <= 1.006$ (large max SD errors 0.371 and 0.752 reflect infinite-kurtosis variance of $v ~ cal(N)(0, 9)$, not bias). On 12D mixed funnel, selective partial non-centering achieves 92.55 bulk ESS/1k (9.5x diagonal, 9.0x dense, 4.9x Laplace). On 100D two-parent funnel, all baselines fail ($hat(R) in [1.388, 3.545]$), while Compiler-Reparam reaches 56.50 bulk ESS/1k (29.12 tail, $hat(R) = 1.012$, 3 residual divergences) in 7.10 s.

*Ridges and anisotropy.* On 10D Rosenbrock, Pass 2a recovers all 5 edges ($q = 1.0000$) in 117 compile grads, reaching 108.78 bulk ESS/1k (0 divergences, 157x diagonal, 259x dense) and cutting max $|z|$ error from 0.100 to 0.032 (Laplace diverges: 535 divergences, $hat(R) = 1.611$). On 100D rotated Gaussian ($kappa = 10^4$), Pass 2b whitening plus $W = 150$ yields 62.39 bulk ESS/1k in 3.15 s (54.6x diagonal, 10.9x dense gradients, 8.4x wall time).

*PosteriorDB, Pass-2a gate fix, and scale-link variations.* On centered Eight Schools, diagonal NUTS suffers 220 divergences ($hat(R) = 1.144$) and Laplace fails ($hat(R) = 2.650$). Without the Pass-2a accept/reject gate (as tabulated in @tab:main and @tab:acc), Compiler-Reparam reaches 10.88 bulk ESS/1k (13.2x dense, $hat(R) = 1.006$, max $|z| = 0.061$) but retains 153 divergences from a spurious shear ($q = -2.85$) on $log tau$. Enabling the Pass-2a gate removes that shear ($rho_"aff" = 0.317$, 224 compile grads), cutting divergences from 153 to 2 (0, 2, 0) and raising bulk ESS/1k 3.7x to 40.24 (tail 27.72, $hat(R) = 1.004$, max $|z| = 0.037$, max SD error 0.073), beating diagonal NUTS on hand-coded non-centered Eight Schools (32.69). Under the same gate, 10D Rosenbrock still accepts all 5 edges ($rho_"multi": 72.753 -> 0.000$, 143 compile grads, 108.65 bulk ESS/1k, 0 divergences). On two 10D syntax-variation funnels (3 seeds), power-law $10^(v/2)$ recovers $lambda = 1/2 log 10 = 1.151$ and reaches 95.87 bulk ESS/1k (0 divergences, $hat(R) = 1.006$) vs. 0.02 ($hat(R) = 1.823$) for diagonal NUTS; nested $"softplus"(v)$ triggers the curvature fallback ($lambda = 0.641$, Pass 3 gating $T_"aff"$ off at $rho_"aff" = 0.729$) and raises bulk ESS/1k 19x from 0.16 (86 divergences, $hat(R) = 1.404$) to 3.02 (57 divergences, $hat(R) = 1.024$), with residual divergences because an exponential map cannot match softplus's linear positive tail. On non-centered Eight Schools (paired control), Pass 3 disables $T_"aff"$ ($rho_"aff" = 0.549$), matching diagonal NUTS at 32.55 vs. 32.69 bulk ESS/1k (0.996x, avoiding Laplace's 12.91 regression), though compilation lowers local throughput (134.9 vs. 174.3 ESS/s). On 6D BLR, Laplace whitening plus $W = 150$ yields 136.13 bulk ESS/1k (24.1x diagonal, 24.8x dense, which failed to adapt in 400 steps), while compilation makes wall time slower (5.25 s vs. 2.72 to 3.10 s).

*Real-world models and sampling-phase efficiency.* On 47D Linespots Beta GLMM, naive Laplace collapses ($hat(R) = 2.335$), whereas Compiler-Reparam ($W = 400$, partial non-centering on 7 languages) achieves 23.57 bulk ESS/1k in 10.80 s (5.1x diagonal, 2.7x dense gradients, 6.7x wall time) with 17 residual divergences (vs. 0 diagonal, 30 dense). On 15D Bodyfat Gamma ($rho_"aff" = 0.047$), Compiler-Reparam reaches 124.03 bulk ESS/1k (0 divergences, 6.65 s), beating diagonal (17.2x) and dense NUTS (1.7x) in total gradients but trailing dense (863.9 vs. 428.8 ESS/s) and Laplace (1,113.9 ESS/s, 158.17 ESS/1k) in wall time. Crucially, @tab:sampling shows that after warmup, dense NUTS beats Compiler-Reparam per sampling gradient on both real-world targets (0.90x on Linespots, 0.88x on Bodyfat), so total-cost gains invert on longer chains; on affine-only targets, $W = 150$ is also 15% to 39% less efficient per sampling gradient than ungated Laplace at $W = 400$.

#figure(
  text(size: 8.2pt)[#table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 5pt, y: 3pt),
    table.hline(stroke: 1.0pt),
    table.header([*Target*], [*Compiler*], [*NUTS (Dense)*], [*Laplace + NUTS*], [*Compiler / Dense*], [*Total-Cost Ratio*]),
    table.hline(stroke: 0.6pt),
    [`linespots_beta_glmm`], [41.2], [45.9], [fails], [0.90x], [2.7x],
    [`bodyfat_gamma`], [168.8], [192.0], [279.0], [0.88x], [1.7x],
    [`ill_cond_gaussian_100d`], [79.9], [59.3], [107.8], [1.35x], [10.9x],
    [`blr`], [175.7], [9.5], [206.9], [18.5x], [24.8x],
    [`mixed_hierarchical_funnel`], [119.3], [37.0], [33.6], [3.2x], [9.0x],
    table.hline(stroke: 1.0pt),
  )],
  caption: [Sampling-phase efficiency (min bulk ESS per 1,000 sampling gradients) vs. total-cost ratio against NUTS (Dense) at 600 sampling draws.],
) <tab:sampling>

#figure(
  text(size: 7.4pt)[#set par(leading: 0.42em); #include "../results/tables/table2_main_benchmarks.typ"],
  caption: [Full 3-seed total-cost-accounted results across 11 targets and 4 samplers (4 chains, 600 draws/seed; baselines $W = 400$, Compiler-Reparam tiered $W$). `(inv)` marks invalid or constant coordinates.],
) <tab:main>

#figure(
  text(size: 7.4pt)[#set par(leading: 0.40em); #include "../results/tables/table3_accuracy_and_realworld.typ"],
  caption: [Distributional accuracy against PosteriorDB or analytic reference moments (omitting Laplace + NUTS and mixed funnels) alongside real-world efficiency (no reference posterior).],
) <tab:acc>

== Matched Warmup-Budget Ablation

@tab:ablation separates geometric gains from $W = 150$ warmup reductions across five Tier-1 targets. On 10D Neal's funnel and 10D Rosenbrock, Laplace NUTS fails at both budgets (0.01 to 0.02 bulk ESS/1k), while Compiler-Reparam succeeds at $W = 400$ (81.54 and 93.82) and gains 16% to 24% more at $W = 150$. On the three affine-only targets (100D Gaussian, BLR, Bodyfat Gamma), matched-budget Compiler-Reparam and Laplace match after probing overhead: BLR's gain over default Laplace ($W = 400$) comes from $W = 150$ (Laplace reaches 140.19 at $W = 150$), and on Bodyfat Gamma $W = 400$ favors bulk ESS/1k while $W = 150$ favors tail ESS/1k.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.40em); #include "../results/tables/table4_warmup_ablation.typ"],
  caption: [Matched warmup-budget ablation ($W = 150$ vs. $W = 400$) separating geometric gains from warmup reductions across five Tier-1 targets (3 seeds).],
) <tab:ablation>

== Head-to-Head Comparison with CmdStan, nutpie, and BlackJAX

We compared `nutpie` 0.16.11 (Fisher-divergence diagonal NUTS via BridgeStan 2.9.0), `CmdStan` 2.40.0 (diagonal via `cmdstanpy` 1.3.2), `BlackJAX` 1.7.1 (JAX 0.11.1 CPU float64), and Compiler-Reparam HMC (predating the Pass-2a gate) on an idle AMD EPYC 7B12 VM (2 vCPUs, 12 GB RAM, 4 chains, 3 seeds, 600 draws, target acceptance 0.8; Stan-vs-JAX parity $|Delta ell| <= 4.0 times 10^(-5)$; @tab:cmdstan). Cross-backend wall times confound runtime with geometry (on Bodyfat Gamma, `BlackJAX` and `nutpie` match in gradient efficiency yet differ 3.6x in ESS/s), and `BlackJAX` logged 4.6x higher warmed time on the paired NC Eight Schools control despite identical draws; only bulk ESS/1kG and like-for-like JAX comparisons are unconfounded.

Compiler-Reparam HMC leads in total-cost bulk ESS/1kG on all five non-trivial geometries (3.68x to 512x) and in warmed throughput on 5 of 6 targets (3.85x to 273x), tying `nutpie` on NC Eight Schools in ESS/s (1.06x). Three caveats remain: `nutpie` beats our diagonal fallback on NC Eight Schools in gradient efficiency (50.22 vs. 38.03 bulk ESS/1kG, 0.76x); Compiler-Reparam retains 13 divergences on Linespots ($hat(R) = 1.012$) and 271 on centered Eight Schools ($hat(R) = 1.017$, pre-Pass-2a gate); and Stan/`nutpie` C++ builds amortize across datasets whereas Phase 1 reruns per posterior, so Phase 1 + warmed sampling loses to warmed `BlackJAX` on 3 of 6 targets.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.43em); #include "../results/tables/table5_cmdstan_comparison.typ"],
  caption: [4-engine NUTS comparison on an idle AMD EPYC 7B12 VM (2 vCPUs, 4 chains, 3 seeds, 600 draws). Warmed time excludes compilation (`nutpie`: 15.63 to 24.34 s; `CmdStan`: 7.73 to 15.58 s; `BlackJAX` JIT: 5.75 to 9.19 s; Compiler-Reparam: 2.15 to 16.26 s Phase 1 + 5.80 to 9.55 s JIT); bulk ESS/1kG charges all Phase-1, warmup, and sampling gradients.],
) <tab:cmdstan>

= Discussion, Limitations, and Conclusion

Inspecting traced AD graphs enables automatic geometric reparameterization for log-densities with axis-aligned exponential-family scales or quadratic ridges. Freezing a composed Phase-1 diffeomorphism ($T_"nc" compose T_"flat" compose T_"aff"$) lets Euclidean NUTS match diagonal NUTS on non-centered Eight Schools (1.00x), improve total-cost bulk ESS/1k by 5.1x to 157x over converged diagonal baselines (1.7x to 259x over converged dense NUTS) on 600-draw chains, and resolve four funnel targets where baselines fail under $W = 400$ (reaching 40.24 ESS/1k on centered Eight Schools with the Pass-2a gate). Against `nutpie`, `CmdStan`, and `BlackJAX`, it leads on 5 of 6 targets in gradient efficiency (3.68x to 512x) and warmed throughput (3.85x to 273x).

Five limitations bound these gains: (1) *sampling-phase and residual-divergence limits* (after warmup, dense NUTS beats Compiler-Reparam per sampling gradient on Linespots at 0.90x and Bodyfat at 0.88x; affine-only gains stem from Laplace whitening and $W = 150$; residual divergences remain on Linespots and 100D funnel; VM runs predate the Pass-2a gate; full per-pass ablations remain open); (2) *finite probes and thresholds* ($rho_"aff" = 0$ does not certify Gaussianity, point-probe tainting misses stationary inputs at $0.13 bold(1)$, equivariance breaks on ties or $d > 64$, and thresholds including $0.40$ were tuned on the 11 benchmarks with no held-out PosteriorDB sweep); (3) *structural scope* (despite $10^(v/2)$ and `softplus` support, the pipeline lacks translation, scale, and rotation equivariance; rotated or cubic ridges, rescaled units, depth $L >= 2$ chains, ridges in $d > 40$, and multimodality require spline maps @baptista2024representation or multi-modal samplers); (4) *scaling and overhead* (exact $d times d$ Hessians grow costly for $d >> 200$, where low-rank-plus-diagonal Fisher preconditioning @seyboldt2026fisher could replace Pass 2b, and compilation slows cheap targets like BLR from 3.10 s to 5.25 s); and (5) *omitted baselines* (VIP, NeuTra, Pathfinder init, and `nutpie` normalizing flows).

#heading(numbering: none)[AI Assistance Disclosure]

Portions of the code, benchmarking, analysis, and drafting were assisted by Gemini 4 Neon and Gemini 4 Hydrogen; all proofs, tests, and artifacts were reviewed by the author.

#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix A: Proofs

*Proof of Theorem 1.* Because $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^2$ bijections onto $RR^d$ with nonsingular Jacobians everywhere (Pass 1 excludes parents from children, ridge shears have unit determinant, and the clipped symmetric affine factor is invertible), $T$ is a global $C^2$-diffeomorphism. By change of variables, for any measurable $A subset RR^d$, $integral_(T^(-1)(A)) exp(ell_z(z)) d z = integral_(T^(-1)(A)) exp(ell(T(z))) |det D T(z)| d z = integral_A exp(ell(theta)) d theta$, so $Z_z = Z$ and $Z ~ pi_z ==> T(Z) ~ pi$. Freezing $T$ eliminates diminishing-adaptation requirements. $square$

*Proof of Theorem 2.* Under @eq:pnc, $partial theta_i / partial u_i = exp(lambda_i (u_k - c_k))$ is independent of $u_i$, so $tilde(P)_(i i)(u) = exp(2 lambda_i (u_k - c_k)) (A_i e^(-2 alpha_i u_k) + B_i)$. Differentiating $log tilde(P)_(i i)$ with respect to $u_k$ gives $2 lambda_i - 2 alpha_i A_i e^(-2 alpha_i u_k) / (A_i e^(-2 alpha_i u_k) + B_i)$; setting this to zero at $u_k = c_k$ yields @eq:lambda_opt uniquely. $square$

*Proof of Proposition 1.* Expanding $b(u_c - q u_p^2)^2 = b u_c^2 - 2 b q u_c u_p^2 + b q^2 u_p^4$ under vanishing third and fourth remainder derivatives yields $T_(c,p,p) = -4 b q != 0$ and $Q_(p,p,p,p) = 24 b q^2$, so $q = -Q_(p,p,p,p)/(6 T_(c,p,p))$ (both conditions are needed, as $epsilon sin(u_c) cos(u_p)$ preserves $Q_(p,p,p,p)$ at 0 while perturbing $T_(c,p,p)$). For $m > 1$ children with constant $b_r q_r^2$, $Q_(p,p,p,p) = 24 m b_r q_r^2$ gives $q_r = -Q_(p,p,p,p)/(6 m T_(c_r,p,p))$ (e.g., $(4, 1)$ and $(1, 2)$ both recover). Topological ordering makes $D T_"flat"(w)$ unit lower-triangular ($det = 1$), and DAG depth 1 gives $u_p = w_p$, bounding degree by 2. $square$

*Proof of Proposition 2.* Given equivariant Pass-1 and Pass-2a maps, $tilde(ell)_w(Pi w) = ell_w(w)$. Uncapped L-BFGS from $0$ is orthogonally equivariant, giving $tilde(w)^* = Pi w^*$, $tilde(P) = Pi P Pi^T$, and $(Pi P Pi^T)^(-1/2) = Pi P^(-1/2) Pi^T$, so $tilde(T)_"aff"(Pi z) = Pi T_"aff"(z)$. Since $Pi u_bold(1) = u_bold(1)$ and $||dot||_2$ is orthogonally invariant, $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$, so gates, tiers, and $T$ commute with $Pi$. $square$

= Appendix B: Implementation, Verification, and Benchmark Details

*Floating-point stability.* Three float64 safeguards prevent overflow, underflow, and asymmetry: (i) evaluating $f_i$ in log space via a stable logistic sigmoid on $log(B_i + epsilon) - log(A_i e^(-2 alpha_i c_k))$; (ii) switching to log-magnitude residuals ($log |r| = log |theta_i - mu| - log s$) when $e^(-log s) in.not [10^(-300), 10^(300)]$, and dividing by $e^(lambda_i (theta_k - c_k))$ in $T_"nc"^(-1)$ when $e^(-lambda_i (theta_k - c_k))$ overflows/underflows (avoiding subnormal quantization near $log s approx -745$); and (iii) computing only the upper triangle ($j >= i$) of $S$ and $S^(-1)$ and mirroring $(i, j) -> (j, i)$ for exact symmetry.

*Unit verification suite (17 tests).* Across synthetic funnels, 12D/100D mixed funnels, Rosenbrock, Gaussians, and PosteriorDB targets, tests confirm: invertibility $||T^(-1)(T(z)) - z||_infinity <= 10^(-13)$ and scaled $||T(T^(-1)(theta)) - theta||_infinity / max(1, ||theta||_infinity) <= 10^(-13)$; analytical $log |det D T|$ vs. `jax.jacfwd` ($<= 10^(-11)$) and finite differences ($<= 10^(-6)$); target invariance ($<= 10^(-11)$); tie-free permutation equivariance for $d <= 64$ ($<= 10^(-6)$ on $T$ and $rho_"aff"$); selective multi-parent detection (12D: 5/5 split; 100D: isolates $(98, 99)$, non-centers 88 data-poor, keeps 8 data-rich centered); NC Eight Schools identity bypass ($rho_"aff" = 0.549$) and subgraph AD metering; and diagnostics (average-tie ranking, NaN tracking on constant chains, ESS $> C N$ on antithetic AR(1)).

*Benchmark specifications.* (1) 10D/20D Neal's funnel: $v ~ cal(N)(0, 9)$, exact child SD $exp(2.25)$. (2) 12D mixed funnel: 5 data-poor ($sigma_y = 10$) and 5 data-rich ($sigma_y = 0.05$) groups. (3) 100D two-parent funnel: 96 groups across Family A (48 data-poor) and Family B (40 data-poor, 8 data-rich with $sigma_y = 0.1$), plus 2 location hubs and 2 log-scale parents. (4) 10D block Rosenbrock: five 2D pairs ($b = 50$), analytic marginals $X ~ cal(N)(1, 1)$, $Y | X ~ cal(N)(X^2, 1/100)$ (means $(1, 2)$, variances $(1, 6.01)$). (5) 100D rotated Gaussian: $kappa = 10^4$, exact covariance. (6) PosteriorDB: centered/non-centered Eight Schools ($d = 10$, positive-scale Jacobians; NC accuracy reconstructs school effects while diagnostics use raw coordinates) and BLR ($d = 6$). (7) Real-world: Linespots Beta GLMM ($d = 47$, $N = 480$, 32 projects, 8 languages, centered intercepts, logit link with mean clipped to $[10^(-7), 1 - 10^(-7)]$ and response to $[10^(-5), 1 - 10^(-5)]$, positive-scale Jacobians) and Bodyfat Gamma-log GLM ($d = 15$, $N = 249$, 13 standardized collinear predictors, Gamma rate = shape / mean).
