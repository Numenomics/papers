#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    A hierarchical scale can force Hamiltonian Monte Carlo to take small steps even where the posterior is nearly flat. We trace a JAX log density and use local derivatives to identify axis-aligned scales and quadratic ridges. Before warmup we freeze a map combining partial non-centering, quadratic shears and symmetric Laplace whitening. The change of variables preserves the target for any invariant sampling kernel. Across eleven benchmarks we count fitting, warmup and sampling costs. On Neal's 10D and 20D funnels, the No-U-Turn Sampler (NUTS) with this map recorded no divergences, while diagonal and dense NUTS missed the convergence threshold. On centered Eight Schools, excluding scale parents from ridge fits reduced divergences from 153 to 2 in a separate run. Dense NUTS used fewer sampling gradients per effective draw on both real-data models. Rotating a hierarchy can hide the scale from the compiler.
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

Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc @betancourt2017conceptual and the No-U-Turn Sampler (NUTS) @hoffman2014nuts underlie samplers in Stan @carpenter2017stan, NumPyro @phan2019numpyro, and BlackJAX @cabezas2024blackjax. Euclidean HMC uses a constant mass matrix, which can be inefficient when local curvature varies by orders of magnitude across the typical set, as in centered hierarchical funnels @neal2003slice @betancourt2015hamiltonian or curved ridges. A single step size may struggle to resolve both narrow necks and wide tails, causing divergent transitions, low effective sample size (ESS), and biased tails.

Partial non-centering @roberts1997updating @papaspiliopoulos2003noncentered @papaspiliopoulos2007general @yu2011center can reduce this dependence. SlicStan @gorinova2019slicstan analyzes program structure. VIP @gorinova2020automatic and effect handlers in Pyro and NumPyro @bingham2019pyro @phan2019numpyro use the generative model to change parameterizations. A user with only a traceable log density may have no explicit location-scale declarations.

Riemannian HMC @girolami2011riemann @betancourt2013general @brofos2021evaluating can spend $O(d^3)$ per dense metric factorization. Delayed Rejection HMC @modi2024delayed, autoMALA @bironlattes2024automala and WALNUTS @bourabee2025walnuts can spend extra gradients adjusting local steps. Triangular transport @marzouk2016sampling @parno2018transport @baptista2024representation and learned flows such as NeuTra @hoffman2019neutra @gabrie2022adaptive move work into fitting, which can require $10^3$ to $10^5$ variational gradients. Pathfinder @zhang2022pathfinder and Fisher-divergence adaptation in `nutpie` @seyboldt2026fisher address global anisotropy on PosteriorDB models @magnusson2025posteriordb. An affine transformation alone cannot undo a quadratic ridge.

We inspect the automatic-differentiation graph (`jaxpr`) @frostig2018compiling for operations that may encode a scale. Numerical probes then test how curvature varies along individual axes. We fit the map once and run Euclidean NUTS in $z = T^(-1)(theta)$. To distinguish the effect of the map from the cost of adaptation, we compare two warmup budgets and report efficiency both with and without setup costs.

= Method and Theoretical Guarantees

Let $pi(theta) prop exp(ell(theta))$ be a normalizable, smooth target on $RR^d$ (the Linespots Beta GLMM is piecewise smooth due to interior clipping). Phase 1 builds a frozen map $T : RR^d -> RR^d$ from flattened coordinates $z$ to target coordinates $theta = T(z)$:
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

Proofs appear in Appendix A. Stationarity applies to the post-warmup kernel $K$ at $O(d^2)$ deterministic map cost per step. Ergodicity still depends on regularity of $ell_z$.

== Pass 1: Computation-Graph Taint Analysis and Partial Non-Centering

Pass 1 traces `jaxpr` @frostig2018compiling at $theta = 0$. If it finds no `exp`, `exp2`, `expm1` or `pow` in the equations or inspected subgraphs, it sets $T_"nc" = "Id"$ without evaluating a target gradient. Otherwise it collects the nonliteral inputs of top-level equations containing those operations, including wrappers such as JIT-compiled `softplus`. One reverse-mode call differentiates the sum of $v + 0.37 v^2$ over these scalar inputs at $x_"probe" = 0.13 bold(1)$. The compiler keeps coordinates with derivative magnitude above $10^(-12)$ and falls back to all coordinates if the probe yields no usable set. A stationary input can escape detection. For example, $-exp((x_0 - 0.13)^2 + x_1) - ||x||^2$ drops $x_0$.

The probe narrows 47 Linespots coordinates to 3 ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$) and isolates coordinate 0 on both 10D scale-link variants. All 15 Bodyfat coordinates survive. When more than 8 survive, we keep up to 8 with the most negative derivatives of the precision trace at zero, requiring values below $-0.25$. We compute the trace gradient directly through dimension 64 and estimate it with 6 fixed Rademacher directions above 64. On Bodyfat the entire fit costs 27 Hessians and 999 gradient equivalents, although Pass 1 ultimately leaves the model centered.

For a centered group with log-scale parent $theta_k$, optional location parent $theta_m$ (weight $c_(i m)$), and child $theta_i$ having diagonal precision $P_(i i)(theta) = -(partial^2 ell)/(partial theta_i^2)(theta) = A_i exp(-2 alpha_i theta_k) + B_i$, probing $P(t e_k)$ at $t in {-2, -1, 0, +1}$ cancels $B_i$ in consecutive differences $Delta_i(t) = P_(i i)(t e_k) - P_(i i)((t+1) e_k) = A_i (1 - e^(-2 alpha_i)) e^(-2 alpha_i t)$. Under this assumed form, $r_i = Delta_i(-2)/Delta_i(-1) = Delta_i(-1)/Delta_i(0) = e^(2 alpha_i)$ yields $alpha_i = 1/2 log r_i$, $A_i = Delta_i(-1)/(e^(2 alpha_i) - 1)$, and $B_i = max(P_(i i)(0) - A_i, 0)$.

We require all three differences to exceed $10^(-6)$ and $A_i > 10^(-8)$. The exponential fit uses $alpha_i = (log r_1 + log r_2)/4$ and requires $r > 1.15$, $|log r_1 - log r_2| <= 0.05$, and $alpha_i in [0.15, 3.0]$ (snapped to $\{0.5, 1, 1.5, 2\}$ within $10^(-3)$). For sub-exponential links like $"softplus"(v)$, a fallback triggers when $r_1 > 2.0$, $r_2 > 1.5$, $r_1 >= r_2$, and $|log r_1 - log r_2| <= 0.35$, setting $alpha_i = 1/2 log r_2$.

In groups of at least 3 candidates we remove a location hub if its $A$ is at least 1.5 times the group median and at least 2 off-diagonal differences against children $i$ fall below $-0.25 Delta_i(-2)$. We estimate $c_(i m) = -(P_(i m)(-2 e_k) - P_(i m)(-1 e_k)) / Delta_i(-2)$ and compare with the next interval. We require magnitude above $0.25$ and agreement within $0.05$, average the two estimates and snap to $plus.minus 1$ within $0.02$.

#theorem(title: "Stationarity of the child’s diagonal precision")[
  Let child $theta_i$ have local diagonal precision $P_(i i)(theta) = A_i e^(-2 alpha_i theta_k) + B_i$ with $alpha_i > 0, A_i > 0, B_i >= 0$, depending on $theta$ only through $theta_k$. Under the partial non-centering bijection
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

Theorem 2 concerns one diagonal entry at $u_k = c_k$. It leaves the off-diagonal couplings unconstrained. In @eq:pnc the location shift has full weight $c_(i m)$ even for partial scale changes, unlike the interpolation in @papaspiliopoulos2007general. The prior share of precision $f_i = A_i e^(-2 alpha_i c_k) / (A_i e^(-2 alpha_i c_k) + B_i)$ approaches one for weak data ($lambda_i^* -> alpha_i$) and zero for precise data ($lambda_i^* -> 0$). In the Linespots Beta likelihood the curvature also depends on the linear predictor, so $B_i$ measured at the origin is a local approximation.

To avoid joint-MAP collapse ($tau -> 0$ centered, $tau -> infinity$ non-centered), Pass 1 anchors $c_k$ by maximizing the diagonal-block Laplace-marginalized objective in fully non-centered coordinates via L-BFGS-B (60 iterations for the pilot, 100 for whitening, overriding the helper’s default of 35),
$
  ell_"marg"(u) = ell_"full_nc"(u) - 1/2 sum_i log(A_i + B_i e^(2 alpha_i u_(k(i)))),
$ <eq:marg>
and clips $c_k in [-4, 4]$. The diagonal correction is exact for an independent Gaussian child block at its conditional mode. Elsewhere it approximates the volume and need not locate the typical set. Writing $sigma_k$ for the pilot Laplace standard deviation of the scale parent, we skip a child if $alpha_i sigma_k < 0.20$. Remaining children drop out if $f_i < 0.08$, snap to $lambda_i = alpha_i$ if $f_i > 0.80$, and otherwise set $lambda_i = alpha_i f_i$ (exercised only on Linespots, $lambda in [0.12, 0.21]$). For all detected children, including those left centered ($lambda_i = 0$) or partially transformed ($0 < lambda_i < alpha_i$), we retain the corresponding diagonal volume penalty during Phase-1 mode/Hessian estimation for Pass 2b (and Pass 2a's check alongside unpenalized $nabla ell_u$). Phase 2 always targets the unpenalized pullback. The inverse is $u_i = exp(-lambda_i (theta_k - c_k)) (theta_i - c_(i m) theta_m)$ with $log |det D T_"nc"(u)| = sum_i lambda_i (u_(k(i)) - c_(k(i)))$. Float64 stability safeguards appear in Appendix B.

== Pass 2a: Third/Fourth-Order Ridge Flattening with Depth-1 Safety

For $d > 40$ (Linespots and both 100D models), Pass 2a exits immediately. For $2 <= d <= 40$, a 3-gradient score-nonlinearity test around $u^*$ skips Pass 2a when the relative score residual is below $0.25$. Otherwise, Pass 2a screens $T_(i, j, j) = -(partial^3 ell_u)/(partial u_j^2 partial u_i)(u^*)$ via centered second differences ($h = 10^(-4)$, $2 d$ gradients), selects asymmetric edges $j -> i$ with $|T_(i, j, j)| > 5 (|T_(j, i, i)| + 10^(-3))$ and $|T_(i, j, j)| / (2 P_(i i)) > 0.15$, and extracts $q$ via nested directional AD.

The revised compiler excludes active Pass-1 scale parents ($j in cal(S)_"scale" subset.eq cal(S)_"exp"$) as possible ridge parents. It refits whitening with the candidate edges $E$ and requires $rho_"multi"^("after") < 0.95 rho_"multi"^("before")$. Here $rho_"multi"$ is the root mean square norm of the score residual in @eq:rho_aff over $plus.minus u_bold(1)$ and $plus.minus 1.5 e_p$ ($p$ over parents in $E$). On rejection, $T_"flat" = "Id"$.

#proposition(title: "Local Third/Fourth-Order Ridge Recovery and Unit Jacobian")[
  Suppose $-ell_u(u) = b (u_c - q u_p^2)^2 + R(u)$ near $u^*$, with $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$, $(partial^4 R)/(partial u_p^4)(u^*) = 0$, and $T_(c, p, p)(u^*) = -4 b q != 0$. Then $T_(c, p, p) = -4 b q$ and $Q_(p, p, p, p) = -(partial^4 ell_u)/(partial u_p^4) = 24 b q^2$, so $q = -Q_(p, p, p, p) / (6 T_(c, p, p))$ independently of $b$. For $m > 1$ children with constant $b_r q_r^2$, $q_r = -Q_(p, p, p, p) / (6 m T_(c_r, p, p))$ recovers each $q_r$. Independently of exactness (after clipping $hat(q) in [-5, 5]$ and dropping $|hat(q)| <= 0.15$), for any acyclic edge set $E$ assigning at most one parent $p(c)$ per child $c$, $u_c = w_c + hat(q)_(p(c) -> c) u_(p(c))^2$ has unit triangular Jacobian ($log |det D T_"flat"| = 0$) and $O(d)$ inverse $w_c = u_c - hat(q)_(p(c) -> c) u_(p(c))^2$. Capping $E$ at DAG depth 1 bounds total degree by 2 and avoids the degree $2^L$ of a depth-$L$ chain.
]

== Pass 2b and Pass 3: Symmetric Whitening, Score Gate, and Tiered Warmup

Pass 2b finds $w^*$ via L-BFGS-B (up to 100 iterations, with 105 and 111 objective evaluations for the 100D Gaussian and Linespots), clips eigenvalues of $P = -1/2 (H(w^*) + H(w^*)^T)$ to $[max(10^(-4), 10^(-6) max_j |lambda_j|), 10^8]$ (silently clipping indefinite Hessians), and forms the order-independent symmetric square root
$
  S = V "diag"(lambda_j^(-1/2)) V^T,
  quad w = T_"aff"(z) = w^* + S z,
  quad log |det D T_"aff"(z)| = -1/2 sum_(j=1)^d log lambda_j.
$
On non-centered hierarchical models with heavy-tailed scale priors (e.g., non-centered Eight Schools), joint MAP inflates the log-scale mode and over-shrinks standardized effects. Pass 3 probes $nabla ell_z(z)$ at $0$ and $plus.minus u_bold(1)$ ($u_bold(1) = bold(1)/sqrt(d)$, 3 gradients) against the standard-normal score $-z$:
$
  rho_"aff" = sqrt(1/2 sum_(s in {-1, +1}) ||nabla ell_z(s u_bold(1)) - nabla ell_z(0) + s u_bold(1)||_2^2).
$ <eq:rho_aff>
A standard Gaussian pullback gives $rho_"aff" = 0$, but the converse fails: on $ell(x) = -||v||^2/2 - 10^4 (v_1 - v_2)^4$ ($v = x - (2, 2)$), the quartic term vanishes along $plus.minus u_bold(1)$, giving $rho_"aff" = 0$ and selecting $W = 150$. Subtracting $nabla ell_z(0)$ also hides constant offsets, and $||u_bold(1)||_2 = 1 != sqrt(d)$. We therefore treat Pass 3 as an empirical gate: keep $T_"aff"$ when $rho_"aff" <= 0.40$ and either $kappa(P) >= 2.0$ or $||w^*||_2 / sqrt(d) >= 0.5$, else set $T_"aff" = "Id"$. Warmup uses $W = 150$ when $T_"aff"$ is active with $rho_"aff" <= 0.10$, and $W = 400$ otherwise. When $T = "Id"$, the sampler bypasses the wrapper.

#proposition(title: "Conditional Permutation Equivariance")[
  Let $Pi$ be any $d times d$ permutation matrix and $tilde(ell)(tilde(theta)) = ell(Pi^T tilde(theta))$. If (i) $d <= 64$ (exact trace screening) and (ii) Passes 1 and 2a make tie-free equivariant selections, including the volume penalty and optimizer starts ($tilde(T)_"nc"(Pi u) = Pi T_"nc"(u)$, $tilde(T)_"flat"(Pi w) = Pi T_"flat"(w)$), then in exact arithmetic (tested to $10^(-6)$ under iteration-capped L-BFGS-B), Pass 2b and Pass 3 preserve permutation equivariance: $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ and $T_(tilde(ell))(Pi z) = Pi T_ell(z)$.
]

Equivariance breaks on ties (e.g., $ell(x, y, c) = -(x^2 + y^2)/2 - 4(c - x^2 - y^2)^2$) and for $d > 64$ (6 fixed-seed Rademacher probes); the pipeline also lacks translation, scale, and rotation equivariance (rotating Rosenbrock by 10 degrees or using $y = x^3$ triggers Pass-2a fallback, and rescaling data by $0.01$ or $100$ pushes anchors toward $[-4, 4]$). By Theorem 1, $T_\# pi_z = pi$ still holds for every fitted diffeomorphism.

#algorithm(title: "Compiler-Pass Reparameterization Pipeline")[
  *Input:* Traceable JAX log-density callable, dimension $d$. \
  *Phase 1 (Frozen Compilation; all gradient evaluations metered):*
  + Trace `jaxpr` at $0$. If no scale primitive (`exp`, `exp2`, `expm1`, `pow`) exists, set $T_"nc" = "Id"$ (0 grads); else run 1-pass nested subgraph taint analysis to find candidates $cal(S)_"exp"$.
  + Probe $P(t e_k)$ at $t in {-2, -1, 0, +1}$ for up to 8 screened $k in cal(S)_"exp"$. Then extract $(alpha_i, A_i, B_i, c_(i m))$ (with sub-exponential fallback), maximize @eq:marg for $(c_k, sigma_k)$, gate by $alpha_i sigma_k >= 0.20$, and build $T_"nc"$ via @eq:lambda_opt.
  + Compute mode $u^*$ and Hessian $H_u$ of $ell_u$ (with the fitted volume penalty when available).
  + For $2 <= d <= 40$, run 3-grad nonlinearity gate; if triggered, screen depth-1 ridges forbidding Pass-1 scale parents ($p in.not cal(S)_"scale"$), fit $q = -Q_(p,p,p,p)/(6 m T_(c,p,p))$ for $m$ children of $p$, and accept $T_"flat"$ only if it reduces $rho_"multi"$ by more than 5% at $plus.minus u_bold(1)$ and $plus.minus 1.5 e_p$.
  + Fit symmetric whitening $T_"aff"(z) = w^* + S z$; evaluate $rho_"aff"$ @eq:rho_aff. Gate off $T_"aff"$ if $rho_"aff" > 0.40$ (or $kappa(P) < 2$ and $||w^*||_2/sqrt(d) < 0.5$). Freeze $T$ and set $W = 150$ if $T_"aff"$ is active with $rho_"aff" <= 0.10$, else $W = 400$.
  *Phase 2 (Sampling):* Run Euclidean NUTS ($W$ warmup steps) on $ell_z(z) = ell(T(z)) + log |det D T(z)|$; return $theta = T(z)$.
]

= Experimental Setup

The main experiment, the matched warmup runs and the four-engine comparison all used the earlier compiler without the Pass 2a acceptance test or the scale-parent exclusion. We report the revised compiler separately on centered Eight Schools, Rosenbrock and two scale-link variants. Appendix B describes the float64 checks.

For each target and method we used 3 seeds (7, 107 and 207), 4 chains per seed and 600 retained draws per chain, giving 7,200 draws. All local runs used BlackJAX 1.7.1, JAX 0.12.1, CPU float64 and target acceptance 0.8. Diagonal NUTS, dense NUTS and ungated Laplace whitening with diagonal NUTS used $W = 400$, below Stan's 1,000-step default. Compiler-Reparam used diagonal NUTS with $W in {150,400}$. We did not tune the baseline acceptance rate or use Pathfinder initialization.

Each sampler starts from $cal(N)(0, 0.25 I)$ in its own coordinates. Whitening can place those starts near a fitted mode, while ordinary NUTS starts near the raw origin. The experiments therefore compare complete procedures with different initial distributions in target space. The identity control passes the same callable and keys to both arms.

We charge the full fit once per four-chain seed. Each value-and-gradient or subgraph derivative counts as 1 gradient equivalent, nested directional AD as 4 and a Hessian or differentiated Hessian trace as $2 d$. These weights approximate work and may underprice third derivatives. The archive also records primitive counts. Warmup includes 4 initial gradients per seed. We count leapfrog steps during warmup and sampling. Local wall times include setup, XLA compilation (often 3 to 5 s), adaptation, sampling and mapping draws back. The optimizer accepts finite iterates even when it reaches the iteration limit. The WSL2 host reported 24 logical CPUs and no explicit XLA flags.

Our diagnostic variant of @vehtari2021rank uses average ranks for ties, folded rank-normalized split-$hat(R)$, minimum bulk ESS and 5%/95% tail ESS. We cap ESS at $10 C N$ for $C$ chains of $N$ draws. In 24 of 132 main runs the minimum bulk ESS exceeded 2,400, as can happen with negative autocorrelation (Bodyfat reached 4,828 at $W = 400$). In a four-chain AR(1) check with coefficient $-0.9$, the harness gave 24,000 versus 8,112.51 in ArviZ Stats 1.3.3, which uses a different cap and terminal correction. The archive lacks raw draws for a retrospective comparison.

We average per-seed efficiencies before taking ratios, sum retained divergences and report the worst $hat(R)$. When $hat(R) > 1.01$ or is undefined, ratios describe the fixed run budget and cannot estimate time to equal accuracy. For reference comparisons, $|z|$ divides absolute mean error by posterior SD. We average coordinate maxima over seeds. These errors omit reference uncertainty and Monte Carlo standard errors.

The 11 benchmarks (Appendix B) comprise *6 synthetic targets* (10D/20D Neal's funnel, 12D mixed funnel, 100D two-parent mixed funnel, 10D block Rosenbrock $b = 50$, 100D rotated Gaussian $kappa = 10^4$; four lie inside the compiler's exact map family); *3 PosteriorDB models* @magnusson2025posteriordb (centered/non-centered Eight Schools $d = 10$, BLR $d = 6$, scored against reference moments); and *2 real-world models* without reference posteriors (47D Linespots Beta GLMM with $N = 480$, 32 projects, 8 languages; 15D Bodyfat Gamma-log GLM with $N = 249$, 13 collinear predictors).

= Results

== Compiler Pass Behavior

@tab:passes reports pass activations, $rho_"aff"$, warmup tiers, and Phase-1 costs across all 11 targets (117 to 1,957 compile gradient equivalents, 0.44 to 4.23 s). Graph inspection skips Pass 1 without target gradients on 100D Gaussian and 10D Rosenbrock; the $d > 40$ guard skips Pass 2a on both 100D targets and 47D Linespots.

Pass 1 selectively non-centers only data-poor groups on 12D mixed funnel (5/10, $lambda = 1.00$), isolates the 2 scale parents out of 100 on the 100D two-parent funnel (88 data-poor non-centered, 8 data-rich centered), and isolates 3/47 coordinates on Linespots ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$), applying partial non-centering ($lambda in [0.12, 0.21]$) to 7/8 languages while keeping all 32 projects and Java (120 rows) centered. Pass 3 separates non-centered Eight Schools ($rho_"aff" = 0.549 > 0.40$, gated to identity) from the other 10 targets ($rho_"aff" in [0.000, 0.344]$), choosing $W = 150$ on 8 targets and $W = 400$ on Linespots and centered Eight Schools.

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

*Hierarchical funnels.* On Neal's 10D and 20D funnels, diagonal and dense NUTS missed the convergence threshold ($hat(R) in [1.126, 1.545]$). For Laplace NUTS, $hat(R)$ was 2.785 in 10D and undefined in 20D. The compiler reached 100.90 and 93.44 minimum bulk ESS per 1,000 total gradients (ESS/1k), with no divergences and $hat(R) <= 1.006$ after rounding. Maximum relative SD errors were 0.371 and 0.752. With $v ~ cal(N)(0,9)$, a child has finite fourth moment $3 exp(18)$ and kurtosis $3 exp(9)$. Even 7,200 independent draws give a relative standard error of about 180% for the sample variance. These SD errors alone cannot distinguish bias from sampling variation.

On the 12D mixed funnel the compiler reached 92.55 ESS/1k (9.5x diagonal, 9.0x dense, 4.9x Laplace). On the 100D two-parent funnel all baselines missed the threshold ($hat(R) in [1.388, 3.545]$). The compiler also missed it ($hat(R) = 1.012$), with 3 divergences (3, 0, 0), 56.50 bulk and 29.12 tail ESS/1k in 7.10 s. Neither mixed funnel has an independent moment check in these runs.

*Ridges and anisotropy.* On 10D Rosenbrock, Pass 2a recovered all 5 edges ($q = 1.0000$) in 117 gradient equivalents. The compiler reached 108.78 ESS/1k with no divergences and reduced maximum $|z|$ from 0.100 to 0.032 relative to diagonal NUTS. The ratios of 157x and 259x use diagonal and dense runs with $hat(R) = 1.014$ and $1.026$. Laplace recorded 535 divergences ($hat(R) = 1.611$). On the 100D rotated Gaussian ($kappa = 10^4$), whitening alone with $W = 150$ yielded 62.39 ESS/1k in 3.15 s (54.6x diagonal and 10.9x dense per total gradient, with an 8.4x reduction in elapsed time relative to dense).

*Eight Schools.* On the centered model, diagonal NUTS recorded 220 divergences ($hat(R) = 1.144$) and Laplace had $hat(R) = 2.650$. The original compiler fitted a spurious shear from $log tau$ to the first school ($q = -2.85$). Despite $hat(R) = 1.006$ and maximum $|z| = 0.061$, it recorded 153 divergences (83, 39, 31) at 10.88 ESS/1k. The 13.2x ratio to dense NUTS also has a poor denominator ($hat(R) = 1.074$).

With the revised gate, the shear disappeared ($rho_"aff" = 0.317$, 224 gradient equivalents). Divergences fell to 2 (0, 2, 0) and bulk efficiency rose 3.7x to 40.24 ESS/1k (tail 27.72, $hat(R) = 1.004$, maximum $|z| = 0.037$, maximum SD error 0.073). The hand-coded non-centered model with diagonal NUTS gave 32.69 ESS/1k and maximum $|z| = 0.038$. The moment checks use the same school effects, but ESS uses raw coordinates and so measures different quantities. On that non-centered model the compiler chose the identity ($rho_"aff" = 0.549$). Charging 164 extra gradient equivalents yielded 32.55 versus 32.69 ESS/1k (0.996x), compared with 12.91 for Laplace. Local throughput fell from 174.3 to 134.9 ESS/s.

*Additional gate checks.* The revised compiler retained all 5 Rosenbrock edges ($rho_"multi": 72.753 -> 0.000$, 143 gradient equivalents, 108.65 ESS/1k, no divergences). For the 10D scale $10^(v/2)$ it recovered $lambda = 1/2 log 10 = 1.151$ and reached 95.87 ESS/1k with no divergences ($hat(R) = 1.006$), versus 0.02 for diagonal NUTS ($hat(R) = 1.823$). For $"softplus"(v)$ the fallback chose $lambda = 0.641$ and rejected whitening ($rho_"aff" = 0.729$). The exponential map cannot match the linear positive tail. Efficiency rose 19x from 0.16 to 3.02 ESS/1k, yet both runs raised warnings (86 versus 57 divergences, $hat(R) = 1.404$ versus $1.024$).

On 6D BLR, whitening and $W = 150$ gave 136.13 ESS/1k. The 24.1x diagonal and 24.8x dense ratios use runs above the threshold ($hat(R) = 1.017$ and $1.012$). The compiler took 5.25 s versus 2.72 to 3.10 s.

*Real-world models and sampling-phase efficiency.* On 47D Linespots Beta GLMM, Laplace misses the threshold ($hat(R) = 2.335$), whereas Compiler-Reparam ($W = 400$, partial non-centering on 7 languages) achieves 23.57 bulk ESS/1k in 10.80 s (5.1x diagonal, 2.7x dense gradients, 6.7x shorter elapsed time than dense) with 17 divergences (2, 12, 3) (vs. 0 diagonal, 30 dense).

On 15D Bodyfat Gamma ($rho_"aff" = 0.047$), Compiler-Reparam reaches 124.03 bulk ESS/1k (0 divergences, 6.65 s), beating diagonal (17.2x) and dense NUTS (1.7x) in total gradients but trailing dense (863.9 vs. 428.8 ESS/s) and Laplace (1,113.9 ESS/s, 158.17 ESS/1k) in wall time.

After warmup, dense NUTS used fewer gradients per effective draw on both real-data targets (@tab:sampling, compiler/dense ratios 0.90x and 0.88x). On affine-only targets, $W = 150$ is also 15% to 39% less efficient per sampling gradient than ungated Laplace at $W = 400$.

To estimate the break-even point at $n$ draws per chain, let $E$ and $G$ denote minimum bulk ESS and sampling gradients at 600 draws and $F$ the fixed fitting and warmup cost. Assuming linear growth in both $E$ and $G$, average $1000 n E / (600 F + n G)$ across seeds for each method. Dense NUTS first overtakes the compiler at about 5,400 draws on Bodyfat and 17,940 on Linespots. These are extrapolations from short runs.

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
  caption: [Full 3-seed total-cost-accounted results across 11 targets and 4 samplers (4 chains, 600 draws per chain per seed, before the ridge gate; baselines $W = 400$, Compiler-Reparam tiered $W$). `(inv)` marks invalid or constant coordinates.],
) <tab:main>

#figure(
  text(size: 7.4pt)[#set par(leading: 0.40em); #include "../results/tables/table3_accuracy_and_realworld.typ"],
  caption: [Distributional accuracy against PosteriorDB or analytic reference moments (omitting Laplace + NUTS and mixed funnels) alongside real-world efficiency (no reference posterior).],
) <tab:acc>

== Matched Warmup-Budget Ablation

@tab:ablation separates geometric gains from $W = 150$ warmup reductions across five targets. On 10D Neal's funnel and 10D Rosenbrock, Laplace NUTS fails at both budgets (0.01 to 0.02 bulk ESS/1k), while Compiler-Reparam succeeds at $W = 400$ (81.54 and 93.82) and gains 16% to 24% more at $W = 150$. On the three affine-only targets (100D Gaussian, BLR, Bodyfat Gamma), the two methods fit only a linear change and shift. BLR still differs at $W = 400$ (111.42 versus 121.25), and both arms improve at $W = 150$ (Laplace reaches 140.19). On Bodyfat Gamma $W = 400$ favors bulk ESS/1k while $W = 150$ favors tail ESS/1k.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.40em); #include "../results/tables/table4_warmup_ablation.typ"],
  caption: [Matched warmup-budget ablation ($W = 150$ vs. $W = 400$) separating geometric gains from warmup reductions across five targets (3 seeds).],
) <tab:ablation>

== Head-to-Head Comparison with CmdStan, nutpie, and BlackJAX

We compared `nutpie` 0.16.11 (Fisher-divergence diagonal NUTS via BridgeStan 2.9.0), `CmdStan` 2.40.0 (diagonal via `cmdstanpy` 1.3.2), `BlackJAX` 1.7.1 (JAX 0.11.1 CPU float64), and Compiler-Reparam HMC (predating the Pass-2a gate) on an AMD EPYC 7B12 VM (1 core, 2 threads, 12 GB RAM). The VM used JAX 0.11.1 while local runs used 0.12.1. Each seed used 4 chains with 600 retained draws per chain and target acceptance 0.8. Baselines used 400 warmup iterations. The compiler used 150 on the funnel, Rosenbrock and Bodyfat, and 400 elsewhere. In the separate local CmdStan archive, comparing log-density differences between two probes per model cancels additive constants. The largest Stan–JAX discrepancy was about $3.9 times 10^(-5)$ on Linespots ($<= 4.0 times 10^(-5)$).

In @tab:cmdstan the compiler had the largest observed bulk ESS/1k on 5 of 6 targets (3.68x to 512x relative to the strongest baseline by this metric). The upper end compares failed funnel baselines. The compiler itself recorded 13 divergences on Linespots ($hat(R) = 1.012$) and 271 on centered Eight Schools ($hat(R) = 1.017$). On non-centered Eight Schools, `nutpie` achieved 50.22 versus 38.03 ESS/1k (compiler ratio 0.76x).

The warmed ESS/s ratios ranged from 3.85x to 273x on those five targets. The identity control shows why these ratios are unreliable. The same BlackJAX computation gave matching draw summaries but elapsed times of 0.563, 1.147 and 0.269 s versus 0.110, 0.108 and 0.091 s, a 4.6x difference in mean throughput. The 1.06x comparison with `nutpie` on this control had overlapping seed ranges. On Bodyfat, BlackJAX and `nutpie` differed 3.6x in ESS/s at similar gradient efficiency. These short timings mix backend costs with sampler behavior. Charging Phase 1 while excluding XLA JIT puts the compiler behind warmed BlackJAX on 3 of 6 targets. A compiled Stan model can serve multiple datasets, while Phase 1 depends on the posterior.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.43em); #include "../results/tables/table5_cmdstan_comparison.typ"],
  caption: [4-engine NUTS comparison on an idle AMD EPYC 7B12 VM (2 vCPUs, 4 chains, 3 seeds, 600 retained draws per chain per seed). Warmed time excludes compilation (`nutpie`: 15.63 to 24.34 s; `CmdStan`: 7.73 to 15.58 s; `BlackJAX` JIT: 5.75 to 9.19 s; Compiler-Reparam: 2.15 to 16.26 s Phase 1 + 5.80 to 9.55 s JIT); bulk ESS/1kG charges all Phase-1, warmup, and sampling gradients.],
) <tab:cmdstan>

= What changes when the graph is unavailable?

Harlequin’s `05_graph_rewriter` prototype tested five points per axis for log-linear child precision and used scaled Cholesky whitening with fixed-step HMC. The JAX experiments here allow an additive likelihood precision and multiple scale parents. The #link("https://atlas.numenomics.com")[Harlequin Atlas] instead runs Rust NUTS on a `FlattenedEvaluator`. Its funnel and banana have exact graph declarations. Eight Schools supplies an approximate structural hint while the evaluator retains the actual target. The curves between displayed draws interpolate in $z$ and do not trace leapfrog trajectories.

In Numenomics, `compiler_reparam::analyze_dag` reads declared scale-location and quadratic normal nodes from a `ModelDag`. It anchors scales at fixed prior means when available, accumulates observation precision in log space and reads ridge coefficients and offsets directly. `fit_flattening_bijection` estimates the Hessian by central differences of gradients and gates symmetric whitening. Rust tests check node order, invalid rules, inverse and gradient accuracy, extreme scales and local/parallel parity. An optional independence Metropolis update of stored draws defaults to off. The JAX benchmarks omit it.

The separate `numenomics-ir` importer lifts Stan MIR and parameter metadata into a typed `FactorGraph`. It can retain a single opaque factor (L0), track dependencies around opaque statements (L1) or expose every supported factor (L2). The planner can contract finite discrete variables or eliminate Gaussian blocks and restore eliminated variables by conditional sampling. That changes dimension, whereas @eq:comp preserves it.

== Rotated hierarchies

In the Bayes AFL stress test, Pass 1 left $T_"nc"$ inactive on all 4 rotated hierarchical targets in Suite B. One rotated group funnel recorded 4 divergences. A rotated horseshoe gave $hat(R) = 1.127$ and ESS 31.8. An orthogonal mixing matrix spreads the scale across coordinates. A rotated Gaussian still admits affine whitening, so its success in @tab:main says little about this failure.

For an opaque or secretly rotated gradient oracle, the #link("https://papers.numenomics.com/html/16-sota-posterior-engine.html")[successor engine] searches for a subspace of drivers $a$ on which the remaining coordinates (the fibers) depend. In `sota/discover.rs`, up to 32 gradient calls screen for nearly constant Hessian-vector products. Low variation returns the identity. Otherwise, finite differences of gradients in a Lanczos basis provide Hessians at several anchors. The search varies the driver rank and orthogonal frame to make the transverse Hessian blocks jointly diagonal. Held-out blocks and transformed fiber scores test the fit.

The rotation-equivariant object is the driver projector. Under $x = R z$ it transforms as $R^T P R$. The Rust discovery tests require a Frobenius discrepancy below $10^(-9)$ on a rotated 20D two-scale model (rank 4 with an enlarged search limit) and two 7D generalized linear mixed models (rank 1). The latter fail the Gaussian score check despite recovering the subspace. Fixed probes and restarts after Krylov breakdown limit deterministic equivariance. Suite B has no corresponding CGTT rerun in this archive.

In `sota/cgtt.rs`, multi-driver conditional Gaussian triangular transport (CGTT) uses two affine scores clamped to $[-80,80]$. Their log-sum-exp gives log precision $ell_j(a)$ and their relative weights interpolate the conditional mean $m_j(a)$. In an orthogonal frame $[W_a,W_b Q]$ the map is
$
 y_j = m_j(a) + exp(-ell_j(a)/2) epsilon_j, quad
 x = W_a a + W_b Q y, quad
 log |det D T| = -1/2 sum_j ell_j(a).
$
Projection recovers $a$ and $y$, then each positive scale can be divided out. Inaccurate fits can leave dependence. Clamping also introduces kinks, so the smoothness hypothesis of Theorem 1 needs separate care here.

Pudding’s `Cascade/Transform.lean` proves inverse, determinant and pullback results for the Cascade order $T_"nc" compose T_"aff" compose T_"qtm"$. The order differs from @eq:comp. `Cascade/MultiDriverCgtt.lean` proves the CGTT inverses, the Gaussian factorization under matching conditionals and transverse commutator identities. `CascadeVNext/FiberNormal.lean` studies expanded score differences over the rationals, including false normals and flat anchors. These results leave numerical subspace selection and finite-chain convergence to empirical checks.

= Discussion

At matched warmup, non-centering and ridge removal helped most where the map family fits the target. Four of the six synthetic examples admit an exact Gaussian pullback. On non-centered Eight Schools the compiler returned the identity, matching diagonal NUTS to rounding (1.00x). On the two real-data models the 600-draw comparison favored the compiler per total gradient, while dense NUTS led after warmup. Linespots alone exercised intermediate scale exponents and had 17 divergences. The experiment cannot establish that the stationarity choice outperforms both endpoint choices.

We chose thresholds on these 11 benchmarks without a held-out sweep. A single fitted mode can miss other modes, and matched overdispersed target-space starts, a full pass-by-pass ablation and longer timing runs remain untested. The comparison omits VIP, NeuTra, Pathfinder and `nutpie` flows. Cubic ridges, chains of depth $L >= 2$ and ridges above dimension 40 fall outside the fitted family. More flexible maps @baptista2024representation may help there. Dense Hessians also make compilation expensive for $d >> 200$, where lower-rank Fisher preconditioning @seyboldt2026fisher may be preferable.

#heading(numbering: none)[AI Assistance Disclosure]

Portions of the code, benchmarking, analysis, and drafting were assisted by Gemini 4 Neon and Gemini 4 Hydrogen; all proofs, tests, and artifacts were reviewed by the author.

#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix A: Proofs

*Proof of Theorem 1.* Under the topological precondition (parent-before-child, $"hub" in.not "scale-children"$), $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^2$ bijections onto $RR^d$ with nonsingular Jacobians (Pass 1 excludes parents from children, ridge shears are triangular with unit determinant, and clipped $S$ is invertible), making $T$ a global $C^2$-diffeomorphism. By change of variables, $integral_(T^(-1)(A)) exp(ell_z(z)) d z = integral_A exp(ell(theta)) d theta$, so $Z_z = Z$ and $Z ~ pi_z ==> T(Z) ~ pi$ with frozen $T$ (no diminishing-adaptation needed). $square$

*Proof of Theorem 2.* Under @eq:pnc, $partial theta_i / partial u_i = exp(lambda_i (u_k - c_k))$ is independent of $u_i$, so $tilde(P)_(i i)(u) = exp(2 lambda_i (u_k - c_k)) (A_i e^(-2 alpha_i u_k) + B_i)$. Differentiating $log tilde(P)_(i i)$ with respect to $u_k$ gives $2 lambda_i - 2 alpha_i A_i e^(-2 alpha_i u_k) / (A_i e^(-2 alpha_i u_k) + B_i)$; setting this to zero at $u_k = c_k$ yields @eq:lambda_opt uniquely. $square$

*Proof of Proposition 1.* Expanding $b(u_c - q u_p^2)^2 = b u_c^2 - 2 b q u_c u_p^2 + b q^2 u_p^4$ under vanishing third and fourth remainder derivatives yields $T_(c,p,p) = -4 b q != 0$ and $Q_(p,p,p,p) = 24 b q^2$, so $q = -Q_(p,p,p,p)/(6 T_(c,p,p))$ (the conditions are sufficient, and $epsilon sin(u_c) cos(u_p)$ preserves $Q_(p,p,p,p)$ at 0 while perturbing $T_(c,p,p)$). For $m > 1$ children with constant $b_r q_r^2$, $Q_(p,p,p,p) = 24 m b_r q_r^2$ gives $q_r = -Q_(p,p,p,p)/(6 m T_(c_r,p,p))$ (e.g., $(4, 1)$ and $(1, 2)$ both recover). Topological ordering makes $D T_"flat"(w)$ unit lower-triangular ($det = 1$), and DAG depth 1 gives $u_p = w_p$, bounding degree by 2. $square$

*Proof of Proposition 2.* Given equivariant Pass-1 and Pass-2a maps, $tilde(ell)_w(Pi w) = ell_w(w)$. With permuted starts, gradients and history vectors permute together. Inner products, line-search decisions and stopping norms agree in exact arithmetic, so the same L-BFGS-B iteration cap preserves the permutation, giving $tilde(w)^* = Pi w^*$, $tilde(P) = Pi P Pi^T$, and $(Pi P Pi^T)^(-1/2) = Pi P^(-1/2) Pi^T$, so $tilde(T)_"aff"(Pi z) = Pi T_"aff"(z)$. Since $Pi u_bold(1) = u_bold(1)$ and $||dot||_2$ is orthogonally invariant, $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$, so gates, tiers, and $T$ commute with $Pi$. $square$

= Appendix B: Implementation, Verification, and Benchmark Details

*Floating-point stability.* The Rust implementation uses three float64 safeguards to reduce overflow, underflow and asymmetry, namely (i) evaluating $f_i$ in log space via a stable logistic sigmoid on $log(A_i e^(-2 alpha_i c_k)) - log(B_i + epsilon)$; (ii) switching to log-magnitude residuals ($log |r| = log |theta_i - mu| - log s$) when $e^(-log s) in.not [10^(-300), 10^(300)]$, and dividing by $e^(lambda_i (theta_k - c_k))$ in $T_"nc"^(-1)$ when $e^(-lambda_i (theta_k - c_k))$ overflows/underflows (avoiding subnormal quantization near $log s approx -745$); and (iii) computing only the upper triangle ($j >= i$) of $S$ and $S^(-1)$ and mirroring $(i, j) -> (j, i)$ for exact symmetry. The JAX code computes the precision fraction and exponentials directly and symmetrizes by averaging with the transpose. Its round-trip tests cover finite probe points.

*Unit verification suite (18 cases including the scale-link test).* On the 10D funnel, 12D mixed funnel, Rosenbrock and a 16D Gaussian, the tests check invertibility $||T^(-1)(T(z)) - z||_infinity <= 10^(-13)$ and scaled $||T(T^(-1)(theta)) - theta||_infinity / max(1, ||theta||_infinity) <= 10^(-13)$; analytical $log |det D T|$ vs. `jax.jacfwd` ($<= 10^(-11)$) and finite differences ($<= 10^(-6)$); pullback density identity ($<= 10^(-11)$). Separate checks cover tie-free permutation equivariance for $d <= 64$ ($<= 10^(-6)$ on $T$ and $rho_"aff"$); selective multi-parent detection (12D: 5/5 split; 100D: isolates $(98, 99)$, non-centers 88 data-poor, keeps 8 data-rich centered); NC Eight Schools identity bypass ($rho_"aff" = 0.549$) and subgraph AD metering; and diagnostics (average-tie ranking, NaN tracking on constant chains, ESS $> C N$ on antithetic AR(1)). The 100D test uses tolerances of $10^(-12)$ for inversion and $10^(-10)$ for the log determinant.

*Benchmark specifications.* (1) 10D/20D Neal's funnel: $v ~ cal(N)(0, 9)$, exact child SD $exp(2.25)$. (2) 12D mixed funnel: 5 data-poor ($sigma_y = 10$) and 5 data-rich ($sigma_y = 0.05$) groups. (3) 100D two-parent funnel: 96 groups across Family A (48 data-poor) and Family B (40 data-poor, 8 data-rich with $sigma_y = 0.1$), plus 2 location hubs and 2 log-scale parents. (4) 10D block Rosenbrock: five 2D pairs ($b = 50$), analytic marginals $X ~ cal(N)(1, 1)$, $Y | X ~ cal(N)(X^2, 1/100)$ (means $(1, 2)$, variances $(1, 6.01)$). (5) 100D rotated Gaussian: $kappa = 10^4$, exact covariance. (6) PosteriorDB: centered/non-centered Eight Schools ($d = 10$, positive-scale Jacobians; NC accuracy reconstructs school effects while diagnostics use raw coordinates) and BLR ($d = 6$). (7) Real-world: Linespots Beta GLMM ($d = 47$, $N = 480$ with positive fix counts, 32 projects, 8 languages, centered intercepts, logit link with mean clipped to $[10^(-7), 1 - 10^(-7)]$ and response to $[10^(-5), 1 - 10^(-5)]$, positive-scale Jacobians) and Bodyfat Gamma-log GLM ($d = 15$, $N = 249$ with Siri response above 1, 13 standardized collinear predictors, Gamma rate = shape / mean).
