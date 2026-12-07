#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling",
  subtitle: "Directional Radial Jets, Pilot-Gated Triangular Maps, and Matrix-Free DPLR Preconditioning",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Gaussian-mixture importance sampling collapses on heavy polynomial tails and yields finite-sample evidence estimates near $Z/M$ on separated multimodal targets under $1/M$ weighting. We present *Jet-IS*, a two-phase importance sampler built on log-radius fourth-order Taylor-mode radial collapse. On local charts combined via a smooth partition of unity, Jet-IS draws Randomized Quasi-Monte Carlo spherical Sobol rays and runs five damped Halley steps of fourth-order Taylor-mode automatic differentiation in log-radius coordinates to fit a sinh-arcsinh Student-$t$ radial proposal per ray. A pilot-gated triangular map handles curved geometries ($d <= 30$), while a matrix-free diagonal-plus-low-rank backend avoids dense $O(d^3)$ factorizations ($d > 150$). Under a two-phase plan/execute split in ideal arithmetic, the frozen estimator is unbiased for $Z$ at any sample size and achieves bounded weights and finite conditional variance for polynomial-envelope targets on affine charts. Across 10D to 500D benchmarks, Jet-IS reaches 91.6% ESS on 10D Student-$t$ (versus 73.4% for shell-scaled $t_5$), adds 8.8 to 15.7 percentage points over a plain triangular map on Rosenbrock and Neal's funnel, and reaches 68.4% to 77.5% ESS on 500D spiked heavy-tailed targets, while Gaussian balance leads on exact Gaussians and curved-target low evidence bias persists.
  ],
  keywords: (
    "Bayesian inference",
    "importance sampling",
    "Taylor-mode automatic differentiation",
    "spherical-radial integration",
    "partition of unity",
    "low-rank preconditioning",
  ),
  bib-path: "/01-jet-sheaf-atlas/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.0pt)

= Introduction

Applied Bayesian workflows often require posterior draws and marginal likelihood estimates in seconds before committing compute to long Markov chain Monte Carlo (MCMC) runs @li2026amortized. Multi-Path Pathfinder @zhang2022pathfinder paired with Pareto Smoothed Importance Sampling (PSIS) @vehtari2024psis serves this role on near-Gaussian targets by fitting quasi-Newton Gaussian approximations along L-BFGS paths and resampling them under uniform $1/M$ weighting.

Two geometric failures limit Gaussian-mixture importance sampling. First, on targets with heavier-than-Gaussian radial tails (such as Student-$t$ or Cauchy posteriors) or radial concentration mismatch in high dimensions @betancourt2017conceptual @vershynin2018high, an elliptical Gaussian proposal decays too fast, causing weights to explode and Pareto $khat$ to exceed $0.7$ @vehtari2024psis. Second, $1/M$ generating-component weighting ignores chart overlap and relative mass: on separated multimodal targets, draws from one mode rarely reach distant modes in finite samples, leaving typical evidence estimates near $Z/M$ (log error near $-log M$). Evaluating the closed-form Gaussian mixture denominator $q_(op("mix"))(theta) = frac(1, M) sum_(j=1)^M q_(j)(theta)$ removes this $-log M$ error on exact Gaussian mixtures (where it outperforms radial jets), but still collapses on heavy polynomial tails.

Spherical-radial integration @monahan1997spherical @bauwens2004adaptive @geweke1989bayesian avoids elliptical tail collapse by decoupling directions $u in S^(d-1)$ from radius $r > 0$. Classical spherical-radial methods expand around a single global origin and evaluate the radial density pointwise, so rays crossing multimodal targets or curved ridges become multimodal in $r$.

We address both failure modes in *Jet-IS*. Given local charts ${(mu_k, L_k)}_(k=1)^M$ discovered during planning, a smooth partition of unity ${rho_(k)(theta)}_(k=1)^M$ defines localized chart densities $ptilde_(k)(theta) = rho_(k)(theta) ptilde(theta)$ whose integrals sum to $Z$ while smoothly down-weighting distant basins along each ray. Inside each chart, we work in unconstrained log-radius polar coordinates $s = log r in RR$. Five damped Halley steps of fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) @bettencourt2019taylor @griewank2008evaluating return exact radial derivatives $(h_0, h_1, h_2, h_3, h_4)$ in scalar forward passes per ray, fitting a closed-form sinh-arcsinh (SAS) Student-$t$ radial proposal @jones2009sinh. Using five damped steps prevents stalling on high-dimensional heavy-tailed targets where the log-radius thin-shell peak shifts by $Delta s = frac(1, 2) log(1 + d/nu)$ ($+2.56$ at $d = 500, nu = 3$). Ray directions use Randomized Quasi-Monte Carlo (RQMC) scrambled Sobol points rotated by an independent Haar-uniform orthogonal matrix per chart @dick2013high @brauchart2015distributing, preserving exact marginal spherical uniformity.

Two gated extensions handle curvature and high dimension without penalizing smooth targets. When straight-ray pilot diagnostics fail ($op("ESS") < 45\%$ or $khat > 0.55$ for $d <= 30$), a Phase 1 gate fits a one-layer parametric triangular diffeomorphism $Psi_k(z)$ via RQMC-ELBO optimization. For $d > 150$, a spectral-residual-gated Matrix-Free Diagonal-Plus-Low-Rank (DPLR) backend replaces $O(d^3)$ dense Hessians and Cholesky factors with $O(k d)$ Lanczos Hessian-vector products, falling back to dense Cholesky when the bulk Ritz spread exceeds $2.5$.

This paper makes three contributions:
1. *Log-radius fourth-order Taylor-mode radial collapse (Jet-IS):* Five damped Halley `jax.experimental.jet` steps in $s = log r$ fit SAS-Student-$t$ radial proposals on smooth partition-of-unity charts with RQMC spherical Sobol rays. In exact arithmetic, this yields finite-sample unbiasedness and bounded weights for polynomial-envelope targets on affine charts (Propositions 1–3, Theorem 1), with a Rao-Blackwellized balance-heuristic option (Theorem 2).
2. *Gated curved-map and Matrix-Free DPLR extensions:* A pilot-gated triangular diffeomorphism ($d <= 30$) and a spectral-residual-gated Matrix-Free DPLR backend ($d > 150$) extend radial jets to curved ridges, funnels, and spiked 500D posteriors.
3. *Empirical characterization and decisive ablations:* Across 10D to 500D analytical targets, `posteriordb` models (against BlackJAX NUTS, Pathfinder, `nutpie`, and `CmdStan`), and three targeted ablations (Map+Gaussian vs. Map+Jet, shell-scaled $t_5$, and mass-covering $alpha = 2$ refinement), we map where radial jets help and where simpler baselines match or lead.

= Related work

*Multi-path Laplace and variational importance sampling.* Pathfinder @zhang2022pathfinder extracts quasi-Newton normal approximations along L-BFGS paths and combines them via $1/M$ importance resampling with PSIS @vehtari2024psis. Multi-modal Laplace mixtures @egea2026multimodal give $O(n^(-1/2))$ Hellinger bounds at local modes, and wrapped Gaussian manifold approximations @hartmann2026beyond push tangent-space Gaussians through closed-form contrast maps. None combine radial Taylor-mode collapse with local partition-of-unity charts.

*Spherical-radial integration.* Monahan and Genz @monahan1997spherical introduced spherical-radial quadrature around a modal center, Geweke @geweke1989bayesian proposed split-$t$ directional sampling, Bauwens et al. @bauwens2004adaptive developed adaptive radial CDF inversion, and Bilodeau et al. @bilodeau2024stochastic analyzed adaptive Gauss-Hermite convergence. These single-origin methods evaluate radial densities pointwise without local charts or Taylor-mode AD.

*Triangular transport maps and multiple importance sampling.* The curved chart $Psi_k$ in Section 3.3 is a one-layer parametric triangular diffeomorphism (an autoregressive flow) fitted by reverse-KL ELBO, connecting to flow-based importance sampling and warp bridge sampling @meng1996simulating @gronau2020bridgesampling. For chart combination, Veach and Guibas @veach1995optimally established the balance heuristic, extended by defensive mixtures @owen2000safe, adaptive MIS @cornuet2012adaptive @martino2017layered @bugallo2017adaptive, generalized MIS rankings @elvira2019generalized, and multi-state bridge sampling @shirts2008statistically. Jet-IS pairs an $O(N)$-jet extended-space PoU estimator with its $O(N M)$-jet balance-heuristic counterpart while keeping Phase 2 weights unbiased.

*Taylor-mode automatic differentiation.* Univariate Taylor arithmetic propagates $K$-th order directional derivatives in $O(K^2)$ scalar operations without forming $d times d$ Hessians @griewank2008evaluating. Bettencourt et al. @bettencourt2019taylor implemented Taylor-mode AD in JAX (`jax.experimental.jet`), with recent graph-collapsing extensions @dangel2025collapsing and molecular physics applications @yachmenev2025vibrojet. Jet-IS applies univariate fourth-order Taylor-mode AD in log-radius coordinates to fit analytical SAS-Student-$t$ proposals per ray.

= Mathematical formulation

Let $ptilde(theta) = exp(ell(theta))$ be an unnormalized target density on $RR^d$ with unknown normalizing constant $Z = integral_(RR^d) ptilde(theta) d theta$. Planning produces $M$ local charts ${(mu_k, L_k)}_(k=1)^M$ with origins $mu_k in RR^d$ and positive-definite covariances $Sigma_k = L_k L_k^T succ 0$.

== Smooth partition-of-unity atlas decomposition

With overlap temperature $beta > 0$ (default $beta = 2.0$), we define the smooth partition of unity
$ rho_(k)(theta) = frac(exp(-frac(1, 2 beta) norm(L_(k)^(-1)(theta - mu_k))_2^2 - log |det L_k|), sum_(j=1)^M exp(-frac(1, 2 beta) norm(L_(j)^(-1)(theta - mu_j))_2^2 - log |det L_j|)). $ <eq:pou>
Pointwise, $rho_(k)(theta) > 0$ and $sum_(k=1)^M rho_(k)(theta) equiv 1$. Localized chart densities $ptilde_(k)(theta) := rho_(k)(theta) ptilde(theta)$ have chart normalizing constants
$ Z_(k)^(op("PoU")) := integral_(RR^d) rho_(k)(theta) ptilde(theta) d theta. $ <eq:zk>

#proposition(title: "Exact PoU decomposition and extended-space unbiasedness")[
  Assume $0 < Z < infinity$. For any atlas ${(mu_k, L_k)}_(k=1)^M$, strictly positive allocation probabilities $tilde(pi)_1, dots, tilde(pi)_M > 0$ ($sum_(k=1)^M tilde(pi)_k = 1$), and normalized chart proposals $q_(k)(theta)$ with full support a.e. on $RR^d$ (allowing measure-zero exclusions such as ${mu_k}$), we have $sum_(k=1)^M Z_(k)^(op("PoU")) = Z$. Under $Q(k, theta) = tilde(pi)_k q_(k)(theta)$ on ${1, dots, M} times RR^d$, the extended-space weight
  $ w_(op("PoU"))(k, theta) = frac(rho_(k)(theta) ptilde(theta), tilde(pi)_k q_(k)(theta)) $
  satisfies $EE_(Q)[w_(op("PoU"))(k, theta) f(theta)] = integral_(RR^d) ptilde(theta) f(theta) d theta$ for every $f in L^1(ptilde d theta)$, and in particular $EE_(Q)[w_(op("PoU"))(k, theta)] = Z$.
]

(Proof in @app:proofs.) Because $sum_k rho_(k) equiv 1$, overlapping charts never double-count mass, and along any ray exiting chart $k$ toward another basin $j != k$, $log rho_(k)(theta)$ smoothly down-weights distant modes without truncating $RR^d$ (when $M = 1$, $rho_(1) equiv 1$).

== Log-radius polar coordinates, RQMC-ACG rays, and fourth-order jet collapse

Inside chart $k$, we parameterize $RR^d without {mu_k}$ by unit direction $u in S^(d-1)$ and unconstrained log-radius $s = log r in RR$:
$ theta = Phi_(k)(s, u) = mu_k + e^s L_k u, quad d theta = |det L_k| e^(d s) d s d sigma(u), $ <eq:polar>
where $d sigma(u)$ is surface-area measure on $S^(d-1)$ with total area $Omega_d = 2 pi^(d/2) / Gamma(d/2)$.

To combine RQMC variance reduction @dick2013high @brauchart2015distributing with optional Angular Central Gaussian (ACG) directional tilting @tyler1987statistical (shape $Lambda_k = A_k A_k^T succ 0$), we map $R_k$ scrambled Sobol points $v_(k,r) in [0, 1)^d$ (clipped to $[10^(-12), 1 - 10^(-12)]$) through $z'_(k,r) = Phi^(-1)(v_(k,r))$ (replacing exact zeros with $e_1$), apply an independent Haar-uniform random orthogonal rotation $Q_k in O(d)$, and project through $A_k$:
$ u_(k,r) = frac(A_k z_(k,r), norm(A_k z_(k,r))_2), quad z_(k,r) = Q_k z'_(k,r). $ <eq:acg_sample>
Conditional on any nonzero prevector $z'_(k,r)$, $Q_k z'_(k,r) / norm(z'_(k,r))_2$ is exactly uniform on $S^(d-1)$ (even for non-power-of-2 Sobol prefixes), giving every ray $u_(k,r)$ the exact marginal ACG log-density
$ log q_(k,op("ang"))(u) = -log Omega_d - frac(1, 2) log |det Lambda_k| - frac(d, 2) log(u^T Lambda_(k)^(-1) u) = -log Omega_d - log |det A_k| - frac(d, 2) log norm(A_(k)^(-1) u)_2^2. $ <eq:acg_density>
Setting $Lambda_k = I_d$ recovers the uniform law $Omega_d^(-1)$ on $S^(d-1)$; Phase 1 ACG shrinkage and eigenvalue bounds are detailed in @app:impl.

#proposition(title: "Exact ACG normalization and Jacobian on S^(d-1)")[
  For any symmetric positive-definite $Lambda_k = A_k A_k^T succ 0$ on $RR^d$, $u = A_k z / norm(A_k z)_2$ (for any rotationally invariant nonzero $z$) has exact normalized density $q_(k,op("ang"))(u) = Omega_d^(-1) |det Lambda_k|^(-1/2) (u^T Lambda_(k)^(-1) u)^(-d/2)$ with respect to $d sigma(u)$, satisfying $integral_(S^(d-1)) q_(k,op("ang"))(u) d sigma(u) = 1$ and $0 < c_(min) <= q_(k,op("ang"))(u) <= c_(max) < infinity$ on $S^(d-1)$.
]

(Proof in @app:proofs.) Along a fixed ray $u in S^(d-1)$, folding the polar volume factor $e^(d s)$ into the localized log-density gives the 1D radial log-target:
$ h_(k,u)(s) := ell(mu_k + e^s L_k u) + log rho_(k)(mu_k + e^s L_k u) + d dot s. $ <eq:hku>

Starting from $s_0 = frac(1, 2) log d$, we run five damped Halley steps using fourth-order `jax.experimental.jet` on $s |-> h_(k,u)(s)$ @griewank2008evaluating @bettencourt2019taylor with decreasing step caps $(3.0, 2.0, 1.5, 1.0, 0.5)$ on $[-10, 10]$:
$ Delta_(op("Halley")) = -frac(2 h_1 h_2, 2 h_2^2 - h_1 h_3), $ <eq:halley>
falling back to clipped gradient ascent when $h_2 >= -kappa_(min)$ ($kappa_(min) = 0.25$) or $2 h_2^2 - h_1 h_3 <= 0$. The fifth step returns $s^* = s_5$ alongside the fourth-order derivatives $(h_2, h_3, h_4)$ at $s_4$; because sampling and density evaluation call the identical deterministic function of $(k, u)$, this one-step lag preserves exact normalization (five safeguarded steps carry no general mode-convergence guarantee). Setting $kappa_2 = clip(-h_2, kappa_(min), 10^6)$, $gamma_3 = h_3 / kappa_2^(3/2)$, and $gamma_4 = h_4 / kappa_2^2$ (with safe defaults $kappa_2 = 1, gamma_3 = gamma_4 = 0$ on nonfinite values), we form a sinh-arcsinh (SAS) Student-$t$ proposal $q_(k,op("rad"))(s | u)$ @jones2009sinh pushed forward from $xi tilde.op t_eta(0, 1)$ ($eta = 5$):
$ s = s_(op("loc")) + tau sinh(frac(arcsinh(xi) + epsilon, delta)), quad xi = sinh(delta arcsinh(frac(s - s_(op("loc")), tau)) - epsilon), $ <eq:sas>
with deterministic parameters ($beta_(op("infl")) = 1.08$)
$ delta = clip(1.0 - 0.12 gamma_4, 0.90, 1.40), quad epsilon = clip(gamma_3 / 3.0, -0.90, 0.90), $
$ tau = beta_(op("infl")) sqrt(frac(1 + delta^2 / eta, kappa_2)), quad s_(op("loc")) = s^* - tau sinh(epsilon / delta). $ <eq:sas_params>
At $xi = 0, epsilon = 0$, the second derivative of $log q_(k,op("rad"))$ matches $-kappa_2 / beta_(op("infl"))^2$ (for $epsilon != 0$, @eq:sas_params is a derivative-informed heuristic). Writing $y = (s - s_(op("loc"))) / tau$, the exact radial and Euclidean chart log-densities are
$ log q_(k,op("rad"))(s | u) = log t_eta(xi) + log delta - log tau + frac(1, 2) log(1 + xi^2) - frac(1, 2) log(1 + y^2), $ <eq:logq_rad>
$ log q_(k)(theta) = log q_(k,op("rad"))(s_k | u_k) + log q_(k,op("ang"))(u_k) - log |det L_k| - d dot s_k. $ <eq:logq_chart>
Because $(s_(op("loc")), tau, epsilon, delta)$ is a deterministic measurable function of $(k, u)$ with $tau, delta, eta > 0$ and $Lambda_k succ 0$ frozen in Phase 1, $integral_(RR^d) q_(k)(theta) d theta = 1$ identically regardless of target non-Gaussianity or Taylor truncation error.

#theorem(title: "Heavy-tail dominance in log-radius coordinates for affine charts")[
  Fix a frozen affine atlas $cal(A)$ with invertible chart factors $L_k$ (including invertible DPLR factors). Suppose $ptilde(theta) <= C_1 (1 + norm(theta)_2)^(-(nu + d))$ for constants $C_1, nu > 0$ (covering all multivariate Student-$t$ and Cauchy posteriors, as well as straight-ray Neal's funnel, though not the curved-chart runs in Section 5). Then along every chart $k$ and direction $u in S^(d-1)$, $exp(h_(k,u)(s)) = O(e^(-nu s))$ as $s -> +infinity$ and $O(e^(d s))$ as $s -> -infinity$, so
  $ sup_(s in RR) frac(exp(h_(k,u)(s)), q_(k,op("rad"))(s | u)) = M_(k)(u) < infinity. $
  Under the compact parameter clamps in @eq:sas_params, $sigma_(min)(L_k) > 0$, and $q_(k,op("ang"))(u) >= c_(min) > 0$ (Proposition 2), $M_(k)(u)$ is uniformly bounded over $u in S^(d-1)$ with constants depending on $cal(A)$, yielding $sup_(theta in RR^d without {mu_k}) w_(op("PoU"))(k, theta) < infinity$ and finite conditional IS variance given $cal(A)$ for every $f in L^2(p)$.
]

(Proof in @app:proofs.) Passing to $s = log r$ removes the $r = 0$ boundary and turns any polynomial Euclidean envelope into exponential tails in $s$, which a Student-$t$ law dominates for every $nu > 0$. Three caveats apply: Theorem 1 is qualitative (constants grow like $exp(d S_0)$ over the clamp range, and unconditional variance over random planners $cal(A)$ is not implied); it does not cover nonlinear curved charts @eq:curved_psi (for example, $Psi(a, b) = (a, b + a^2)$ has Cartesian proposal density $O(t^(-4))$ along a strip around $(t, 0)$, which a bivariate Cauchy target $asymp t^(-3)$ dominates); and centered Eight Schools violates $ptilde <= C_1$ at its $tau -> 0$ throat.

== Gated extensions: curved triangular maps and Matrix-Free DPLR

*Phase 1 unary chart allocation.* During Phase 1 ($omega_(op("plan"))$ only), $N_0 = R_0 G$ pilot draws per chart yield unary log-mass estimates $hat(z)_k = log hat(Z)_(k)^(op("unary"))$ and frozen defensive allocation probabilities $pi_k = (1 - epsilon_(op("def"))) softmax(hat(z))_k + epsilon_(op("def"))/M$ ($epsilon_(op("def")) = 0.05$). Overlap-graph bridge synchronization for multi-chart curved manifolds is deferred to Section 6 because every benchmark here resolves to either a single chart or separated modes with zero overlap edges.

*Pilot-gated curved-chart triangular radial jets ($d <= 30$).* Straight rays lose solid angle on curved ridges and multiscale funnels. If every straight-ray chart achieves pilot ESS $>= 45\%$ and $khat <= 0.55$, curved fitting is skipped. Otherwise ($d <= 30$), Phase 1 fits a one-layer parametric triangular diffeomorphism $Psi_k: RR^d -> RR^d$ with $2d + 2d(d-1)$ parameters:
$ Psi_k(z) = mu_k + Q_k (exp(clip(log s_k + alpha_k(z), -14, 14)) dot.o z + C_k z + W_k (z^(dot.o 2))), quad alpha_k(z) = c_(max) tanh((A_k z) / c_(max)), $ <eq:curved_psi>
where $Q_k = Q_(0,k)(I - S_k)(I + S_k)^(-1) in op("SO")(d)$ ($S_k$ skew-symmetric), $c_(max) = 12.0$, and $A_k, C_k, W_k$ are strictly lower-triangular. Each coordinate of $y = Q_k^T (theta - mu_k)$ is affine in $z_i$ with positive slope given $z_(<i)$, so $Psi_k$ is a global bijection with $O(d^2)$ inverse via forward substitution and a.e. log-determinant
$ log |det D Psi_k(z)| = sum_(i=1)^d clip(log s_(k,i) + alpha_(k,i)(z_(<i)), -14, 14) quad "a.e." $ <eq:curved_logdet>
(On a 6D double-precision check, inverse residual is $9.7 times 10^(-16)$ and log-determinant agrees with JAX's full Jacobian within $1.7 times 10^(-16)$.) Along curved rays $gamma_(k,u)(s) = Psi_k(e^s u)$, five-step damped Halley `jax.experimental.jet` traces directly through the pullback density $h_(k,u)(s) = ell(Psi_k(e^s u)) + log |det D Psi_k(e^s u)| + log rho_k(Psi_k(e^s u)) + d dot s$.

When adopted (after passing an independent Phase 1 validation pilot), $Psi$ replaces the straight-ray atlas ($M = 1, L = I_d, rho = 1$). Both analytical curved benchmarks in Section 5 lie inside or nearly inside @eq:curved_psi in natural coordinate order: 10D Rosenbrock via $mu + C z + W z^(dot.o 2)$, and 10D Neal's funnel via $exp(alpha_i(z_1))$ up to $tanh$ saturation at $c_(max) = 12$. The three-step fitting procedure (Gaussian RQMC-ELBO warm-start, whitened Hessian-variation PCA ordering, and safeguarded L-BFGS-B) is given in @app:impl.

*Matrix-Free DPLR preconditioning ($d > 150$).* To avoid $O(d^3)$ dense Hessians and Cholesky factorizations, we fit a symmetric square-root Diagonal-Plus-Low-Rank (DPLR) precision factor at each chart origin:
$ hat(P)_k = D_k^(1/2) (I_d + Q_k diag(mu_k - 1) Q_k^T) D_k^(1/2), quad Q_k in RR^(d times k), quad Q_k^T Q_k = I_k, quad mu_k > 0. $ <eq:dplr>
Forward rays $L_k u$, inverse whitening $L_k^(-1)(theta - mu_k)$, PoU Mahalanobis forms, and $log |det L_k| = -frac(1, 2) sum_i log D_(k,i) - frac(1, 2) sum_j log mu_(k,j)$ all evaluate in $O(k d)$ without materializing a $d times d$ matrix (roundtrip error $1.1 times 10^(-15)$, log-determinant agreement $9.1 times 10^(-13)$). Factors are fitted matrix-free via Deflated Two-Stage Lanczos/HVP ($k = 16$, $m = 28$ CGS2 steps, $64$ Rademacher HVP probes; @app:impl). The $m - k$ uncaptured bulk Ritz values yield an empirical fallback heuristic, $op("Spread")_k = max(mu_(op("bulk"))) / min(mu_(op("bulk")))$: values $> 2.5$ trigger fallback to dense Cholesky (separating spiked targets at $1.1$–$1.4$ from continuous spectra at $> 9$).

== Extended-space PoU vs. Rao-Blackwellized balance heuristic

Given frozen atlas $cal(A)$, Phase 2 requires $R_(op("tot")) >= M$ and $n_(op("pairs")) >= 1$, allocating $R_k >= 1$ rays per chart via largest-remainder rounding ($tilde(pi)_k = R_k / R_(op("tot"))$). Along each ray $u_(k,r) tilde.op op("ACG")(Lambda_k)$, we draw $G = 2 n_(op("pairs"))$ antithetic radial points $(xi, -xi)$ and map via @eq:sas.

We support two exact weighting schemes:
1. *$O(N)$-jet extended-space PoU:* Evaluates $q_(k)(theta)$ only on the generating chart $k$ ($w_(op("PoU"))(k, theta) = rho_(k)(theta) ptilde(theta) / (tilde(pi)_k q_(k)(theta))$), costing $O(1)$ jet calls per draw plus $O(M d^2)$ for $rho_(k)$.
2. *Rao-Blackwellized $O(N M)$-jet balance heuristic (MIS):* Conditioning $w_(op("PoU"))$ on $theta$ integrates out $k$, recovering Veach and Guibas's balance heuristic @veach1995optimally @elvira2019generalized:
$ w_(op("MIS"))(theta) := EE_(Q)[w_(op("PoU"))(k, theta) | theta] = frac(ptilde(theta), sum_(j=1)^M tilde(pi)_j q_(j)(theta)). $ <eq:wmis>

#theorem(title: "Single-draw variance reduction of Rao-Blackwellized balance heuristic")[
  For any measurable $f$ with $EE_(Q)[(w_(op("PoU"))(k, theta) f(theta))^2] < infinity$, under a single draw $(k, theta) tilde.op Q$ (and thus for i.i.d. draws from $Q$),
  $ Var_(Q)(w_(op("MIS"))(theta) f(theta)) <= Var_(Q)(w_(op("PoU"))(k, theta) f(theta)), $
  with equality if and only if $w_(op("PoU"))(k, theta) f(theta)$ is a.s. independent of $k$ given $theta$ (e.g., when $M = 1$).
]

(Proof in @app:proofs.) Because Phase 2 uses stratified counts $R_k$, RQMC rays, and antithetic pairs, variance ordering of the full estimator is empirical rather than a corollary of Theorem 2.

#proposition(title: "Unbiasedness under two-phase plan/execute splitting")[
  If the frozen atlas $cal(A)$ depends solely on $omega_(op("plan"))$, $R_(op("tot")) >= M$, $n_(op("pairs")) >= 1$, and Phase 2 draws ${(theta_n, k_n)}_(n=1)^N$ and computes $Zhat = frac(1, N) sum_(n=1)^N w_n$ (using $w_(op("PoU"))$ or $w_(op("MIS"))$) solely from an independent key $omega_(op("exec"))$, discarding all Phase 1 target evaluations, then in ideal arithmetic $EE[Zhat | cal(A)] = Z$ a.s. and $EE[Zhat] = Z$ for every finite $N$.
]

(Proof in @app:proofs.)

= Algorithm

Algorithm 1 summarizes the two-phase procedure; numerical stabilization details (`logsumexp` primal shift for `jet`, 16-slot padding, and scaled-norm inverse precision) appear in @app:impl. Across all 215,040 draws in our 210 main-suite runs, we observed zero center hits and zero nonfinite coordinates or weights.

#algorithm(title: "Two-Phase Jet-IS")[
  *Inputs:* Target log-density $ell(theta)$, dimension $d$, independent keys $omega_(op("plan")), omega_(op("exec"))$, pilot rays $R_0$, execution rays $R_(op("tot")) >= M$, radial pairs $n_(op("pairs")) >= 1$, weighting mode (PoU or MIS).
  + *Stage 0 (Chart discovery, $omega_(op("plan"))$ only):* Run multi-start L-BFGS-B (up to 32 starts for $d <= 30$, 12 for $d > 30$, bounded to $[-15, 15]^d$), filter non-stationary ($norm(nabla ell)_infinity > 10^(-2)$) and low-density ($> 25$ nats below peak) endpoints, fit dense regularized Cholesky factors ($d <= 150$) or Matrix-Free DPLR ($d > 150$, falling back to dense if $op("Spread")_k > 2.5$), and merge scouts within symmetric Mahalanobis distance $< 1.5$. If $M = 1$ and $d <= 30$, run a 768-draw $t_(1.5)$ defensive probe to seed tangent charts if ESS $< 12\%$, mean shift $> 1.5$, or boundary divergence occurs.
  + *Stage 1 (Pilot jets and curved-chart gate, $omega_(op("plan"))$ only):* Draw $R_0$ pilot rays per chart via five damped Halley `jax.experimental.jet` steps on @eq:hku to estimate $hat(z)_k$, pilot ESS, and $khat_k$. If $d <= 30$ and any chart has pilot ESS $< 45\%$ or $khat_k > 0.55$, fit @eq:curved_psi from a Gaussian RQMC-ELBO warm-start and whitened Hessian-variation PCA basis (@app:impl), adopting it only if an independent validation pilot confirms higher ESS or lower $khat$. Freeze $cal(A)$ and defensive allocations $pi_k$.
  + *Stage 2 (Frozen RQMC execution, $omega_(op("exec"))$ only):* Allocate $R_k >= 1$ rays ($sum_k R_k = R_(op("tot"))$), draw Haar-rotated scrambled Sobol rays (or Gaussian rays for DPLR) projected through $A_k$, sample $G = 2 n_(op("pairs"))$ antithetic radial points per ray in a vectorized `jax.vmap` batch, and return draws, $w_(op("PoU"))$ or $w_(op("MIS"))$, $log Zhat$, and diagnostics.
]

= Experiments

We evaluate Jet-IS in double-precision JAX (0.12.1) and SciPy (1.18.1) on six analytical benchmarks with known $log Z = 0$ and exact samplers: (1) *10D Student-$t$* ($nu = 2.5$, AR(1) scale $0.5^(|i-j|)$), (2) *4-mode 10D GMM* (asymmetric weights, $sigma = 0.6$), (3) *8-mode 20D GMM* ($sigma = 0.6$), (4) *100D ill-conditioned Gaussian* (Haar-rotated, $kappa = 10^4$), (5) *10D Rosenbrock* (five 2D banana pairs, $b = 25$), and (6) *10D Neal's funnel* ($v tilde.op cal(N)(0, 3^2), x_i | v tilde.op cal(N)(0, e^v)$).

Seven exact-IS methods are compared across 5 seeds at $N = 1,024$ frozen Phase 2 draws ($R_(op("tot")) = 256, n_(op("pairs")) = 2, R_0 = 32$): *Jet-Sheaf (PoU)*, paired *Jet-Sheaf (MIS)*, straight-ray isotropic control *Jet-Sheaf (Iso PoU)*, *Flat Multi-Path Laplace* ($1/M$ weighting on Stage 0 charts), paired *Gaussian Balance (MIS)*, mode-Hessian *Student-$t$ (df=5) Balance* (which underestimates heavy-tailed radial shells by $frac(1, 2) log(1 + d/nu)$ without rescaling; we test shell-scaled $t_5$ in Section 5.4), and *Single-Origin Jet* ($M = 1$). We report Kish weight ESS/$N$ (measuring weight concentration under dependent RQMC/antithetic draws), $|log Zhat - log Z|$, 2-Sliced Wasserstein Distance (SWD, 128 projections), mode TVD, grid-averaged Zhang-Stephens Pareto $khat$ @vehtari2024psis, Phase 2 Exec (s), and end-to-end Wall (s) (partially warmed on CPU; @app:impl).

== Main benchmark results

@fig:ess, @fig:logz, and @tab:main summarize the main benchmark across all six targets; @tab:multimodal isolates the separated mixtures, while @fig:khat and @tab:nerve report Pareto $khat$ and planner activation.

#figure(
  image("../results/figures/fig1_ess_comparison.svg", width: 96%),
  caption: [Importance sampling efficiency (ESS ratio %, mean $plus.minus$ 1 SD across 5 seeds, $N = 1,024$ frozen draws). Jet-Sheaf Atlas reaches $91.6\%$ ESS on 10D Student-$t$, $89.7\%$ on 100D Gaussian, $89.8\%$–$90.2\%$ on 4- and 8-mode GMMs, and activates pilot-gated curved charts to reach $83.7\%$ on Neal's funnel and $57.9\%$ on 10D Rosenbrock.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_logz_error.svg", width: 96%),
  caption: [Absolute normalizing-constant error $|log Zhat - log Z|$ on a log scale (exact $log Z = 0$, floored at $10^(-4)$, dashed line at $0.05$). Flat $1/M$ Laplace sits near $log M$ on separated GMMs; Gaussian Balance (MIS) reaches $10^(-10)$ on GMMs but fails on Student-$t$, Rosenbrock, and Neal's funnel. Jet-Sheaf holds $0.005$ to $0.025$ across all six targets.],
) <fig:logz>

#figure(
  text(size: 6.3pt)[#include "../results/tables/tab1_main_benchmark.typ"],
  caption: [Main benchmark summary across six analytical targets and seven methods (mean $plus.minus$ 1 SD over 5 seeds, $N = 1,024$ Phase 2 draws, partially warmed on CPU). Negative $khat$ indicates a bounded observed upper tail and does not certify global mode coverage. Exec (s) is Phase 2 only; Wall (s) includes discovery and planning.],
) <tab:main>

Four main patterns emerge:
- *Heavy polynomial tails (10D Student-$t$, $nu = 2.5$):* Gaussian Balance collapses to $1.6\%$ ESS ($|log Zhat| = 0.905, khat = 1.01$) and unscaled mode-Hessian $t_5$ reaches $4.7\%$. Jet-IS keeps a single straight chart ($M = 1.0$) and achieves $91.6\%$ ESS, $|log Zhat| = 0.005$, and $khat = -1.75$ in $0.03$–$0.09$ s Phase 2 time. Single-Origin Jet and Iso PoU match in ESS, confirming that log-radius radial collapse drives the gain.
- *Separated multimodal mixtures (@tab:multimodal):* Single-Origin Jet misses $M - 1$ modes (TVD $0.650$ and $0.820$) despite reporting $khat = -1.79$ and $90.4\%$ ESS, illustrating that negative $khat$ never certifies mode coverage. Flat $1/M$ Laplace visits all modes but sits near $Z/M$ ($|log Zhat| = 1.386 approx log 4$ and $2.079 approx log 8$). Paired Gaussian Balance (MIS) removes this bias and leads on exact Gaussian mixtures ($92.6\%$–$94.3\%$ ESS, $|log Zhat| <= 1.2 times 10^(-10)$). Jet-IS reaches $89.8\%$–$90.2\%$ ESS and $|log Zhat| = 0.005$–$0.006$ (beating $t_5$ Balance at $55.2\%$–$67.3\%$); both mixtures have zero overlap edges (@tab:nerve), so gains come from Stage 0 discovery and weighting.
- *100D ill-conditioned Gaussian ($kappa = 10^4$):* Merging collapses scouts to $M = 1.0$. Exact Gaussian baselines achieve $100.0\%$ ESS; Jet-IS reaches $89.7\%$ ESS ($|log Zhat| = 0.006$, $khat = -1.77$, $0.46$ s Exec, $61.75$ s Wall dominated by 100D L-BFGS-B scouts), outperforming mode-Hessian $t_5$ Balance ($29.6\%$).
- *Curved geometries (10D Neal's funnel and Rosenbrock; @fig:khat, @tab:nerve):* The curved-chart gate activates on 5/5 seeds of both targets and 0/5 seeds of the other four. On Neal's funnel, Jet-IS lifts ESS from $9.4\%$ (Iso PoU) to $83.7\%$ ($|log Zhat| = 0.014$, mean $khat = 0.51$, max $0.88$). On Rosenbrock, where all straight-ray and elliptical baselines fall below $1\%$ ESS, Jet-IS reaches $57.9\%$ ESS ($|log Zhat| = 0.025, khat = 0.31$), limited by finite-batch L-BFGS-B optimization rather than map expressivity. However, right-skewed weights produce systematic *low* evidence bias despite Proposition 3: 5/5 funnel runs (mean $log Zhat = -0.0136$) and 4/5 Rosenbrock runs (mean $-0.0247$) fall below truth. For any output rotation $R in op("SO")(d)$, $(R mu, R Q, g)$ represents $R Psi$ identically, so any rotation gap arises from finite-batch optimization or the empirical PCA ordering rather than representational capacity.

#figure(
  include "../results/tables/tab2_multimodal.typ",
  caption: [Multimodal ablation on 4-mode (10D) and 8-mode (20D) GMMs (mean $plus.minus$ 1 SD, 5 seeds). Paired Gaussian Balance (MIS) beats Jet-Sheaf on exact Gaussian mixtures; both GMMs have zero overlap edges.],
) <tab:multimodal>

#figure(
  image("../results/figures/fig3_pareto_khat.svg", width: 96%),
  caption: [Grid-averaged Zhang-Stephens Pareto $khat$ across 5 seeds (capped at $2.5$; zero failures). Dotted ($0.5$) and dashed ($0.7$) lines mark standard PSIS guides @vehtari2024psis.],
) <fig:khat>

#figure(
  text(size: 6.9pt)[#include "../results/tables/tab3_cech_nerve.typ"],
  caption: [Atlas topology, curved-chart activation, Phase 1 adaptive counts, overlap-graph statistics, cycle residual $h_(op("nerve"))$, Pareto $khat$, and evidence error for Jet-Sheaf (PoU). Adopted curved charts replace the atlas with a fresh single-chart map ($M = 1.0$).],
) <tab:nerve>

== External comparisons: NUTS, Pathfinder, and `posteriordb`

We compare Jet-IS ($N = 1,024$ Phase 2 draws, 3 seeds) against BlackJAX window-adapted NUTS @cabezas2024blackjax (4 chains, 250 warmup, 300 draws/chain = 1,200 draws) and Multi-Path Pathfinder @zhang2022pathfinder (8 paths, $N = 1,024$ raw importance draws without PSIS smoothing) on three analytical targets (@tab:sota_a) and four `posteriordb` models @magnusson2024posteriordb (@tab:sota_b): Bayesian linear regression (BLR, 6D), a 5D two-component mixture, and non-centered and centered Eight Schools (10D). Dedicated evidence baselines (bridge sampling, SMC/AIS, nested sampling) are not run. Two fairness caveats apply: Jet-IS uses up to 32 Stage 0 starts versus 8 for Pathfinder and 4 for NUTS, and Jet-IS wall times on `posteriordb` ($24.4$–$48.7$ s) exceed BlackJAX NUTS ($8.3$–$11.9$ s); moreover, Kish IS ESS/$N$ and MCMC min-coordinate ESS/$N$ are distinct metrics.

#figure(
  text(size: 7.4pt)[#include "../results/tables/tab4a_sota_analytical.typ"],
  caption: [External comparison (Panel A: analytical targets, 3 seeds; $N = 1,024$ Phase 2 draws for Jet-IS, 1,200 for NUTS). ESS (%) is Kish ESS/$N$ for IS and min-coordinate ESS/$N$ for NUTS.],
) <tab:sota_a>

#figure(
  text(size: 7.4pt)[#include "../results/tables/tab4b_sota_posteriordb.typ"],
  caption: [External comparison (Panel B: `posteriordb` models, 3 seeds). Moments are scored against `posteriordb` reference draws (RMS $z$ near $0.02$–$0.03$ is the reference Monte Carlo floor). Jet-IS wall times are $24.4$–$48.7$ s vs. $8.3$–$11.9$ s for BlackJAX NUTS.],
) <tab:sota_b>

On the analytical panel (@tab:sota_a), Jet-IS holds $91.5\%$ ESS on 10D Student-$t$ (Pathfinder $10.2\%$), recovers all four modes of the 4-mode GMM (TVD $0.007$, where NUTS traps at $Rhat = 7.12$ and Pathfinder has $|log Zhat| = 1.405$), and reaches $82.5\%$ ESS on Neal's funnel ($|log Zhat| = 0.011$, SWD $8.40$ vs. $9.20$ for BlackJAX NUTS with $3.3$ divergences/run).

On `posteriordb` (@tab:sota_b), exact 1D-quadrature reference evidences for the implemented unnormalized kernels are $log Z = -195.660736$ (BLR) and $-32.004495$ (both Eight Schools parameterizations). On BLR and the 5D mixture, straight-chart Jet-IS matches reference moments (RMS $z = 0.019$–$0.021$, BLR $|log Zhat|$ MAE $0.0054$) while Pathfinder collapses on BLR ($1.0\%$ ESS). On non-centered Eight Schools, curved Jet-IS matches NUTS (RMS $z = 0.032$ vs. $0.035$, $|log Zhat|$ MAE $0.0129$). On centered Eight Schools, Jet-IS achieves $40.5\% plus.minus 23.4\%$ ESS and RMS $z = 0.063$ (NUTS averages $27.0$ divergences/run, RMS $z = 0.106$; Pathfinder collapses at $0.6\%$ ESS), but all 3 seeds underestimate $log Z$ (MAE $0.0726$, bringing curved-target runs below truth to 12/13), and the highest-ESS seed ($67.6\%$) has the largest evidence error ($0.1511$), showing Kish ESS under dependent draws does not bound per-run evidence error.

*Cross-engine compiled NUTS verification (`nutpie` 0.16.11 and `CmdStan` 2.40.0).* On an uncontended 2-vCPU VM (4 chains, 3 seeds, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.6 times 10^(-14)$; @tab:colab_nuts), both compiled engines still fail to mix on the 4-mode GMM ($Rhat = 1.53$–$1.60$), overlap Jet-IS on centered Eight Schools (RMS $z = 0.071$–$0.077$) in $0.19$–$0.30$ s post-compilation sampling, and achieve 3x to 4.4x *lower* SWD than Jet-IS on Neal's funnel ($1.90$ for `CmdStan`, $2.81$ for `nutpie`, vs. $8.40$ for Jet-IS) despite $1.0$–$4.3$ divergences/run.

#figure(
  text(size: 7.4pt)[
    #table(
      columns: 10,
      align: (left, left, right, right, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 4pt, y: 4pt),
      table.hline(stroke: 1.0pt),
      table.header([*Target*], [*Engine*], [*Comp. (s)*], [*Samp. (s)*], [*Divs*], [*Max $Rhat$*], [*Min-ESS*], [*TVD / RMS z*], [*SD err*], [*SWD*]),
      table.hline(stroke: 0.6pt),
      [4-mode 10D GMM], [`nutpie` 0.16.11], [28.9], [0.21], [0.0], [1.597], [6.8], [0.317 (TVD)], [--], [0.710],
      [4-mode 10D GMM], [`CmdStan` 2.40.0], [15.8], [0.15], [0.0], [1.530], [7.1], [0.400 (TVD)], [--], [0.966],
      [10D Neal's funnel], [`nutpie` 0.16.11], [27.3], [0.23], [1.0], [1.156], [25.3], [0.210 (z)], [0.609], [2.814],
      [10D Neal's funnel], [`CmdStan` 2.40.0], [14.4], [0.36], [4.3], [1.220], [24.0], [0.138 (z)], [0.496], [1.899],
      [Eight Schools (ctr)], [`nutpie` 0.16.11], [30.0], [0.19], [10.7], [1.063], [102.4], [0.071 (z)], [0.068], [--],
      [Eight Schools (ctr)], [`CmdStan` 2.40.0], [16.1], [0.30], [32.3], [1.048], [115.9], [0.077 (z)], [0.067], [--],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Uncontended 2-vCPU NUTS cross-check (3-seed means, 4 chains, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.6 times 10^(-14)$; folded rank-normalized split $Rhat$). Compiled NUTS outperforms Jet-IS in SWD on Neal's funnel by 3x–4.4x.],
) <tab:colab_nuts>

== High-dimensional scale-up: Matrix-Free DPLR ($d = 100$ to $500$)

We benchmark Matrix-Free DPLR ($k = 16, m = 28, 64$ probes) against Dense Cholesky and DPLR Gaussian / mode-Hessian $t_5$ balance across $d in {100, 250, 500}$ (3 seeds, $N = 1,024$, supplied centers, JIT-warmed; excluding Stage 0 discovery and dispatch) on four targets: *Spiked Gauss* ($M = 1, r = 8, kappa approx 10^4$), *Spiked $t$* ($M = 1, nu = 3, r = 8$), *Spiked $t$-Mix* ($M = 4, nu = 4, r = 6$), and adversarial *Dense Cont. Gauss* (continuous geometric spectrum $10^(-2)$ to $10^2$). @tab:highd shows a 42-group subset of the 72 benchmarked groups.

#figure(
  text(size: 6.5pt)[#include "../results/tables/tab5_highd_dplr.typ"],
  caption: [High-dimensional scale-up across $d in {100, 250, 500}$ (42-group subset of 72; 3 seeds, $N = 1,024$, supplied centers, warmed factor+plan+exec time). Spread $> 2.5$ triggers dense Cholesky fallback.],
) <tab:highd>

Three findings stand out:
1. *Dense $khat$ degrades at $d = 500$:* Dense Jet-IS keeps $81.4\%$–$86.8\%$ ESS on 500D Spiked $t$ and Spiked $t$-Mix, but mean $khat$ climbs to $1.23$ and $0.60$, near the edge of reliable weight tails.
2. *DPLR speedup vs. accuracy tradeoff:* At $d = 500$, DPLR cuts warmed time to $0.40$–$0.50$ s (2.54x–3.28x faster than dense Cholesky), while ESS drops from $81.4\%$–$89.5\%$ to $68.4\%$–$77.5\%$ and $|log Zhat|$ error rises 3x–7x ($0.026$–$0.048$ vs. $0.007$–$0.009$). On Spiked Gauss, DPLR Gauss Balance beats DPLR Jet-IS in ESS and runs 6.4x faster at $d = 500$ ($0.071$ s vs. $0.457$ s). On 500D heavy-tailed targets, however, DPLR Gauss and mode-Hessian $t_5$ collapse to $0.1\%$–$0.2\%$ ESS ($|log Zhat| = 3.9$–$144.3$), whereas DPLR Jet-IS holds $68.4\%$ ESS on Spiked $t$ and $77.5\%$ on Spiked $t$-Mix. (Because the custom $khat$ estimator returns $0.10$–$0.11$ on collapsed DPLR $t_5$ rows, read $khat$ alongside ESS and $|log Zhat|$.)
3. *Adversarial continuous spectrum:* Rank-16 DPLR fails on Dense Cont. Gauss ($0.43\%$ ESS, $|log Zhat| = 481.8$ at $d = 500$) because $d - 16$ uncaptured eigenvalues inflate angular log-weight variance. The bulk Ritz spread cleanly separates regimes ($1.13$–$1.36$ on spiked targets vs. $9.79$–$15.30$ on continuous spectra), allowing automatic dispatch ($op("Spread") > 2.5$) to route continuous spectra to dense Cholesky ($89.5\%$ ESS).

== Targeted ablations

To separate the contributions of radial jets, the triangular map, and radial-shell scaling, @tab:ablations reports three targeted ablations ($N = 1,024$ frozen draws).

#figure(
  text(size: 6.8pt)[
    #table(
      columns: 7,
      align: (left, left, left, right, right, right, right),
      stroke: none,
      inset: (x: 4pt, y: 3.5pt),
      table.hline(stroke: 1.0pt),
      table.header([*Ablation*], [*Target*], [*Method*], [*ESS (%)*], [*$|Delta log Zhat|$*], [*$Delta log Zhat$ (below)*], [*$khat$*]),
      table.hline(stroke: 0.6pt),
      [A (Map base)], [10D Rosenbrock (5s)], [Map + Gaussian RQMC], [45.5 $plus.minus$ 14.9], [0.0476], [-0.0476 (5/5)], [+0.44],
      [], [], [Map + $t_5$ base], [45.4 $plus.minus$ 6.2], [0.0210], [-0.0206 (4/5)], [+0.31],
      [], [], [*Map + Radial Jet*], [*54.3* $plus.minus$ 13.1], [0.0338], [+0.0259 (2/5)], [+0.34],
      [], [10D Neal's funnel (5s)], [Map + Gaussian RQMC], [64.4 $plus.minus$ 32.4], [0.0256], [+0.0033 (4/5)], [+0.56],
      [], [], [Map + $t_5$ base], [56.5 $plus.minus$ 15.4], [0.0151], [+0.0080 (1/5)], [+0.67],
      [], [], [*Map + Radial Jet*], [*80.1* $plus.minus$ 6.7], [0.0210], [-0.0210 (5/5)], [+0.63],
      table.hline(stroke: 0.4pt),
      [B1 (Shell $t_5$)], [10D Student-$t$ (5s, $alpha=2.24$)], [Mode-Hessian $t_5$], [7.0 $plus.minus$ 1.9], [0.0631], [--], [+0.65],
      [], [], [Shell-Scaled $t_5$], [73.4 $plus.minus$ 5.1], [0.0062], [--], [+0.49],
      [], [], [*Jet-IS (PoU)*], [*91.8* $plus.minus$ 0.6], [0.0072], [--], [*-1.85*],
      [], [Spiked $t$ 100D (3s, $alpha=5.71$)], [DPLR Mode $t_5$], [0.3 $plus.minus$ 0.1], [0.7505], [--], [+3.12],
      [], [], [DPLR Shell-Scaled $t_5$], [64.9 $plus.minus$ 0.9], [0.0148], [--], [+0.34],
      [], [], [*DPLR Jet-IS*], [*73.9* $plus.minus$ 1.8], [0.0365], [--], [*-0.03*],
      [], [Spiked $t$ 500D (3s, $alpha=12.90$)], [DPLR Mode $t_5$], [0.2 $plus.minus$ 0.1], [9.4498], [--], [+0.15],
      [], [], [DPLR Shell-Scaled $t_5$], [66.8 $plus.minus$ 8.0], [0.0187], [--], [+0.21],
      [], [], [DPLR Jet-IS], [67.8 $plus.minus$ 6.4], [0.0225], [--], [+0.25],
      table.hline(stroke: 0.4pt),
      [B2 ($alpha=2$ map)], [10D Neal's funnel (5s)], [Reverse-KL Map + Jet], [80.1 $plus.minus$ 6.7], [0.0210], [-0.0210 (5/5)], [+0.63],
      [], [], [*$alpha=2$ Map + Gaussian*], [*93.1* $plus.minus$ 4.0], [*0.0092*], [-0.0076 (4/5)], [+0.56],
      [], [], [$alpha=2$ Map + Jet], [17.7 $plus.minus$ 8.8], [0.3964], [-0.3964 (5/5)], [+0.49],
      [], [10D Rosenbrock (5s)], [*Reverse-KL Map + Jet*], [*54.3* $plus.minus$ 13.1], [*0.0338*], [+0.0259 (2/5)], [+0.34],
      [], [], [$alpha=2$ Map + Gaussian], [24.8 $plus.minus$ 17.1], [0.1140], [-0.1048 (4/5)], [+0.53],
      [], [], [$alpha=2$ Map + Jet], [0.5 $plus.minus$ 0.1], [3.4305], [-3.4305 (5/5)], [+2.60],
      [], [Eight Schools ctr (3s)], [Reverse-KL Map + Jet], [40.3 $plus.minus$ 31.2], [1.9115], [-1.9115 (3/3)], [+0.33],
      [], [], [$alpha=2$ Map + Gaussian], [38.0 $plus.minus$ 11.7], [0.1901], [-0.1901 (3/3)], [+0.53],
      [], [], [$alpha=2$ Map + Jet], [3.8 $plus.minus$ 1.0], [0.8595], [-0.8595 (3/3)], [+0.77],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Targeted ablations ($N = 1,024$ draws, mean $plus.minus$ 1 SD). *A:* identical frozen $Psi_k$ per seed, varying only Phase 2 base law. *B1:* mode-Hessian $t_5$ rescaled by non-oracle 8-ray factor $alpha = exp(op("median")(s^*) - frac(1, 2) log d)$. *B2:* Renyi-$alpha = 2$ ($chi^2$) refinement on the Phase 1 RQMC batch.],
) <tab:ablations>

1. *Map vs. radial jets (Ablation A):* On the identical frozen triangular map $Psi_k$, a plain RQMC Gaussian base already delivers $45.5\%$ ESS on Rosenbrock and $64.4\%$ on Neal's funnel. Layering radial jets on top adds $+8.8$ percentage points on Rosenbrock ($54.3\%$, cutting below-truth seeds from 5/5 to 2/5) and $+15.7$ percentage points on Neal's funnel ($80.1\%$, rescuing an imperfectly fitted seed from $7.5\%$ to $68.1\%$).
2. *Shell-scaled Student-$t$ (Ablation B1):* Rescaling mode-Hessian $t_5$ by the 8-ray factor $alpha = exp(op("median")(s^*) - frac(1, 2) log d)$ recovers $sqrt(1 + d/nu)$ and lifts $t_5$ sharply (to $73.4\%$ at 10D, $64.9\%$ at 100D, $66.8\%$ at 500D). Jet-IS retains a $+18.4$ percentage point margin at 10D ($91.8\%$ vs. $73.4\%, khat = -1.85$ vs. $+0.49$) and $+9.0$ points at 100D ($73.9\%$ vs. $64.9\%$), while at $d = 500$ Shell-Scaled $t_5$ matches DPLR Jet-IS ($66.8\%$ vs. $67.8\%$) because angular DPLR error dominates radial shape mismatch.
3. *Mass-covering $alpha = 2$ refinement (Ablation B2):* Fixed-batch $chi^2$ refinement lifts Neal's funnel + Gaussian to $93.1\%$ ESS ($|log Zhat| = 0.0092$) and stabilizes centered Eight Schools ($38.0\% plus.minus 11.7\%$), but overfits Rosenbrock ($24.8\%$), leaves 11/13 curved runs below truth, and destabilizes radial jets ($0.5\%$–$17.7\%$ ESS) due to off-batch curvature spikes. Resolving curved-target low evidence bias thus requires fresh-batch stochastic mass-covering VI or bi-Lipschitz tail-capped maps.

= Limitations and conclusion

Five operating boundaries delimit Jet-IS:
- *Exact Gaussians and 500D elliptical $t$:* Paired Gaussian Balance outperforms radial jets on exact Gaussians and Spiked Gauss ($d = 100$–$500$), and 8-ray Shell-Scaled $t_5$ matches DPLR Jet-IS at $d = 500$ ($66.8\%$ vs. $67.8\%$ ESS), whereas Jet-IS keeps $+9$ to $+18$ percentage point gains at $d = 10$–$100$.
- *Curved-chart realizability and low evidence bias:* Both 10D Rosenbrock and Neal's funnel lie inside or nearly inside the one-layer flow @eq:curved_psi ($d <= 30$); the map supplies $45.5\%$–$64.4\%$ ESS while radial jets add $+8.8$ to $+15.7$ percentage points. Low evidence bias persists under both reverse-KL and fixed-batch $alpha = 2$ refinement.
- *NUTS cost matching and funnel SWD:* The `posteriordb` and compiled NUTS comparisons are not gradient- or wall-time-matched ($24.4$–$48.7$ s for Jet-IS vs. $8.3$–$11.9$ s for BlackJAX NUTS and $0.15$–$0.36$ s post-compile sampling for `CmdStan`/`nutpie`), and compiled NUTS attains 3x–4.4x lower SWD on Neal's funnel.
- *High-dimensional spectral and discovery limits:* Rank-16 DPLR fails on gapless continuous spectra, trades 3x–7x higher $|log Zhat|$ error against dense Cholesky at $d = 500$, and Dense Jet-IS reaches $khat = 1.23$ on 500D Spiked $t$; the high-dimensional benchmark supplies centers and excludes Stage 0 discovery.
- *Future work (overlap-graph bridge synchronization):* A constant-sheaf overlap-graph Laplacian solver using Meng-Wong bridge ratios @meng1996simulating @curry2014sheaves @hansen2019spectral, paired with ridge-chain spawning, bridge splitting, and ACG tilting, fired zero times in production benchmarks because every target resolved to a single chart or separated modes. Overlap synchronization remains future work for overlapping multi-chart curved manifolds (such as non-star-shaped rings or multimodal ridges).

In summary, Jet-IS combines five-step damped Halley fourth-order Taylor-mode radial collapse in log-radius coordinates with a smooth partition of unity, pilot-gated triangular maps ($d <= 30$), and Matrix-Free DPLR ($d > 150$). Under a two-phase split in ideal arithmetic, it guarantees unbiased evidence estimation and bounded weights on polynomial-envelope affine charts (Theorem 1), delivering strong heavy-tailed and curved-target gains while clearly delineating where simpler Gaussian or shell-scaled $t_5$ proposals suffice.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#pagebreak(weak: true)
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs <app:proofs>

== Proof of Proposition 1 (Exact PoU decomposition and extended-space unbiasedness)
#proof[
  Since $rho_(k)(theta) >= 0$ and $sum_(k=1)^M rho_(k)(theta) = 1$ pointwise, Tonelli's theorem gives
  $ sum_(k=1)^M Z_(k)^(op("PoU")) = sum_(k=1)^M integral_(RR^d) rho_(k)(theta) ptilde(theta) d theta = integral_(RR^d) (sum_(k=1)^M rho_(k)(theta)) ptilde(theta) d theta = Z. $
  For any signed $f in L^1(ptilde d theta)$, $sum_(k=1)^M integral_(RR^d) rho_(k)(theta) ptilde(theta) |f(theta)| d theta = integral_(RR^d) ptilde(theta) |f(theta)| d theta < infinity$. Expanding the expectation over $Q(k, theta) = tilde(pi)_k q_(k)(theta)$ cancels $tilde(pi)_k q_(k)(theta)$ almost everywhere, and Fubini's theorem permits exchanging the finite sum and integral:
  $ EE_(Q)[w_(op("PoU"))(k, theta) f(theta)] = sum_(k=1)^M tilde(pi)_k integral_(RR^d) q_(k)(theta) frac(rho_(k)(theta) ptilde(theta), tilde(pi)_k q_(k)(theta)) f(theta) d theta = integral_(RR^d) (sum_(k=1)^M rho_(k)(theta)) ptilde(theta) f(theta) d theta = integral_(RR^d) ptilde(theta) f(theta) d theta. $
  Setting $f equiv 1$ gives $EE_(Q)[w_(op("PoU"))(k, theta)] = Z$.
]

== Proof of Proposition 2 (Exact ACG normalization and Jacobian on $S^(d-1)$)
#proof[
  Let $x = A_k z tilde.op cal(N)(0, Lambda_k)$ with density $(2 pi)^(-d/2) |det Lambda_k|^(-1/2) exp(-frac(1, 2) x^T Lambda_(k)^(-1) x)$. Passing to polar coordinates $x = r u$ ($r > 0$, $u in S^(d-1)$, $d x = r^(d-1) d r d sigma(u)$) and substituting $t = frac(1, 2) r^2 (u^T Lambda_(k)^(-1) u)$ yields
  $ q_(k,op("ang"))(u) = (2 pi)^(-d/2) |det Lambda_k|^(-1/2) frac(2^(d/2 - 1), (u^T Lambda_(k)^(-1) u)^(d/2)) integral_0^infinity t^(d/2 - 1) e^(-t) d t = frac(Gamma(d/2), 2 pi^(d/2)) |det Lambda_k|^(-1/2) (u^T Lambda_(k)^(-1) u)^(-d/2). $
  Since $Omega_d = 2 pi^(d/2) / Gamma(d/2)$, this equals @eq:acg_density identically and integrates to $1$ over $S^(d-1)$ by Fubini's theorem. Because $0 < lambda_(min)(Lambda_k) <= (u^T Lambda_(k)^(-1) u)^(-1) <= lambda_(max)(Lambda_k) < infinity$ on $S^(d-1)$, $q_(k,op("ang"))(u)$ is strictly positive and uniformly bounded above and below.
]

== Proof of Theorem 1 (Heavy-tail dominance in log-radius coordinates)
#proof[
  Because $rho_(k)(theta) <= 1$ everywhere, $exp(h_(k,u)(s)) <= ptilde(mu_k + e^s L_k u) e^(d s)$. Let $c_u = norm(L_k u)_2 >= sigma_(min)(L_k) > 0$. As $s -> +infinity$, $norm(mu_k + e^s L_k u)_2 >= c_u e^s - norm(mu_k)_2 >= frac(1, 2) c_u e^s$ for $e^s >= 2 norm(mu_k)_2 / sigma_(min)(L_k)$, so
  $ exp(h_(k,u)(s)) <= C_1 (frac(1, 2) sigma_(min)(L_k) e^s)^(-(nu + d)) e^(d s) = C_2 e^(-nu s), $
  with $C_2$ independent of $u$. As $s -> -infinity$, $ptilde <= C_1$ gives $exp(h_(k,u)(s)) <= C_1 e^(d s)$ uniformly in $u$.

  Now examine the tails of $q_(k,op("rad"))(s | u)$ in @eq:logq_rad. Because $(s^*, kappa_2, delta, epsilon)$ lie in a compact set, $tau in [tau_(min), tau_(max)]$ and $|s_(op("loc"))| <= S_(max)$ uniformly in $u$. As $|s| -> infinity$, $|y| = |s - s_(op("loc"))|/tau tilde.op |s|/tau$ and $arcsinh(y) = op("sign")(y)(log(2|y|) + o(1))$, so @eq:sas gives $|xi| = sinh(delta |arcsinh(y)| plus.minus epsilon) asymp C_3 |y|^delta$. Since $t_eta(xi) asymp |xi|^(-(eta+1))$ and $sqrt(1+xi^2)/sqrt(1+y^2) asymp |xi|/|y|$, we obtain
  $ q_(k,op("rad"))(s | u) asymp |xi|^(-eta) |y|^(-1) asymp |s|^(-(eta delta + 1)) quad "as" |s| -> infinity, $
  with uniform positive lower constants over the compact parameter set and worst-case exponent $eta delta_(max) + 1$. Because $e^(-nu s) |s|^(eta delta_(max) + 1) -> 0$ as $s -> +infinity$ and $e^(d s) |s|^(eta delta_(max) + 1) -> 0$ as $s -> -infinity$, the ratio is uniformly bounded outside a compact interval $[-S_0, S_0]$. On $[-S_0, S_0]$, $C_1 e^(d s)$ bounds the numerator from above while $q_(k,op("rad"))(s | u)$ attains a strictly positive uniform minimum over $(s, s_(op("loc")), tau, delta, epsilon)$ in the compact product set. Combining this with $q_(k,op("ang"))(u) >= c_(min) > 0$ from Proposition 2 yields $sup_(theta in RR^d without {mu_k}) w_(op("PoU"))(k, theta) < infinity$, hence finite conditional variance given $cal(A)$ for every $f in L^2(p)$.
]

== Proof of Theorem 2 (Single-draw variance reduction of balance heuristic)
#proof[
  Let $Y = w_(op("PoU"))(k, theta) f(theta)$. Since $EE_(Q)[Y | theta] = w_(op("MIS"))(theta) f(theta)$ by @eq:wmis, the law of total variance gives
  $ Var_(Q)(Y) = Var_(Q)(EE_(Q)[Y | theta]) + EE_(Q)[Var_(Q)(Y | theta)] = Var_(Q)(w_(op("MIS"))(theta) f(theta)) + EE_(Q)[Var_(Q)(Y | theta)]. $
  Since $Var_(Q)(Y | theta) >= 0$ a.s., the inequality holds, with equality if and only if $Var_(Q)(Y | theta) = 0$ a.s.
]

== Proof of Proposition 3 (Unbiasedness under two-phase plan/execute splitting)
#proof[
  Conditional on $cal(A)$ (including any Phase 1 spawned, bridge, or curved charts and frozen ACG matrices $Lambda_k = A_k A_k^T succ 0$), every chart proposal $q_(k)$ is a fixed normalized density on $RR^d without {mu_k}$ by Proposition 2 and @eq:logq_chart (and global bijectivity of $Psi_k$ for curved charts), and $tilde(pi)_k = R_k / R_(op("tot")) > 0$ for all $k$. For each chart $k$, conditional on any fixed nonzero prevector $z'_(k,r)$, the independent Haar-random orthogonal rotation $Q_k in O(d)$ makes $Q_k z'_(k,r) / norm(z'_(k,r))_2$ uniform on $S^(d-1)$, giving every ray $u_(k,r)$ marginal density $op("ACG")(Lambda_k)$. Conditional on $u_(k,r)$, antithetic pairs $(xi, -xi)$ each have marginal $t_eta(0, 1)$, so every draw $theta_(k,r,g)$ has marginal density $q_(k)$. By linearity of expectation and Proposition 1 (and @eq:wmis for $w_(op("MIS"))$),
  $ EE[Zhat | cal(A)] = frac(1, R_(op("tot")) G) sum_(k=1)^M sum_(r=1)^(R_k) sum_(g=1)^G EE[w_(k,r,g) | cal(A)] = sum_(k=1)^M tilde(pi)_k integral_(RR^d) q_(k)(theta) w(k, theta) d theta = Z. $
  Taking expectation over $omega_(op("plan"))$ yields $EE[Zhat] = EE[EE[Zhat | cal(A)]] = Z$ by the tower property.
]

= Implementation and Experimental Details <app:impl>

== Phase 1 ACG tilting, curved-chart fitting, and DPLR Lanczos
*ACG tilting.* A chart keeps $Lambda_k = I_d$ whenever fewer than $max(8, d)$ pilot weights are finite, $op("ESS")_k < 2$, or isotropic pilot ESS reaches $65\%$. Otherwise, $Lambda_k$ aligns to the normalized-weight pilot scatter $S_k = d sum_(n=1)^(N_0) bar(w)_(k,n) u_(k,n) u_(k,n)^T$ with empirical-Bayes shrinkage $lambda_k = op("clip")(max(0.25, d/(d + op("ESS")_k)), 0.25, 0.85)$ toward $I_d$, damped Tyler refinement only when $op("ESS")_k >= 2 d$, eigenvalue clamping to $[0.25, 4.0]$, and trace normalization to $d$.

*Three-step curved-chart optimization ($d <= 30$).* When pilot ESS $< 45\%$ or $khat > 0.55$, Phase 1 fits @eq:curved_psi on $omega_(op("plan"))$:
1. *Gaussian RQMC-ELBO warm-start:* Fit $theta = mu_(op("VI")) + L z$ via L-BFGS-B ($<= 100$ iterations, $N_(op("QMC")) = 256$ antithetic Sobol draws, Cholesky log-diagonals clipped to $[-8, 8]$) from the origin and (if norm $> 0.5$) the clipped mean of Stage 0 origins. The entropy term $log |det L|$ discourages collapse into funnel throats such as centered Eight Schools.
2. *Whitened Hessian-variation PCA basis ($Q_(op("hv"))$):* Compute the PCA eigenbasis $Q_(op("pca"))$ and standard deviations $sigma_k$ of $Sigma_(op("VI")) = L L^T$, and score each eigenvector by
$ s_k = norm(Sigma_(op("VI"))^(1/2) (H(mu_(op("VI")) + frac(1, 2) sigma_k q_k) - H(mu_(op("VI")) - frac(1, 2) sigma_k q_k)) Sigma_(op("VI"))^(1/2))_F $ <eq:hv_score>
(assigning $-infinity$ to nonfinite probes). Sorting descending in $s_k$ (fixing $det Q_(op("hv")) = +1$) heuristically places directions with high curvature variation early in the triangular ordering (repeated eigenvalues or ties leave ordering arbitrary).
3. *Safeguarded L-BFGS-B:* For $Q_0 in {Q_(op("hv")), I_d}$ (omitting $I_d$ if $Q_(op("hv"))$ is near $I_d$), initialize from $L_y = op("chol")(Q_0^T Sigma_(op("VI")) Q_0 + 10^(-8) I_d)$ ($A = W = S = 0$) and optimize the curved ELBO on a fresh batch of $N_(op("QMC")) = 512$ antithetic Sobol draws (quadratic penalty $10^(-3)$ on $A, W$, $<= 180$ iterations; nonfinite evaluations return penalty $10^(12)$ with restoring gradient $10^3 dot op("clip")(x - x_0, -1, 1)$). Reject invalid endpoints and adopt $Psi$ only if an independent validation pilot confirms strictly higher ESS ($> 1.15 times$) or lower $khat$ ($Delta khat < -0.15$ at $>= 0.9 times$ ESS) with zero nonfinite weights.

*Deflated Two-Stage Lanczos/HVP ($d > 150$).* Pass 1 extracts stiff delocalized spikes ($lambda_j > 3.5 dot op("median")$, inverse participation ratio $sum_i u_(j i)^4 < 0.25$) to deflate off-diagonal variance from the 64-probe Rademacher HVP diagonal estimate $D_k$. Pass 2 runs $m = 28$ full-reorthogonalized CGS2 Lanczos steps on $A = D_k^(-1/2) P D_k^(-1/2)$ and retains the $k = 16$ Ritz pairs maximizing $|log mu_j|$.

== Numerical stabilization and benchmark setup
Three numerical details ensure stability in `jax.experimental.jet`: (1) `jax.scipy.special.logsumexp` lacks a `jet` rule, so @eq:pou uses a constant primal shift $m = max_j op("logit")_j$ outside `jet` and masks padded slots before exponentiation; (2) $s$ is left unclipped in $Phi_k(s, u)$ with $delta in [0.90, 1.40]$, and chart arrays are padded to $max(16, M)$ slots; (3) forward rays normalize via scaled norm without a positive floor (mapping exact zero to $e_1$), while cross-chart MIS retains the generating chart's forward density and inverts other charts via $s = log(max_i |z_i|) + log norm(z / max_i |z_i|)_2$ (forward/inverse agreement within $1.2 times 10^(-13)$ down to $r = 10^(-200)$ at the origin; for $mu_k != 0$, rounding degrades near $r approx 10^(-13)$).

All main-suite Hessians share eigenvalue bounds $[10^(-3), 10^9]$ and covariance jitter $10^(-12)$. CPU timings run a partial warmup on representative two-chart dummy shapes and a four-point discovery batch, so reported Wall (s) can include first-use JAX recompilation on the initial seed. Pareto $khat$ uses grid-averaged Zhang-Stephens estimation without Stan `loo`'s weak prior shrinkage; SWD resamples IS draws against 4,000 exact reference draws across 128 random projections.
