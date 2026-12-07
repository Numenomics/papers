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
#set figure(placement: auto)

= Introduction

Applied Bayesian workflows often need posterior draws and marginal likelihood estimates in seconds before committing compute to long Markov chain Monte Carlo (MCMC) runs @li2026amortized. Multi-Path Pathfinder @zhang2022pathfinder with Pareto Smoothed Importance Sampling (PSIS) @vehtari2024psis serves this role on near-Gaussian targets via L-BFGS normal approximations under uniform $1/M$ weighting.

Two geometric failures limit Gaussian-mixture importance sampling. First, on heavy polynomial tails (e.g., Student-$t$ or Cauchy posteriors) or radial concentration mismatch in high dimensions @betancourt2017conceptual @vershynin2018high, elliptical Gaussian proposals decay too fast, exploding weights and driving Pareto $khat > 0.7$ @vehtari2024psis. Second, $1/M$ generating-component weighting ignores chart overlap and relative mass: on separated multimodal targets, finite-sample evidence estimates sit near $Z/M$ (log error near $-log M$). Evaluating the closed-form Gaussian mixture denominator $q_(op("mix"))(theta) = frac(1, M) sum_(j=1)^M q_(j)(theta)$ removes this $-log M$ error on exact Gaussian mixtures (where it beats radial jets), but still collapses on heavy polynomial tails.

Spherical-radial integration @monahan1997spherical @bauwens2004adaptive @geweke1989bayesian avoids elliptical tail collapse by decoupling directions $u in S^(d-1)$ from radius $r > 0$, but classical single-origin methods evaluate radial densities pointwise and become multimodal in $r$ across separated basins or curved ridges.

We address both failures in *Jet-IS*. Given local charts ${(mu_k, L_k)}_(k=1)^M$, a smooth partition of unity ${rho_(k)(theta)}_(k=1)^M$ defines localized chart densities $ptilde_(k)(theta) = rho_(k)(theta) ptilde(theta)$ whose integrals sum to $Z$ while smoothly down-weighting distant basins. Inside each chart, we work in log-radius polar coordinates $s = log r in RR$. Five damped Halley steps of fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) @bettencourt2019taylor @griewank2008evaluating return exact radial derivatives $(h_0, h_1, h_2, h_3, h_4)$ per ray to fit a closed-form sinh-arcsinh (SAS) Student-$t$ proposal @jones2009sinh, preventing stalling when high-dimensional heavy-tailed thin-shell peaks shift by $Delta s = frac(1, 2) log(1 + d/nu)$ ($+2.56$ at $d = 500, nu = 3$). Ray directions use Randomized Quasi-Monte Carlo (RQMC) scrambled Sobol points rotated by an independent Haar-uniform orthogonal matrix per chart @dick2013high @brauchart2015distributing, preserving exact marginal spherical uniformity.

Two gated extensions handle curvature and high dimension without penalizing smooth targets. When straight-ray pilot diagnostics fail ($op("ESS") < 45\%$ or $khat > 0.55$ for $d <= 30$), Phase 1 fits a one-layer parametric triangular diffeomorphism $Psi_k(z)$ via RQMC-ELBO. For $d > 150$, a spectral-residual-gated Matrix-Free Diagonal-Plus-Low-Rank (DPLR) backend replaces $O(d^3)$ dense factorizations with $O(k d)$ Lanczos Hessian-vector products, falling back to dense Cholesky when bulk Ritz spread exceeds $2.5$.

Our three contributions are:
1. *Log-radius fourth-order Taylor-mode radial collapse (Jet-IS):* Five damped Halley `jax.experimental.jet` steps in $s = log r$ fit SAS-Student-$t$ radial proposals on smooth partition-of-unity charts with RQMC Sobol rays, yielding exact-arithmetic finite-sample unbiasedness, bounded weights for polynomial-envelope affine charts (Propositions 1–3, Theorem 1), and a Rao-Blackwellized balance-heuristic option (Theorem 2).
2. *Gated curved-map and Matrix-Free DPLR extensions:* Pilot-gated triangular maps ($d <= 30$) and spectral-residual-gated DPLR ($d > 150$) extend radial jets to curved ridges, funnels, and spiked 500D posteriors.
3. *Empirical characterization and decisive ablations:* Across 10D to 500D analytical targets, `posteriordb` models (against BlackJAX NUTS, Pathfinder, `nutpie`, and `CmdStan`), and three targeted ablations (Map+Gaussian vs. Map+Jet, shell-scaled $t_5$, and $alpha = 2$ refinement), we map where radial jets help and where simpler baselines suffice.

= Related work

*Multi-path Laplace and variational importance sampling.* Pathfinder @zhang2022pathfinder extracts quasi-Newton normal approximations along L-BFGS paths under $1/M$ PSIS resampling @vehtari2024psis. Multi-modal Laplace mixtures @egea2026multimodal give $O(n^(-1/2))$ Hellinger bounds at local modes, and wrapped Gaussian manifold approximations @hartmann2026beyond push tangent Gaussians through contrast maps, without radial Taylor-mode collapse or partition-of-unity charts.

*Spherical-radial integration.* Classical single-origin spherical-radial methods @monahan1997spherical @geweke1989bayesian @bauwens2004adaptive and adaptive Gauss-Hermite analyses @bilodeau2024stochastic evaluate radial densities pointwise without local charts or Taylor-mode AD.

*Triangular maps and multiple importance sampling.* Our curved chart $Psi_k$ (Section 3.3) is a one-layer autoregressive flow fitted by reverse-KL ELBO, connecting to warp bridge sampling @meng1996simulating @gronau2020bridgesampling. For chart combination, Veach and Guibas @veach1995optimally introduced the balance heuristic, extended by defensive mixtures @owen2000safe, adaptive MIS @cornuet2012adaptive @martino2017layered @bugallo2017adaptive @elvira2019generalized, and multi-state bridge sampling @shirts2008statistically. Jet-IS offers both $O(N)$-jet PoU and $O(N M)$-jet balance-heuristic weights.

*Taylor-mode AD.* Univariate Taylor arithmetic propagates $K$-th order directional derivatives in $O(K^2)$ scalar operations @griewank2008evaluating, implemented in JAX as `jax.experimental.jet` @bettencourt2019taylor with recent graph-collapsing @dangel2025collapsing and molecular physics @yachmenev2025vibrojet extensions. Jet-IS applies fourth-order `jet` in log-radius coordinates to fit analytical SAS-Student-$t$ radial proposals per ray.

= Mathematical formulation

Let $ptilde(theta) = exp(ell(theta))$ be an unnormalized target density on $RR^d$ with normalizing constant $Z = integral_(RR^d) ptilde(theta) d theta$, and let Phase 1 produce $M$ local charts ${(mu_k, L_k)}_(k=1)^M$ with $Sigma_k = L_k L_k^T succ 0$.

== Smooth partition-of-unity atlas decomposition

With overlap temperature $beta > 0$ (default $beta = 2.0$), define the smooth partition of unity
$ rho_(k)(theta) = frac(exp(-frac(1, 2 beta) norm(L_(k)^(-1)(theta - mu_k))_2^2 - log |det L_k|), sum_(j=1)^M exp(-frac(1, 2 beta) norm(L_(j)^(-1)(theta - mu_j))_2^2 - log |det L_j|)), $ <eq:pou>
which satisfies $rho_(k)(theta) > 0$ and $sum_(k=1)^M rho_(k)(theta) equiv 1$. Localized chart densities $ptilde_(k)(theta) := rho_(k)(theta) ptilde(theta)$ have chart masses
$ Z_(k)^(op("PoU")) := integral_(RR^d) rho_(k)(theta) ptilde(theta) d theta. $ <eq:zk>

#proposition(title: "Exact PoU decomposition and extended-space unbiasedness")[
  Assume $0 < Z < infinity$. For any atlas ${(mu_k, L_k)}_(k=1)^M$, allocation probabilities $tilde(pi)_1, dots, tilde(pi)_M > 0$ ($sum_k tilde(pi)_k = 1$), and normalized chart proposals $q_(k)$ with full support a.e. on $RR^d$ (allowing measure-zero exclusions such as ${mu_k}$), $sum_(k=1)^M Z_(k)^(op("PoU")) = Z$. Under $Q(k, theta) = tilde(pi)_k q_(k)(theta)$, the extended-space weight
  $ w_(op("PoU"))(k, theta) = frac(rho_(k)(theta) ptilde(theta), tilde(pi)_k q_(k)(theta)) $
  satisfies $EE_(Q)[w_(op("PoU"))(k, theta) f(theta)] = integral_(RR^d) ptilde(theta) f(theta) d theta$ for every $f in L^1(ptilde d theta)$, and in particular $EE_(Q)[w_(op("PoU"))(k, theta)] = Z$.
]

(Proof in @app:proofs.) Because $sum_k rho_(k) equiv 1$, overlapping charts never double-count mass, and $log rho_(k)(theta)$ smoothly down-weights distant basins along each ray without truncating $RR^d$ ($rho_(1) equiv 1$ when $M = 1$).

== Log-radius polar coordinates, RQMC-ACG rays, and fourth-order jet collapse

Inside chart $k$, parameterize $RR^d without {mu_k}$ by unit direction $u in S^(d-1)$ and log-radius $s = log r in RR$:
$ theta = Phi_(k)(s, u) = mu_k + e^s L_k u, quad d theta = |det L_k| e^(d s) d s d sigma(u), $ <eq:polar>
with spherical area $Omega_d = 2 pi^(d/2) / Gamma(d/2)$.

To combine RQMC variance reduction @dick2013high @brauchart2015distributing with optional Angular Central Gaussian (ACG) tilting @tyler1987statistical ($Lambda_k = A_k A_k^T succ 0$), we map $R_k$ scrambled Sobol points $v_(k,r) in [10^(-12), 1 - 10^(-12)]^d$ through $z'_(k,r) = Phi^(-1)(v_(k,r))$ (replacing exact zeros with $e_1$), apply an independent Haar-uniform orthogonal rotation $Q_k in O(d)$, and project through $A_k$:
$ u_(k,r) = frac(A_k z_(k,r), norm(A_k z_(k,r))_2), quad z_(k,r) = Q_k z'_(k,r). $ <eq:acg_sample>
Conditional on any nonzero $z'_(k,r)$, $Q_k z'_(k,r) / norm(z'_(k,r))_2$ is exactly uniform on $S^(d-1)$ (even for non-power-of-2 Sobol prefixes), giving every ray the exact marginal ACG log-density
$ log q_(k,op("ang"))(u) = -log Omega_d - frac(1, 2) log |det Lambda_k| - frac(d, 2) log(u^T Lambda_(k)^(-1) u) = -log Omega_d - log |det A_k| - frac(d, 2) log norm(A_(k)^(-1) u)_2^2. $ <eq:acg_density>
Setting $Lambda_k = I_d$ recovers $Omega_d^(-1)$ on $S^(d-1)$ (ACG shrinkage details in @app:impl).

#proposition(title: "Exact ACG normalization and Jacobian on S^(d-1)")[
  For any $Lambda_k = A_k A_k^T succ 0$, $u = A_k z / norm(A_k z)_2$ (for any rotationally invariant nonzero $z$) has exact normalized density $q_(k,op("ang"))(u) = Omega_d^(-1) |det Lambda_k|^(-1/2) (u^T Lambda_(k)^(-1) u)^(-d/2)$ w.r.t. $d sigma(u)$, with $integral_(S^(d-1)) q_(k,op("ang"))(u) d sigma(u) = 1$ and $0 < c_(min) <= q_(k,op("ang"))(u) <= c_(max) < infinity$.
]

(Proof in @app:proofs.) Along ray $u$, folding $e^(d s)$ into the localized log-density gives the 1D radial log-target:
$ h_(k,u)(s) := ell(mu_k + e^s L_k u) + log rho_(k)(mu_k + e^s L_k u) + d dot s. $ <eq:hku>

From $s_0 = frac(1, 2) log d$, we run five damped Halley steps via fourth-order `jax.experimental.jet` on $h_(k,u)$ @griewank2008evaluating @bettencourt2019taylor with step caps $(3.0, 2.0, 1.5, 1.0, 0.5)$ on $[-10, 10]$:
$ Delta_(op("Halley")) = -frac(2 h_1 h_2, 2 h_2^2 - h_1 h_3), $ <eq:halley>
falling back to clipped gradient ascent when $h_2 >= -kappa_(min)$ ($kappa_(min) = 0.25$) or $2 h_2^2 - h_1 h_3 <= 0$. The fifth step returns $s^* = s_5$ with derivatives $(h_2, h_3, h_4)$ at $s_4$; because sampling and density evaluation share this deterministic map of $(k, u)$, the one-step lag preserves exact normalization (five safeguarded steps carry no general mode-convergence guarantee). With $kappa_2 = clip(-h_2, kappa_(min), 10^6)$, $gamma_3 = h_3 / kappa_2^(3/2)$, $gamma_4 = h_4 / kappa_2^2$ (safe defaults $kappa_2 = 1, gamma_3 = gamma_4 = 0$), we push $xi tilde.op t_eta(0, 1)$ ($eta = 5$) through the SAS transform @jones2009sinh:
$ s = s_(op("loc")) + tau sinh(frac(arcsinh(xi) + epsilon, delta)), quad xi = sinh(delta arcsinh(frac(s - s_(op("loc")), tau)) - epsilon), $ <eq:sas>
using deterministic parameters ($beta_(op("infl")) = 1.08$)
$ delta = clip(1.0 - 0.12 gamma_4, 0.90, 1.40), quad epsilon = clip(gamma_3 / 3.0, -0.90, 0.90), $
$ tau = beta_(op("infl")) sqrt(frac(1 + delta^2 / eta, kappa_2)), quad s_(op("loc")) = s^* - tau sinh(epsilon / delta). $ <eq:sas_params>
At $xi = 0, epsilon = 0$, the second derivative of $log q_(k,op("rad"))$ matches $-kappa_2 / beta_(op("infl"))^2$ (for $epsilon != 0$, @eq:sas_params is a derivative-informed heuristic). Writing $y = (s - s_(op("loc"))) / tau$, the exact radial and Euclidean chart log-densities are
$ log q_(k,op("rad"))(s | u) = log t_eta(xi) + log delta - log tau + frac(1, 2) log(1 + xi^2) - frac(1, 2) log(1 + y^2), $ <eq:logq_rad>
$ log q_(k)(theta) = log q_(k,op("rad"))(s_k | u_k) + log q_(k,op("ang"))(u_k) - log |det L_k| - d dot s_k. $ <eq:logq_chart>
Because $(s_(op("loc")), tau, epsilon, delta)$ is a deterministic measurable function of $(k, u)$ with $tau, delta, eta > 0$ and frozen $Lambda_k succ 0$, $integral_(RR^d) q_(k)(theta) d theta = 1$ identically regardless of non-Gaussianity or Taylor truncation error.

#theorem(title: "Heavy-tail dominance in log-radius coordinates for affine charts")[
  Fix a frozen affine atlas $cal(A)$ with invertible $L_k$ (including invertible DPLR factors). Suppose $ptilde(theta) <= C_1 (1 + norm(theta)_2)^(-(nu + d))$ for constants $C_1, nu > 0$ (covering multivariate Student-$t$, Cauchy, and straight-ray Neal's funnel, though not curved-chart runs in Section 5). Along every chart $k$ and $u in S^(d-1)$, $exp(h_(k,u)(s)) = O(e^(-nu s))$ as $s -> +infinity$ and $O(e^(d s))$ as $s -> -infinity$, so
  $ sup_(s in RR) frac(exp(h_(k,u)(s)), q_(k,op("rad"))(s | u)) = M_(k)(u) < infinity. $
  Under the compact clamps in @eq:sas_params, $sigma_(min)(L_k) > 0$, and $q_(k,op("ang"))(u) >= c_(min) > 0$ (Proposition 2), $M_(k)(u)$ is uniformly bounded over $S^(d-1)$ (with constants depending on $cal(A)$), yielding $sup_(theta in RR^d without {mu_k}) w_(op("PoU"))(k, theta) < infinity$ and finite conditional IS variance given $cal(A)$ for every $f in L^2(p)$.
]

(Proof in @app:proofs.) Passing to $s = log r$ removes the $r = 0$ boundary and converts polynomial Euclidean tails into exponential tails in $s$, dominated by $t_eta$ for all $nu > 0$. Three caveats apply: Theorem 1 is qualitative (constants scale like $exp(d S_0)$ and unconditional variance over random $cal(A)$ is not implied); it excludes nonlinear curved charts @eq:curved_psi (e.g., $Psi(a, b) = (a, b + a^2)$ has $O(t^(-4))$ Cartesian density along $(t, 0)$, dominated by bivariate Cauchy $asymp t^(-3)$); and centered Eight Schools violates $ptilde <= C_1$ at $tau -> 0$.

== Gated extensions: curved triangular maps and Matrix-Free DPLR

*Phase 1 unary chart allocation.* On $omega_(op("plan"))$ only, $N_0 = R_0 G$ pilot draws per chart yield unary log-mass estimates $hat(z)_k$ and frozen defensive allocations $pi_k = (1 - epsilon_(op("def"))) softmax(hat(z))_k + epsilon_(op("def"))/M$ ($epsilon_(op("def")) = 0.05$). Overlap-graph bridge synchronization is deferred to Section 6 since every benchmark resolves to a single chart or separated modes.

*Pilot-gated curved-chart triangular radial jets ($d <= 30$).* If every straight-ray chart hits pilot ESS $>= 45\%$ and $khat <= 0.55$, curved fitting is skipped. Otherwise ($d <= 30$), Phase 1 fits a one-layer parametric triangular diffeomorphism $Psi_k: RR^d -> RR^d$ ($2d + 2d(d-1)$ parameters):
$ Psi_k(z) = mu_k + Q_k (exp(clip(log s_k + alpha_k(z), -14, 14)) dot.o z + C_k z + W_k (z^(dot.o 2))), quad alpha_k(z) = c_(max) tanh((A_k z) / c_(max)), $ <eq:curved_psi>
with $Q_k = Q_(0,k)(I - S_k)(I + S_k)^(-1) in op("SO")(d)$, $c_(max) = 12.0$, and strictly lower-triangular $A_k, C_k, W_k$. Forward substitution gives an exact $O(d^2)$ inverse (6D double-precision residual $9.7 times 10^(-16)$) and a.e. log-determinant (matching JAX's full Jacobian within $1.7 times 10^(-16)$):
$ log |det D Psi_k(z)| = sum_(i=1)^d clip(log s_(k,i) + alpha_(k,i)(z_(<i)), -14, 14) quad "a.e." $ <eq:curved_logdet>
Five-step Halley `jet` traces directly through $h_(k,u)(s) = ell(Psi_k(e^s u)) + log |det D Psi_k(e^s u)| + log rho_k(Psi_k(e^s u)) + d dot s$. When an independent validation pilot adopts $Psi$, it replaces the atlas ($M = 1, L = I_d, rho = 1$). Both curved benchmarks lie inside or nearly inside @eq:curved_psi in natural order (10D Rosenbrock via $mu + C z + W z^(dot.o 2)$; 10D Neal's funnel via $exp(alpha_i(z_1))$ up to $tanh$ saturation at $12$). Optimization details appear in @app:impl.

*Matrix-Free DPLR preconditioning ($d > 150$).* To avoid $O(d^3)$ dense factorizations, we fit a symmetric square-root DPLR precision factor per chart:
$ hat(P)_k = D_k^(1/2) (I_d + Q_k diag(mu_k - 1) Q_k^T) D_k^(1/2), quad Q_k in RR^(d times k), quad Q_k^T Q_k = I_k, quad mu_k > 0. $ <eq:dplr>
Forward rays $L_k u$, inverse whitening $L_k^(-1)(theta - mu_k)$, PoU forms, and $log |det L_k| = -frac(1, 2) sum_i log D_(k,i) - frac(1, 2) sum_j log mu_(k,j)$ run in $O(k d)$ without dense matrices (roundtrip $1.1 times 10^(-15)$, log-det agreement $9.1 times 10^(-13)$), fitted via Deflated Two-Stage Lanczos/HVP ($k = 16, m = 28$, 64 Rademacher probes; @app:impl). Bulk Ritz spread $op("Spread")_k = max(mu_(op("bulk"))) / min(mu_(op("bulk"))) > 2.5$ triggers dense Cholesky fallback (separating spiked targets at $1.1$–$1.4$ from continuous spectra at $> 9$).

== Extended-space PoU vs. Rao-Blackwellized balance heuristic

Given frozen $cal(A)$, Phase 2 requires $R_(op("tot")) >= M, n_(op("pairs")) >= 1$, allocates $R_k >= 1$ rays ($tilde(pi)_k = R_k / R_(op("tot"))$), and draws $G = 2 n_(op("pairs"))$ antithetic radial points $(xi, -xi)$ per ray via @eq:sas. Two exact weighting schemes are supported:
1. *$O(N)$-jet extended-space PoU:* Evaluates $q_(k)$ only on the generating chart ($w_(op("PoU"))(k, theta) = rho_(k)(theta) ptilde(theta) / (tilde(pi)_k q_(k)(theta))$), costing $O(1)$ jets/draw plus $O(M d^2)$ for $rho_(k)$.
2. *Rao-Blackwellized $O(N M)$-jet balance heuristic (MIS):* Conditioning $w_(op("PoU"))$ on $theta$ recovers Veach and Guibas's balance heuristic @veach1995optimally @elvira2019generalized:
$ w_(op("MIS"))(theta) := EE_(Q)[w_(op("PoU"))(k, theta) | theta] = frac(ptilde(theta), sum_(j=1)^M tilde(pi)_j q_(j)(theta)). $ <eq:wmis>

#theorem(title: "Single-draw variance reduction of Rao-Blackwellized balance heuristic")[
  For any measurable $f$ with $EE_(Q)[(w_(op("PoU"))(k, theta) f(theta))^2] < infinity$, under a single draw $(k, theta) tilde.op Q$ (and thus i.i.d. draws),
  $ Var_(Q)(w_(op("MIS"))(theta) f(theta)) <= Var_(Q)(w_(op("PoU"))(k, theta) f(theta)), $
  with equality iff $w_(op("PoU"))(k, theta) f(theta)$ is a.s. independent of $k$ given $theta$ (e.g., $M = 1$).
]

(Proof in @app:proofs.) With stratified $R_k$, RQMC rays, and antithetic pairs, full-estimator variance ordering is empirical.

#proposition(title: "Unbiasedness under two-phase plan/execute splitting")[
  If frozen $cal(A)$ depends solely on $omega_(op("plan"))$, $R_(op("tot")) >= M$, $n_(op("pairs")) >= 1$, and Phase 2 computes $Zhat = frac(1, N) sum_(n=1)^N w_n$ ($w_(op("PoU"))$ or $w_(op("MIS"))$) solely from independent $omega_(op("exec"))$, discarding Phase 1 evaluations, then in ideal arithmetic $EE[Zhat | cal(A)] = Z$ a.s. and $EE[Zhat] = Z$ for every finite $N$.
]

(Proof in @app:proofs.)

= Algorithm

Algorithm 1 summarizes Jet-IS; numerical safeguards (`logsumexp` primal shift for `jet`, 16-slot padding, scaled-norm inversion) appear in @app:impl. All 215,040 draws across our 210 main-suite runs had zero center hits and zero nonfinite coordinates or weights.

#algorithm(title: "Two-Phase Jet-IS")[
  *Inputs:* $ell(theta)$, $d$, independent keys $omega_(op("plan")), omega_(op("exec"))$, $R_0$, $R_(op("tot")) >= M$, $n_(op("pairs")) >= 1$, weighting mode (PoU or MIS).
  + *Stage 0 (Discovery, $omega_(op("plan"))$):* Run multi-start L-BFGS-B ($<= 32$ starts for $d <= 30$, 12 for $d > 30$, box $[-15, 15]^d$), filter non-stationary ($norm(nabla ell)_infinity > 10^(-2)$) and low-density ($> 25$ nats below peak) points, fit regularized dense Cholesky ($d <= 150$) or DPLR ($d > 150$, dense fallback if $op("Spread")_k > 2.5$), and merge within symmetric Mahalanobis distance $< 1.5$. If $M = 1, d <= 30$, run a 768-draw $t_(1.5)$ defensive probe to seed tangent charts on ESS $< 12\%$, mean shift $> 1.5$, or boundary divergence.
  + *Stage 1 (Pilot jets & curved gate, $omega_(op("plan"))$):* Draw $R_0$ pilot rays/chart via five damped Halley `jet` steps on @eq:hku to estimate $hat(z)_k$, pilot ESS, and $khat_k$. If $d <= 30$ and any chart has ESS $< 45\%$ or $khat_k > 0.55$, fit @eq:curved_psi (@app:impl) and adopt only on independent validation improvement. Freeze $cal(A)$ and $pi_k$.
  + *Stage 2 (Frozen execution, $omega_(op("exec"))$):* Allocate $R_k >= 1$ rays ($sum_k R_k = R_(op("tot"))$), draw Haar-rotated scrambled Sobol rays (Gaussian rays for DPLR) through $A_k$, sample $G = 2 n_(op("pairs"))$ antithetic radial points/ray via `jax.vmap`, and return draws, $w_(op("PoU"))$ or $w_(op("MIS"))$, $log Zhat$, and diagnostics.
]

= Experiments

We evaluate Jet-IS in double-precision JAX (0.12.1) and SciPy (1.18.1) on six analytical benchmarks ($log Z = 0$, exact samplers): *10D Student-$t$* ($nu = 2.5$, AR(1) scale $0.5^(|i-j|)$), *4-mode 10D GMM* ($sigma = 0.6$), *8-mode 20D GMM* ($sigma = 0.6$), *100D ill-conditioned Gaussian* (Haar-rotated, $kappa = 10^4$), *10D Rosenbrock* (five 2D banana pairs, $b = 25$), and *10D Neal's funnel* ($v tilde.op cal(N)(0, 3^2), x_i | v tilde.op cal(N)(0, e^v)$).

Seven exact-IS methods are compared over 5 seeds at $N = 1,024$ Phase 2 draws ($R_(op("tot")) = 256, n_(op("pairs")) = 2, R_0 = 32$): *Jet-Sheaf (PoU)*, *Jet-Sheaf (MIS)*, straight-ray *Jet-Sheaf (Iso PoU)*, *Flat Multi-Path Laplace* ($1/M$ weighting), *Gaussian Balance (MIS)*, mode-Hessian *Student-$t$ (df=5) Balance* (unscaled; shell-scaled $t_5$ is tested in Section 5.4), and *Single-Origin Jet* ($M = 1$). We report Kish weight ESS/$N$, $|log Zhat - log Z|$, 2-Sliced Wasserstein Distance (SWD, 128 projections), mode TVD, grid-averaged Zhang-Stephens Pareto $khat$ @vehtari2024psis, Phase 2 Exec (s), and end-to-end Wall (s) (partially warmed CPU; @app:impl).

== Main benchmark results

@fig:ess, @fig:logz, and @tab:main summarize the main benchmark across all six targets.

#figure(
  image("../results/figures/fig1_ess_comparison.svg", width: 80%),
  caption: [Importance sampling efficiency (ESS %, mean $plus.minus$ 1 SD, 5 seeds, $N = 1,024$). Jet-Sheaf reaches $91.6\%$ on 10D Student-$t$, $89.7\%$ on 100D Gaussian, $89.8\%$–$90.2\%$ on 4- and 8-mode GMMs, $83.7\%$ on Neal's funnel, and $57.9\%$ on 10D Rosenbrock.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_logz_error.svg", width: 80%),
  caption: [Normalizing-constant error $|log Zhat - log Z|$ (exact $log Z = 0$, floored at $10^(-4)$, dashed line $0.05$). Flat $1/M$ Laplace sits near $log M$ on GMMs; Gaussian Balance fails on Student-$t$, Rosenbrock, and funnel; Jet-Sheaf holds $0.005$–$0.025$ across all six targets.],
) <fig:logz>

#figure(
  {
    set par(leading: 0.42em)
    text(size: 5.7pt)[#include "../results/tables/tab1_main_benchmark.typ"]
  },
  caption: [Main benchmark summary across six analytical targets and seven methods (mean $plus.minus$ 1 SD, 5 seeds, $N = 1,024$ Phase 2 draws, partially warmed CPU). Negative $khat$ indicates a bounded observed upper tail and does not certify mode coverage. Exec (s) is Phase 2; Wall (s) includes planning.],
) <tab:main>

Four patterns emerge:
- *Heavy tails (10D Student-$t$, $nu = 2.5$):* Gaussian Balance collapses to $1.6\%$ ESS ($|log Zhat| = 0.905, khat = 1.01$) and unscaled mode-Hessian $t_5$ reaches $4.7\%$. Jet-IS ($M = 1.0$) achieves $91.6\%$ ESS, $|log Zhat| = 0.005$, and $khat = -1.75$ in $0.03$–$0.09$ s Exec, matching Single-Origin Jet and Iso PoU.
- *Separated mixtures (4-mode 10D, 8-mode 20D GMMs):* Single-Origin Jet misses $M - 1$ modes (TVD $0.650, 0.820$; $|log Zhat| = 1.049, 1.714$) despite $khat = -1.79$ and $90.0\%$–$90.4\%$ ESS, confirming negative $khat$ never certifies mode coverage. Flat $1/M$ Laplace visits all modes (TVD $<= 0.001$) but sits near $Z/M$ ($|log Zhat| = 1.386, 2.079$). Paired Gaussian Balance (MIS) leads on exact GMMs ($92.6\%$–$94.3\%$ ESS, $|log Zhat| <= 1.2 times 10^(-10)$). Jet-IS (PoU/MIS/Iso PoU) recovers all $M = 4.0, 8.0$ modes (TVD $0.008, 0.011$; $89.8\%$–$90.2\%$ ESS; $|log Zhat| = 0.005$–$0.006$), beating $t_5$ Balance ($55.2\%$–$67.3\%$).
- *100D ill-conditioned Gaussian ($kappa = 10^4$):* Merging gives $M = 1.0$. Exact Gaussians hit $100.0\%$ ESS; Jet-IS reaches $89.7\%$ ($|log Zhat| = 0.006, khat = -1.77$, $0.46$ s Exec, $61.75$ s Wall from 100D scouts), beating $t_5$ Balance ($29.6\%$).
- *Curved geometries and atlas topology:* Across all six benchmarks, Phase 1 records zero ridge spawns, bridge splits, ACG tilts, or overlap edges ($h_(op("nerve"))$ undefined). The curved gate fires on 5/5 seeds of Neal's funnel and Rosenbrock ($M = 1.0$) and 0/5 of the other four. On Neal's funnel, Jet-IS lifts ESS from $9.4\%$ (Iso PoU) to $83.7\%$ ($|log Zhat| = 0.014$, mean $khat = 0.51$, max $0.88$). On Rosenbrock (all straight/elliptical baselines $< 1\%$), Jet-IS reaches $57.9\%$ ESS ($|log Zhat| = 0.025, khat = 0.31$), limited by finite-batch L-BFGS-B rather than expressivity (for any $R in op("SO")(d)$, $(R mu, R Q, g)$ represents $R Psi$ identically). Right-skewed weights still induce *low* evidence bias despite Proposition 3: 5/5 funnel runs (mean $-0.0136$) and 4/5 Rosenbrock runs (mean $-0.0247$) fall below truth.

== External comparisons: NUTS, Pathfinder, and `posteriordb`

We compare Jet-IS ($N = 1,024$ Phase 2 draws, 3 seeds) against BlackJAX window-adapted NUTS @cabezas2024blackjax (4 chains, 250 warmup, 300 draws/chain = 1,200 draws) and Multi-Path Pathfinder @zhang2022pathfinder (8 paths, $N = 1,024$ raw importance draws without PSIS) on three analytical targets and four `posteriordb` models @magnusson2024posteriordb (@tab:sota_b): Bayesian linear regression (BLR, 6D), a 5D two-component mixture, and non-centered and centered Eight Schools (10D). Dedicated evidence baselines (bridge/nested sampling, SMC/AIS) are not run. Two fairness caveats apply: Jet-IS uses up to 32 Stage 0 starts versus 8 for Pathfinder and 4 for NUTS, and Jet-IS `posteriordb` wall times ($24.4$–$48.7$ s) exceed BlackJAX NUTS ($8.3$–$11.9$ s); Kish IS ESS/$N$ and MCMC min-coordinate ESS/$N$ also measure different quantities.

On the analytical panel (3 seeds, PoU and MIS identical), Jet-IS reaches $91.5\%$ ESS on 10D Student-$t$ (SWD $0.90, |log Zhat| = 0.005, khat = -1.77$) versus $10.2\%$ for Pathfinder (SWD $1.73, |log Zhat| = 1.211$) and $57.5\%$ for NUTS (SWD $1.02$). On 4-mode 10D GMM, Jet-IS recovers all four modes ($90.2\%$ ESS, TVD $0.007$, SWD $0.10, |log Zhat| = 0.006$) while NUTS traps ($0.2\%$ ESS, $Rhat = 7.12$, SWD $1.33$) and Pathfinder incurs $|log Zhat| = 1.405$ (SWD $0.84$). On 10D Neal's funnel, Jet-IS attains $82.5\%$ ESS ($|log Zhat| = 0.011, khat = 0.55$, SWD $8.40$) versus $2.5\%$ for Pathfinder ($|log Zhat| = 2.077$, SWD $11.67$) and $1.9\%$ for BlackJAX NUTS ($Rhat = 1.09$, $3.3$ divergences/run, SWD $9.20$).

#figure(
  text(size: 7.2pt)[#include "../results/tables/tab4b_sota_posteriordb.typ"],
  caption: [External comparison on `posteriordb` models (3 seeds). Moments are scored against `posteriordb` reference draws (RMS $z$ near $0.02$–$0.03$ is the reference Monte Carlo floor). Jet-IS wall times are $24.4$–$48.7$ s vs. $8.3$–$11.9$ s for BlackJAX NUTS.],
) <tab:sota_b>

On `posteriordb` (@tab:sota_b), exact 1D-quadrature reference evidences for the implemented unnormalized kernels are $log Z = -195.660736$ (BLR) and $-32.004495$ (both Eight Schools parameterizations). Straight-chart Jet-IS matches reference moments on BLR and the 5D mixture (RMS $z = 0.019$–$0.021$, BLR $|log Zhat|$ MAE $0.0054$) while Pathfinder collapses on BLR ($1.0\%$ ESS). On non-centered Eight Schools, curved Jet-IS matches NUTS (RMS $z = 0.032$ vs. $0.035$, $|log Zhat|$ MAE $0.0129$). On centered Eight Schools, Jet-IS reaches $40.5\% plus.minus 23.4\%$ ESS and RMS $z = 0.063$ (NUTS averages $27.0$ divergences/run, RMS $z = 0.106$; Pathfinder $0.6\%$ ESS), but all 3 seeds underestimate $log Z$ (MAE $0.0726$, bringing curved-target runs below truth to 12/13), and the highest-ESS seed ($67.6\%$) has the largest evidence error ($0.1511$), showing Kish ESS under dependent draws does not bound per-run evidence error.

*Compiled NUTS verification (`nutpie` 0.16.11 and `CmdStan` 2.40.0; @tab:colab_nuts).* On an uncontended 2-vCPU VM (4 chains, 3 seeds, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.6 times 10^(-14)$), both compiled engines still fail to mix on the 4-mode GMM ($Rhat = 1.53$–$1.60$), overlap Jet-IS on centered Eight Schools (RMS $z = 0.071$–$0.077$) in $0.19$–$0.30$ s post-compile sampling, and achieve 3x–4.4x *lower* SWD than Jet-IS on Neal's funnel ($1.90$ and $2.81$ vs. $8.40$) despite $1.0$–$4.3$ divergences/run.

#figure(
  text(size: 7.0pt)[
    #table(
      columns: 10,
      align: (left, left, right, right, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 3.5pt, y: 2.6pt),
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
  caption: [Uncontended 2-vCPU NUTS cross-check (3-seed means, 4 chains, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.6 times 10^(-14)$; folded rank-normalized split $Rhat$). Compiled NUTS beats Jet-IS in SWD on Neal's funnel by 3x–4.4x.],
) <tab:colab_nuts>

== High-dimensional scale-up: Matrix-Free DPLR ($d = 100$ to $500$)

We benchmark Matrix-Free DPLR ($k = 16, m = 28$, 64 probes) against Dense Cholesky and DPLR Gaussian / mode-Hessian $t_5$ balance over $d in {100, 250, 500}$ (3 seeds, $N = 1,024$, supplied centers, JIT-warmed; excluding Stage 0 discovery and dispatch) on *Spiked Gauss* ($M = 1, r = 8, kappa approx 10^4$), *Spiked $t$* ($M = 1, nu = 3, r = 8$), *Spiked $t$-Mix* ($M = 4, nu = 4, r = 6$), and adversarial *Dense Cont. Gauss* (continuous geometric spectrum $10^(-2)$ to $10^2$). @tab:highd shows a 42-group subset of the 72 benchmarked groups.

#figure(
  {
    set par(leading: 0.42em)
    text(size: 5.7pt)[#include "../results/tables/tab5_highd_dplr.typ"]
  },
  caption: [High-dimensional scale-up across $d in {100, 250, 500}$ (42-group subset of 72; 3 seeds, $N = 1,024$, supplied centers, warmed factor+plan+exec time). Spread $> 2.5$ triggers dense Cholesky fallback.],
) <tab:highd>

Three findings stand out:
1. *Dense $khat$ degrades at $d = 500$:* Dense Jet-IS keeps $81.4\%$–$86.8\%$ ESS on 500D Spiked $t$ and Spiked $t$-Mix, but mean $khat$ climbs to $1.23$ and $0.60$.
2. *DPLR speedup vs. accuracy tradeoff:* At $d = 500$, DPLR cuts warmed time to $0.40$–$0.50$ s (2.54x–3.28x faster than dense Cholesky), while ESS drops from $81.4\%$–$89.5\%$ to $68.4\%$–$77.5\%$ and $|log Zhat|$ rises 3x–7x ($0.026$–$0.048$ vs. $0.007$–$0.009$). On Spiked Gauss, DPLR Gauss Balance beats DPLR Jet-IS in ESS and runs 6.4x faster at $d = 500$ ($0.071$ vs. $0.457$ s). On 500D heavy tails, however, DPLR Gauss and mode-Hessian $t_5$ collapse to $0.1\%$–$0.2\%$ ESS ($|log Zhat| = 3.9$–$144.3$), whereas DPLR Jet-IS holds $68.4\%$ ESS on Spiked $t$ and $77.5\%$ on Spiked $t$-Mix. (Read $khat$ alongside ESS and $|log Zhat|$, as the custom estimator returns $0.10$–$0.11$ on collapsed DPLR $t_5$ rows.)
3. *Adversarial continuous spectrum:* Rank-16 DPLR fails on Dense Cont. Gauss ($0.43\%$ ESS, $|log Zhat| = 481.8$ at $d = 500$) due to $d - 16$ uncaptured eigenvalues. Bulk Ritz spread cleanly separates regimes ($1.13$–$1.36$ on spiked targets vs. $9.79$–$15.30$ on continuous spectra), routing continuous spectra to dense Cholesky ($89.5\%$ ESS).

== Targeted ablations

To isolate radial jets, the triangular map, and shell scaling, @tab:ablations reports three targeted ablations ($N = 1,024$ frozen draws).

#figure(
  text(size: 6.4pt)[
    #table(
      columns: 7,
      align: (left, left, left, right, right, right, right),
      stroke: none,
      inset: (x: 3.5pt, y: 2.3pt),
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

1. *Map vs. radial jets (Ablation A):* On the identical frozen $Psi_k$, a plain RQMC Gaussian base delivers $45.5\%$ ESS on Rosenbrock and $64.4\%$ on Neal's funnel; radial jets add $+8.8$ points on Rosenbrock ($54.3\%$, cutting below-truth seeds from 5/5 to 2/5) and $+15.7$ points on Neal's funnel ($80.1\%$, rescuing a weak seed from $7.5\%$ to $68.1\%$).
2. *Shell-scaled $t_5$ (Ablation B1):* Rescaling mode-Hessian $t_5$ by the 8-ray factor $alpha = exp(op("median")(s^*) - frac(1, 2) log d)$ recovers $sqrt(1 + d/nu)$ and lifts $t_5$ to $73.4\%$ (10D), $64.9\%$ (100D), and $66.8\%$ (500D). Jet-IS keeps $+18.4$ points at 10D ($91.8\%, khat = -1.85$ vs. $+0.49$) and $+9.0$ points at 100D ($73.9\%$), while at 500D Shell-Scaled $t_5$ matches DPLR Jet-IS ($66.8\%$ vs. $67.8\%$) as angular DPLR error dominates.
3. *Mass-covering $alpha = 2$ refinement (Ablation B2):* Fixed-batch $chi^2$ refinement lifts Neal's funnel + Gaussian to $93.1\%$ ESS ($|log Zhat| = 0.0092$) and stabilizes centered Eight Schools ($38.0\% plus.minus 11.7\%$), but overfits Rosenbrock ($24.8\%$), leaves 11/13 curved runs below truth, and destabilizes radial jets ($0.5\%$–$17.7\%$ ESS) via off-batch curvature spikes.

= Limitations and conclusion

Five boundaries delimit Jet-IS:
- *Exact Gaussians and 500D elliptical $t$:* Gaussian Balance leads on exact Gaussians and Spiked Gauss ($d = 100$–$500$), and Shell-Scaled $t_5$ matches DPLR Jet-IS at $d = 500$ ($66.8\%$ vs. $67.8\%$), while Jet-IS keeps $+9$ to $+18$ point gains at $d = 10$–$100$.
- *Curved-chart realizability and low evidence bias:* 10D Rosenbrock and Neal's funnel lie inside or nearly inside @eq:curved_psi ($d <= 30$); the map gives $45.5\%$–$64.4\%$ ESS while jets add $+8.8$ to $+15.7$ points, and low evidence bias persists under reverse-KL and fixed-batch $alpha = 2$ refinement.
- *NUTS cost matching and funnel SWD:* `posteriordb` and compiled NUTS comparisons are not cost-matched ($24.4$–$48.7$ s for Jet-IS vs. $8.3$–$11.9$ s BlackJAX NUTS and $0.15$–$0.36$ s `CmdStan`/`nutpie` sampling), and compiled NUTS attains 3x–4.4x lower SWD on Neal's funnel.
- *High-dimensional spectral and discovery limits:* Rank-16 DPLR fails on gapless continuous spectra, trades 3x–7x higher $|log Zhat|$ error against dense Cholesky at $d = 500$, Dense Jet-IS reaches $khat = 1.23$ on 500D Spiked $t$, and Section 5.3 supplies centers without Stage 0 discovery.
- *Overlap-graph bridge synchronization (future work):* Constant-sheaf overlap-graph synchronization @meng1996simulating @curry2014sheaves @hansen2019spectral, ridge spawning, bridge splitting, and ACG tilting never fired on our benchmarks and remain future work for overlapping curved manifolds.

In summary, Jet-IS pairs five-step damped Halley fourth-order Taylor-mode radial collapse in log-radius coordinates with a smooth partition of unity, pilot-gated triangular maps ($d <= 30$), and Matrix-Free DPLR ($d > 150$), guaranteeing exact-arithmetic unbiasedness and bounded polynomial-envelope weights on affine charts while delineating where Gaussian or shell-scaled $t_5$ proposals suffice.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs <app:proofs>

*Proof of Proposition 1.* Since $rho_(k) >= 0$ and $sum_k rho_(k) = 1$, Tonelli's theorem gives $sum_k Z_(k)^(op("PoU")) = integral_(RR^d) (sum_k rho_(k)) ptilde d theta = Z$. For $f in L^1(ptilde d theta)$, $sum_k integral rho_(k) ptilde |f| d theta = integral ptilde |f| d theta < infinity$, so Fubini's theorem and cancelling $tilde(pi)_k q_(k)$ a.e. give $EE_(Q)[w_(op("PoU"))(k, theta) f(theta)] = sum_k tilde(pi)_k integral q_(k) frac(rho_(k) ptilde, tilde(pi)_k q_(k)) f d theta = integral ptilde f d theta$, and $f equiv 1$ yields $Z$. $square$

*Proof of Proposition 2.* For $x = A_k z tilde.op cal(N)(0, Lambda_k)$, setting $x = r u$ ($d x = r^(d-1) d r d sigma(u)$) and $t = frac(1, 2) r^2 (u^T Lambda_(k)^(-1) u)$ gives
$ q_(k,op("ang"))(u) = (2 pi)^(-d/2) |det Lambda_k|^(-1/2) frac(2^(d/2 - 1), (u^T Lambda_(k)^(-1) u)^(d/2)) integral_0^infinity t^(d/2 - 1) e^(-t) d t = Omega_d^(-1) |det Lambda_k|^(-1/2) (u^T Lambda_(k)^(-1) u)^(-d/2), $
which matches @eq:acg_density, integrates to $1$ on $S^(d-1)$ by Fubini, and is uniformly bounded away from $0$ and $infinity$ since $0 < lambda_(min)(Lambda_k) <= (u^T Lambda_(k)^(-1) u)^(-1) <= lambda_(max)(Lambda_k) < infinity$. $square$

*Proof of Theorem 1.* Since $rho_(k) <= 1$, $exp(h_(k,u)(s)) <= ptilde(mu_k + e^s L_k u) e^(d s)$. With $c_u = norm(L_k u)_2 >= sigma_(min)(L_k) > 0$, $norm(mu_k + e^s L_k u)_2 >= frac(1, 2) sigma_(min)(L_k) e^s$ for $e^s >= 2 norm(mu_k)_2 / sigma_(min)(L_k)$, so $exp(h_(k,u)(s)) <= C_2 e^(-nu s)$ as $s -> +infinity$ ($C_2$ independent of $u$); as $s -> -infinity$, $ptilde <= C_1$ gives $exp(h_(k,u)(s)) <= C_1 e^(d s)$. In @eq:logq_rad, compact clamps keep $tau in [tau_(min), tau_(max)]$ and $|s_(op("loc"))| <= S_(max)$ uniformly in $u$. As $|s| -> infinity$, $|y| tilde.op |s|/tau$ and $|xi| asymp C_3 |y|^delta$, so $q_(k,op("rad"))(s | u) asymp |xi|^(-eta) |y|^(-1) asymp |s|^(-(eta delta + 1))$ uniformly with worst-case exponent $eta delta_(max) + 1$. Because $e^(-nu s) |s|^(eta delta_(max) + 1) -> 0$ ($s -> +infinity$) and $e^(d s) |s|^(eta delta_(max) + 1) -> 0$ ($s -> -infinity$), the ratio is uniformly bounded outside $[-S_0, S_0]$, and bounded on $[-S_0, S_0]$ by compactness and positivity of $q_(k,op("rad"))$. Combining with $q_(k,op("ang"))(u) >= c_(min) > 0$ (Proposition 2) yields $sup_(theta != mu_k) w_(op("PoU"))(k, theta) < infinity$ and finite conditional variance for all $f in L^2(p)$. $square$

*Proof of Theorem 2.* Letting $Y = w_(op("PoU"))(k, theta) f(theta)$, $EE_(Q)[Y | theta] = w_(op("MIS"))(theta) f(theta)$ by @eq:wmis, so the law of total variance gives $Var_(Q)(Y) = Var_(Q)(w_(op("MIS"))(theta) f(theta)) + EE_(Q)[Var_(Q)(Y | theta)] >= Var_(Q)(w_(op("MIS"))(theta) f(theta))$, with equality iff $Var_(Q)(Y | theta) = 0$ a.s. $square$

*Proof of Proposition 3.* Conditional on $cal(A)$, each $q_(k)$ is a fixed normalized density on $RR^d without {mu_k}$ (by Proposition 2, @eq:logq_chart, and global bijectivity of $Psi_k$) with $tilde(pi)_k = R_k / R_(op("tot")) > 0$. For each nonzero prevector $z'_(k,r)$, the independent Haar rotation $Q_k$ makes $Q_k z'_(k,r) / norm(z'_(k,r))_2$ uniform on $S^(d-1)$, giving ray $u_(k,r)$ marginal $op("ACG")(Lambda_k)$, and antithetic $(xi, -xi)$ each have marginal $t_eta(0, 1)$, so every draw $theta_(k,r,g)$ has marginal $q_(k)$. By linearity and Proposition 1 (and @eq:wmis), $EE[Zhat | cal(A)] = sum_k tilde(pi)_k integral q_(k) w(k, theta) d theta = Z$, and the tower property over $omega_(op("plan"))$ gives $EE[Zhat] = Z$. $square$

= Implementation and Experimental Details <app:impl>

*Phase 1 ACG tilting, curved-chart optimization, and DPLR Lanczos.* A chart keeps $Lambda_k = I_d$ if fewer than $max(8, d)$ pilot weights are finite, $op("ESS")_k < 2$, or isotropic ESS $>= 65\%$; otherwise $Lambda_k$ aligns to the weighted pilot scatter $S_k = d sum_n bar(w)_(k,n) u_(k,n) u_(k,n)^T$ with shrinkage $lambda_k = op("clip")(max(0.25, d/(d + op("ESS")_k)), 0.25, 0.85)$ toward $I_d$, damped Tyler refinement when $op("ESS")_k >= 2 d$, eigenvalues clamped to $[0.25, 4.0]$, and trace normalized to $d$. When curved fitting triggers ($d <= 30$, ESS $< 45\%$ or $khat > 0.55$), Phase 1 runs: (1) a Gaussian RQMC-ELBO warm-start ($<= 100$ L-BFGS-B steps, $N_(op("QMC")) = 256$ antithetic Sobol draws, log-diagonals clipped to $[-8, 8]$); (2) a whitened Hessian-variation PCA basis $Q_(op("hv"))$ scoring PCA eigenvectors $q_k$ of $Sigma_(op("VI"))$ by
$ s_k = norm(Sigma_(op("VI"))^(1/2) (H(mu_(op("VI")) + frac(1, 2) sigma_k q_k) - H(mu_(op("VI")) - frac(1, 2) sigma_k q_k)) Sigma_(op("VI"))^(1/2))_F $ <eq:hv_score>
and sorting descending ($det Q_(op("hv")) = +1$); and (3) safeguarded L-BFGS-B over $Q_0 in {Q_(op("hv")), I_d}$ on $N_(op("QMC")) = 512$ antithetic Sobol draws ($10^(-3)$ quadratic penalty on $A, W$, $<= 180$ iterations, nonfinite penalty $10^(12)$ with restoring gradient), adopting $Psi$ only if an independent validation pilot confirms $> 1.15 times$ ESS or $Delta khat < -0.15$ at $>= 0.9 times$ ESS with zero nonfinite weights. For $d > 150$, Pass 1 of Deflated Two-Stage Lanczos/HVP extracts delocalized spikes ($lambda_j > 3.5 dot op("median")$, IPR $< 0.25$) to deflate the 64-probe Rademacher HVP diagonal $D_k$, and Pass 2 runs $m = 28$ CGS2 Lanczos steps on $D_k^(-1/2) P D_k^(-1/2)$, retaining the $k = 16$ Ritz pairs maximizing $|log mu_j|$.

*Numerical stabilization and benchmark setup.* Three safeguards stabilize `jax.experimental.jet`: (1) @eq:pou uses a constant primal shift $m = max_j op("logit")_j$ outside `jet` and masks padded slots before exponentiation; (2) $s$ is unclipped in $Phi_k$ with $delta in [0.90, 1.40]$ and chart arrays padded to $max(16, M)$; (3) forward rays normalize via scaled norm (zero $->$ $e_1$), while cross-chart MIS inverts other charts via $s = log(max_i |z_i|) + log norm(z / max_i |z_i|)_2$ (agreement within $1.2 times 10^(-13)$ down to $r = 10^(-200)$ at the origin; rounding degrades near $r approx 10^(-13)$ for $mu_k != 0$). Hessians share eigenvalue bounds $[10^(-3), 10^9]$ and covariance jitter $10^(-12)$; CPU timings run a partial warmup so Wall (s) can include initial-seed XLA recompilation; Pareto $khat$ uses grid-averaged Zhang-Stephens without Stan `loo` prior shrinkage; SWD compares resampled draws against 4,000 exact draws over 128 projections.
