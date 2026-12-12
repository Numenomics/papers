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
1. *Log-radius fourth-order Taylor-mode radial collapse (Jet-IS):* Five damped Halley `jax.experimental.jet` steps in $s = log r$ fit SAS-Student-$t$ proposals on smooth partition-of-unity charts with RQMC Sobol rays, giving exact-arithmetic unbiasedness, bounded weights on polynomial-envelope affine charts (Propositions 1–3, Theorem 1), and a Rao-Blackwellized balance-heuristic option (Theorem 2).
2. *Gated curved-map and Matrix-Free DPLR extensions:* Pilot-gated triangular maps ($d <= 30$) and spectral-residual-gated DPLR ($d > 150$) handle curved ridges, funnels, and spiked 500D posteriors.
3. *Empirical characterization and ablations:* Across 10D–500D targets, `posteriordb` models (vs. BlackJAX NUTS, PF, `nutpie`, `CmdStan`), and three ablations (Map+Gaussian vs. Map+Jet, shell-scaled $t_5$, $alpha = 2$ refinement), we map where radial jets help and where simpler baselines suffice.

= Related work

*Multi-path Laplace and variational IS.* Pathfinder @zhang2022pathfinder builds L-BFGS normal approximations under $1/M$ PSIS resampling @vehtari2024psis. Multi-modal Laplace mixtures @egea2026multimodal give $O(n^(-1/2))$ Hellinger bounds, and wrapped tangent Gaussians @hartmann2026beyond map contrast charts, without radial Taylor-mode collapse or PoU charts.

*Spherical-radial integration, triangular maps, and MIS.* Classical spherical-radial methods @monahan1997spherical @geweke1989bayesian @bauwens2004adaptive and adaptive Gauss-Hermite analyses @bilodeau2024stochastic evaluate radii pointwise without local charts. Our curved chart $Psi_k$ (Section 3.3) is a one-layer reverse-KL autoregressive flow linked to warp bridge sampling @meng1996simulating @gronau2020bridgesampling. Chart combination uses Veach-Guibas balance heuristics @veach1995optimally, defensive mixtures @owen2000safe, adaptive MIS @cornuet2012adaptive @martino2017layered @bugallo2017adaptive @elvira2019generalized, and multi-state bridges @shirts2008statistically.

*Taylor-mode AD.* Univariate Taylor arithmetic propagates $K$-th order directional derivatives in $O(K^2)$ scalar ops @griewank2008evaluating (`jax.experimental.jet` @bettencourt2019taylor), with graph-collapsing @dangel2025collapsing and molecular physics @yachmenev2025vibrojet extensions; Jet-IS applies fourth-order `jet` in log-radius coordinates.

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
Forward rays $L_k u$, inverse whitening $L_k^(-1)(theta - mu_k)$, PoU forms, and $log |det L_k| = -frac(1, 2) sum_i log D_(k,i) - frac(1, 2) sum_j log mu_(k,j)$ run in $O(k d)$ without dense matrices (roundtrip $1.1 times 10^(-15)$, log-det agreement $9.1 times 10^(-13)$), fitted via Deflated Two-Stage Lanczos/HVP ($k = 16, m = 28$, 64 Rademacher probes; @app:impl). In general DPLR factors $D^(-1/2)(beta I_d + V Delta V^T)$, exact unweighted/importance round-trip ($L_k^(-1) L_k = I_d$) requires either orthonormal columns ($V^T V = I_k$) or the exact $k times k$ Woodbury solve $M_k^(-1) Delta$; otherwise non-orthogonality leaves $O(norm(V^T V - I))$ weight bias (`pudding` Pilot F-2, fixed in `numenomics` `transform.rs`). Bulk Ritz spread $op("Spread")_k = max(mu_(op("bulk"))) / min(mu_(op("bulk"))) > 2.5$ triggers dense Cholesky fallback (spiked $1.1$–$1.4$ vs. continuous $> 9$).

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

Algorithm 1 summarizes Jet-IS (@app:impl gives safeguards; 215,040 draws across 210 runs had zero center hits or nonfinite values).

#algorithm(title: "Two-Phase Jet-IS")[
  *Inputs:* $ell(theta)$, $d$, keys $omega_(op("plan")) perp omega_(op("exec")) $, $R_0$, $R_(op("tot")) >= M$, $n_(op("pairs")) >= 1$, mode (PoU or MIS).
  + *Stage 0 ($omega_(op("plan"))$):* Run multi-start L-BFGS-B ($<= 32$ starts for $d <= 30$, 12 for $d > 30$, $[-15, 15]^d$), filter non-stationary ($norm(nabla ell)_infinity > 10^(-2)$) and $> 25$ nats below peak, fit regularized dense Cholesky ($d <= 150$) or DPLR ($d > 150$, dense fallback if $op("Spread")_k > 2.5$), and merge within symmetric Mahalanobis distance $< 1.5$. If $M = 1, d <= 30$, run a 768-draw $t_(1.5)$ defensive probe to seed tangent charts on ESS $< 12\%$, mean shift $> 1.5$, or divergence.
  + *Stage 1 ($omega_(op("plan"))$):* Draw $R_0$ pilot rays/chart via five damped Halley `jet` steps on @eq:hku to estimate $hat(z)_k$, ESS, and $khat_k$. If $d <= 30$ and ESS $< 45\%$ or $khat_k > 0.55$, fit @eq:curved_psi (@app:impl) and adopt only on independent validation improvement. Freeze $cal(A)$ and $pi_k$.
  + *Stage 2 ($omega_(op("exec"))$):* Allocate $R_k >= 1$ rays ($sum_k R_k = R_(op("tot"))$), draw Haar-rotated Sobol rays (Gaussian for DPLR) through $A_k$, sample $G = 2 n_(op("pairs"))$ antithetic radial points/ray via `jax.vmap`, and return draws, $w_(op("PoU"))$ or $w_(op("MIS"))$, $log Zhat$, and diagnostics.
]

= Experiments

We evaluate Jet-IS in float64 JAX (0.12.1) and SciPy (1.18.1) on six analytical benchmarks ($log Z = 0$, exact samplers): *10D Student-$t$* ($nu = 2.5$, AR(1) scale $0.5^(|i-j|)$), *4-mode 10D GMM* ($sigma = 0.6$), *8-mode 20D GMM* ($sigma = 0.6$), *100D ill-conditioned Gaussian* (Haar-rotated, $kappa = 10^4$), *10D Rosenbrock* (five 2D pairs, $b = 25$), and *10D Neal's funnel* ($v tilde.op cal(N)(0, 3^2), x_i | v tilde.op cal(N)(0, e^v)$). Seven exact-IS methods run over 5 seeds at $N = 1,024$ Phase 2 draws ($R_(op("tot")) = 256, n_(op("pairs")) = 2, R_0 = 32$): *Jet-Sheaf (PoU)*, *Jet-Sheaf (MIS)*, straight-ray *Jet-Sheaf (Iso PoU)*, *Flat Multi-Path Laplace* ($1/M$), *Gaussian Balance (MIS)*, mode-Hessian *Student-$t$ (df=5) Balance* (unscaled; shell-scaled $t_5$ in Section 5.4), and *Single-Origin Jet* ($M = 1$). We report Kish ESS/$N$, $|log Zhat - log Z|$, 2-SWD (128 projections), mode TVD, grid-averaged Zhang-Stephens $khat$ @vehtari2024psis, and Phase 2 Exec / end-to-end Wall time (partially warmed CPU; @app:impl).

== Main benchmark results

@fig:ess, @fig:logz, and @tab:main summarize the main benchmark.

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

*Summary (@tab:main, @fig:ess, @fig:logz).* (1) *10D Student-$t$ ($nu=2.5$):* Gaussian Balance collapses ($1.6\%$ ESS, $|log Zhat|=0.905, khat=1.01$) and unscaled $t_5$ hits $4.7\%$; Jet-IS ($M=1$) reaches $91.6\%$ ESS ($|log Zhat|=0.005, khat=-1.75$) in $0.03$–$0.09$ s Exec. (2) *Separated GMMs (4-mode 10D, 8-mode 20D):* Single-Origin Jet misses $M-1$ modes (TVD $0.650, 0.820; |log Zhat|=1.049, 1.714$) despite $khat=-1.79$ and $90.0\%$–$90.4\%$ ESS; Flat $1/M$ Laplace sits near $Z/M$ ($|log Zhat|=1.386, 2.079$); Gaussian Balance leads on exact GMMs ($92.6\%$–$94.3\%$ ESS, $|log Zhat| <= 1.2 times 10^(-10)$); Jet-IS recovers all modes (TVD $0.008, 0.011$; $89.8\%$–$90.2\%$ ESS; $|log Zhat|=0.005$–$0.006$), beating $t_5$ Balance ($55.2\%$–$67.3\%$). (3) *100D Gaussian ($kappa=10^4, M=1$):* Exact Gaussians hit $100.0\%$; Jet-IS reaches $89.7\%$ ($|log Zhat|=0.006, khat=-1.77$, $0.46$ s Exec, $61.75$ s Wall), beating $t_5$ Balance ($29.6\%$). (4) *Curved targets & topology:* Phase 1 records zero ridge spawns, bridge splits, ACG tilts, or overlap edges ($h_(op("nerve"))$ undefined); the curved gate fires on 5/5 Neal's funnel ($M=1$, $9.4\% -> 83.7\%$ ESS, $|log Zhat|=0.014$, mean $khat=0.51$, max $0.88$) and Rosenbrock seeds ($<1\% -> 57.9\%$ ESS, $|log Zhat|=0.025, khat=0.31$, limited by finite-batch L-BFGS-B since $(R mu, R Q, g)$ represents $R Psi$ identically), with right-skewed weights still biasing $log Zhat$ low on 5/5 funnel (mean $-0.0136$) and 4/5 Rosenbrock ($-0.0247$) runs.

== External comparisons: NUTS, Pathfinder, and `posteriordb`

We compare Jet-IS ($N = 1,024$, 3 seeds) against BlackJAX window-adapted NUTS @cabezas2024blackjax (4 chains, 250 warmup, 300 draws/chain = 1,200 draws) and *BlackJAX PF (raw-IS, no PSIS)* (8 paths, $N = 1,024$ draws, distinct from PSIS-resampled Stan MultiPathfinder @zhang2022pathfinder) on three analytical targets and four `posteriordb` models @magnusson2024posteriordb (@tab:sota_b): BLR (6D), 5D two-component mixture, and non-centered/centered Eight Schools (10D). Dedicated evidence baselines (bridge/nested sampling, SMC/AIS) are not run. Caveats: Jet-IS uses up to 32 Stage 0 starts vs. 8 (PF) and 4 (NUTS); Jet-IS `posteriordb` wall times ($24.4$–$48.7$ s) exceed BlackJAX NUTS ($8.3$–$11.9$ s); and Kish IS ESS/$N$ and MCMC min-ESS/$N$ differ.

On the analytical panel (3 seeds, PoU/MIS identical), Jet-IS reaches $91.5\%$ ESS on 10D Student-$t$ (SWD $0.90, |log Zhat| = 0.005, khat = -1.77$) vs. $10.2\%$ for BlackJAX PF (SWD $1.73, |log Zhat| = 1.211$) and $57.5\%$ for NUTS (SWD $1.02$); recovers all four modes on 4-mode 10D GMM ($90.2\%$ ESS, TVD $0.007$, SWD $0.10, |log Zhat| = 0.006$) while NUTS traps ($0.2\%$, $Rhat = 7.12$, SWD $1.33$) and PF incurs $|log Zhat| = 1.405$; and reaches $82.5\%$ ESS on 10D Neal's funnel ($|log Zhat| = 0.011, khat = 0.55$, SWD $8.40$) vs. $2.5\%$ for PF ($|log Zhat| = 2.077$, SWD $11.67$) and $1.9\%$ for NUTS ($Rhat = 1.09$, $3.3$ div., SWD $9.20$).

#figure(
  text(size: 7.2pt)[#include "../results/tables/tab4b_sota_posteriordb.typ"],
  caption: [External comparison on `posteriordb` models (3 seeds). `BlackJAX PF` uses raw-IS without PSIS. Moments score against `posteriordb` reference draws (RMS $z approx 0.02$–$0.03$ MC floor). Jet-IS wall times are $24.4$–$48.7$ s vs. $8.3$–$11.9$ s for BlackJAX NUTS.],
) <tab:sota_b>

On `posteriordb` (@tab:sota_b), 1D-quadrature evidences for the implemented unnormalized kernels are $log Z = -195.660736$ (BLR) and $-32.004495$ (Eight Schools). Straight-chart Jet-IS matches references on BLR and 5D mixture (RMS $z = 0.019$–$0.021$, BLR $|log Zhat|$ MAE $0.0054$) while BlackJAX PF collapses on BLR ($1.0\%$ ESS). On non-centered Eight Schools, curved Jet-IS matches NUTS (RMS $z = 0.032$ vs. $0.035$, $|log Zhat|$ MAE $0.0129$). On centered Eight Schools, Jet-IS reaches $40.5\% plus.minus 23.4\%$ ESS and RMS $z = 0.063$ (NUTS $27.0$ div., RMS $z = 0.106$; PF $0.6\%$), but all 3 seeds underestimate $log Z$ (MAE $0.0726$, $12/13$ curved runs below truth), with the highest-ESS seed ($67.6\%$) giving the largest error ($0.1511$).

*Compiled NUTS (`nutpie` 0.16.11 and `CmdStan` 2.40.0; @tab:colab_nuts).* On an uncontended 2-vCPU VM (BridgeStan parity $<= 3.6 times 10^(-14)$), both engines still fail to mix on 4-mode GMM ($Rhat = 1.53$–$1.60$), overlap Jet-IS on centered Eight Schools (RMS $z = 0.071$–$0.077$) in $0.19$–$0.30$ s sampling, and achieve 3x–4.4x *lower* SWD on Neal's funnel ($1.90, 2.81$ vs. $8.40$) despite $1.0$–$4.3$ divergences/run.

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

*Findings (@tab:highd).* (1) *Dense $khat$ degrades at $d = 500$:* Dense Jet-IS keeps $81.4\%$–$86.8\%$ ESS on 500D Spiked $t$ and Spiked $t$-Mix, but mean $khat$ climbs to $1.23$ and $0.60$. (2) *DPLR speedup vs. accuracy:* At $d = 500$, DPLR runs in $0.40$–$0.50$ s (2.54x–3.28x faster than dense Cholesky), trading ESS ($81.4\%$–$89.5\% -> 68.4\%$–$77.5\%$) and $|log Zhat|$ ($0.007$–$0.009 -> 0.026$–$0.048$); DPLR Gauss Balance beats DPLR Jet-IS on Spiked Gauss (6.4x faster, $0.071$ vs. $0.457$ s), while on 500D heavy tails DPLR Gauss and mode-$t_5$ collapse ($0.1\%$–$0.2\%$ ESS, $|log Zhat| = 3.9$–$144.3$; custom $khat$ reads $0.10$–$0.11$ on collapsed rows) whereas DPLR Jet-IS holds $68.4\%$–$77.5\%$ ESS. (3) *Continuous spectrum:* Rank-16 DPLR fails on Dense Cont. Gauss ($0.43\%$ ESS, $|log Zhat| = 481.8$ at $d = 500$), while bulk Ritz spread ($1.13$–$1.36$ spiked vs. $9.79$–$15.30$ continuous) cleanly routes continuous spectra to dense Cholesky ($89.5\%$ ESS).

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

*Ablation findings (@tab:ablations).* (A) On identical frozen $Psi_k$, radial jets add $+8.8$ ESS points on Rosenbrock ($45.5\% -> 54.3\%$, below-truth seeds $5/5 -> 2/5$) and $+15.7$ on Neal's funnel ($64.4\% -> 80.1\%$, rescuing a weak $7.5\%$ seed to $68.1\%$). (B1) Rescaling mode-Hessian $t_5$ by 8-ray $alpha = exp(op("median")(s^*) - frac(1, 2) log d)$ recovers $sqrt(1 + d/nu)$ and lifts $t_5$ to $73.4\%$ (10D), $64.9\%$ (100D), and $66.8\%$ (500D); Jet-IS retains $+18.4$ points at 10D ($91.8\%, khat = -1.85$ vs. $+0.49$) and $+9.0$ at 100D ($73.9\%$), matching at 500D ($67.8\%$ vs. $66.8\%$) as DPLR angular error dominates. (B2) Fixed-batch $chi^2$ refinement lifts Neal's funnel + Gaussian to $93.1\%$ ESS ($|log Zhat| = 0.0092$) and stabilizes centered Eight Schools ($38.0\% plus.minus 11.7\%$), but overfits Rosenbrock ($24.8\%$), leaves 11/13 curved runs below truth, and destabilizes radial jets ($0.5\%$–$17.7\%$ ESS) via off-batch curvature spikes.

= Limitations and conclusion

Five boundaries delimit Jet-IS: (1) *Exact Gaussians & 500D elliptical $t$:* Gaussian Balance leads on exact/Spiked Gauss, and Shell-Scaled $t_5$ matches DPLR Jet-IS at $d = 500$ ($66.8\%$ vs. $67.8\%$), while Jet-IS keeps $+9$ to $+18$ points at $d = 10$–$100$. (2) *Curved realizability & bias:* 10D Rosenbrock and Neal's funnel lie inside/nearly inside @eq:curved_psi ($d <= 30$), with low evidence bias persisting under reverse-KL and $alpha = 2$ refinement. (3) *NUTS cost & SWD:* `posteriordb` and compiled NUTS runs are not cost-matched ($24.4$–$48.7$ s vs. $8.3$–$11.9$ s BlackJAX NUTS and $0.15$–$0.36$ s `CmdStan`/`nutpie`), and compiled NUTS gets 3x–4.4x lower funnel SWD. (4) *High-D spectral/discovery limits:* Rank-16 DPLR fails on continuous spectra, trades 3x–7x higher $|log Zhat|$ error at $d = 500$ (where Dense Jet-IS hits $khat = 1.23$ on Spiked $t$), and Section 5.3 supplies centers without Stage 0 discovery. (5) *Overlap synchronization:* Constant-sheaf bridge synchronization @meng1996simulating @curry2014sheaves @hansen2019spectral, ridge spawning, bridge splitting, and ACG tilting never fired and remain future work. In summary, Jet-IS combines log-radius fourth-order Taylor-mode radial collapse, smooth partitions of unity, pilot-gated triangular maps ($d <= 30$), and Matrix-Free DPLR ($d > 150$), giving exact-arithmetic unbiasedness and bounded polynomial-envelope weights on affine charts while mapping where simpler Gaussian or shell-scaled $t_5$ baselines suffice.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs <app:proofs>

*Proposition 1.* Since $rho_(k) >= 0$ and $sum_k rho_(k) = 1$, Tonelli gives $sum_k Z_(k)^(op("PoU")) = integral (sum_k rho_(k)) ptilde d theta = Z$. For $f in L^1(ptilde d theta)$, $sum_k integral rho_(k) ptilde |f| d theta = integral ptilde |f| d theta < infinity$, so Fubini and cancelling $tilde(pi)_k q_(k)$ a.e. yield $EE_(Q)[w_(op("PoU"))(k, theta) f(theta)] = integral ptilde f d theta$ ($Z$ at $f equiv 1$). $square$

*Proposition 2.* For $x = A_k z tilde.op cal(N)(0, Lambda_k)$, setting $x = r u$ ($d x = r^(d-1) d r d sigma(u)$) and $t = frac(1, 2) r^2 (u^T Lambda_(k)^(-1) u)$ gives $q_(k,op("ang"))(u) = Omega_d^(-1) |det Lambda_k|^(-1/2) (u^T Lambda_(k)^(-1) u)^(-d/2)$, integrating to $1$ on $S^(d-1)$ and bounded away from $0, infinity$ via $0 < lambda_(min)(Lambda_k) <= (u^T Lambda_(k)^(-1) u)^(-1) <= lambda_(max)(Lambda_k) < infinity$. $square$

*Theorem 1.* Since $rho_(k) <= 1$, $exp(h_(k,u)(s)) <= ptilde(mu_k + e^s L_k u) e^(d s)$. With $norm(L_k u)_2 >= sigma_(min)(L_k) > 0$, $norm(mu_k + e^s L_k u)_2 >= frac(1, 2) sigma_(min)(L_k) e^s$ for large $e^s$, giving $exp(h_(k,u)(s)) <= C_2 e^(-nu s)$ as $s -> +infinity$ ($C_2$ uniform in $u$) and $<= C_1 e^(d s)$ as $s -> -infinity$. Compact clamps keep $tau in [tau_(min), tau_(max)]$ and $|s_(op("loc"))| <= S_(max)$ uniformly; as $|s| -> infinity$, $|y| tilde.op |s|/tau$ and $|xi| asymp C_3 |y|^delta$ give $q_(k,op("rad"))(s | u) asymp |s|^(-(eta delta + 1))$ with worst exponent $eta delta_(max) + 1$. Thus $exp(h_(k,u)) / q_(k,op("rad"))$ vanishes as $|s| -> infinity$ and is bounded on $[-S_0, S_0]$ by compactness and positivity; Proposition 2 ($q_(k,op("ang")) >= c_(min) > 0$) yields $sup_(theta != mu_k) w_(op("PoU"))(k, theta) < infinity$ and finite conditional variance for $f in L^2(p)$. $square$

*Theorem 2.* With $Y = w_(op("PoU"))(k, theta) f(theta)$, $EE_(Q)[Y | theta] = w_(op("MIS"))(theta) f(theta)$ (@eq:wmis), so total variance gives $Var_(Q)(Y) = Var_(Q)(w_(op("MIS"))(theta) f(theta)) + EE_(Q)[Var_(Q)(Y | theta)] >= Var_(Q)(w_(op("MIS"))(theta) f(theta))$, with equality iff $Var_(Q)(Y | theta) = 0$ a.s. $square$

*Proposition 3.* Given $cal(A)$, each $q_(k)$ is normalized on $RR^d without {mu_k}$ (Prop. 2, @eq:logq_chart, bijective $Psi_k$) with $tilde(pi)_k = R_k / R_(op("tot")) > 0$. Independent Haar $Q_k$ makes $u_(k,r) tilde.op op("ACG")(Lambda_k)$, and $(xi, -xi)$ each have marginal $t_eta(0, 1)$, so every draw has marginal $q_(k)$. Linearity and Prop. 1 give $EE[Zhat | cal(A)] = Z$, and the tower property over $omega_(op("plan"))$ gives $EE[Zhat] = Z$. $square$

= Implementation and Experimental Details <app:impl>

*Phase 1 ACG tilting, curved-chart optimization, and DPLR Lanczos.* A chart keeps $Lambda_k = I_d$ if $< max(8, d)$ pilot weights are finite, $op("ESS")_k < 2$, or isotropic ESS $>= 65\%$; else $Lambda_k$ shrinks weighted pilot scatter $S_k = d sum_n bar(w)_(k,n) u_(k,n) u_(k,n)^T$ toward $I_d$ with $lambda_k = op("clip")(max(0.25, d/(d + op("ESS")_k)), 0.25, 0.85)$, damped Tyler refinement for $op("ESS")_k >= 2 d$, eigenvalues in $[0.25, 4.0]$, and trace $d$. When curved fitting triggers ($d <= 30$), Phase 1 runs: (1) Gaussian RQMC-ELBO warm-start ($<= 100$ L-BFGS-B steps, $N_(op("QMC")) = 256$ antithetic Sobol draws, log-diagonals in $[-8, 8]$); (2) whitened Hessian-variation PCA $Q_(op("hv"))$ sorted by $s_k = norm(Sigma_(op("VI"))^(1/2) (H(mu_(op("VI")) + frac(1, 2) sigma_k q_k) - H(mu_(op("VI")) - frac(1, 2) sigma_k q_k)) Sigma_(op("VI"))^(1/2))_F$ ($det = +1$); and (3) safeguarded L-BFGS-B over $Q_0 in {Q_(op("hv")), I_d}$ ($N_(op("QMC")) = 512$, $10^(-3)$ penalty on $A, W$, $<= 180$ iters, $10^(12)$ nonfinite penalty), adopting $Psi$ only if validation ESS $> 1.15 times$ or $Delta khat < -0.15$ at $>= 0.9 times$ ESS with zero nonfinite weights. For $d > 150$, Pass 1 extracts delocalized spikes ($lambda_j > 3.5 dot op("median")$, IPR $< 0.25$) to deflate the 64-probe Rademacher HVP diagonal $D_k$, and Pass 2 runs $m = 28$ CGS2 Lanczos steps on $D_k^(-1/2) P D_k^(-1/2)$, keeping $k = 16$ Ritz pairs maximizing $|log mu_j|$.

*Numerical stabilization and setup.* Three safeguards stabilize `jet`: (1) @eq:pou uses a constant primal shift $m = max_j op("logit")_j$ outside `jet` and masks padded slots; (2) $s$ is unclipped in $Phi_k$ ($delta in [0.90, 1.40]$) and arrays pad to $max(16, M)$; (3) forward rays use scaled normalization ($0 -> e_1$), while cross-chart MIS inverts via $s = log(max_i |z_i|) + log norm(z / max_i |z_i|)_2$ (agreement $1.2 times 10^(-13)$ down to $r = 10^(-200)$ at origin; degrades near $10^(-13)$ for $mu_k != 0$). Hessians clamp eigenvalues to $[10^(-3), 10^9]$ (jitter $10^(-12)$); Wall (s) can include initial-seed XLA compilation; $khat$ uses grid-averaged Zhang-Stephens without Stan `loo` shrinkage; SWD uses 4,000 exact draws over 128 projections.
