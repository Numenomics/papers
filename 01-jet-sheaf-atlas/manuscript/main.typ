#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases",
  subtitle: "Exact Importance Sampling via Log-Radius Directional Jets and Cech-Nerve Synchronization",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Fast variational importance sampling methods such as Multi-Path Pathfinder fit local Gaussian densities along optimization paths and reweight draws with a uniform $1/M$ scheme. That approach fails on heavy-tailed targets, high-dimensional thin shells, and separated multimodal mixtures, where finite-sample $1/M$ evidence estimates suffer systematic missing-mass bias. We introduce Jet-Sheaf Atlas, an exact importance sampling engine that needs no normalizing flows and combines three parts. First, a smooth partition of unity subordinate to a Mahalanobis-pruned local chart atlas splits the unnormalized target into localized sheaf sections whose normalizing constants sum identically to the global evidence $Z$. Second, inside each chart, we replace i.i.d. uniform spherical rays with Randomized Quasi-Monte Carlo (RQMC) Owen-scrambled Sobol directions mapped through the inverse-normal CDF, an independent Haar-random orthogonal rotation, and a frozen Angular Central Gaussian (ACG) shape factor aligned to the chart's pilot tangent covariance. Two scalar calls to fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) collapse the sheaf-localized radial density in unconstrained log-radius coordinates $s = log r$ into a closed-form sinh-arcsinh Student-$t$ proposal. Third, Meng-Wong bridge cocycles on the Cech 1-skeleton synchronize chart log-masses through a strictly positive-definite sheaf Laplacian. During Phase 1, pilot-residual ridge-chain chart spawning and holonomy-driven bridge splitting expand coverage along uncovered curved manifolds before freezing the atlas. We prove that the RQMC-ACG log-radius proposal preserves exact normalization, zero adaptive bias, and strict dominance over arbitrary polynomial Euclidean tails; that the sheaf Laplacian stays well-posed across disconnected modes; and that conditioning the $O(N)$ extended-space estimator gives the $O(N M)$ Rao-Blackwellized balance heuristic with strictly lower variance. Across six benchmark geometries in 10 to 100 dimensions, Jet-Sheaf Atlas achieves $93.1\%$ effective sample size (ESS) and $0.003$ absolute $log Z$ error on a 10D correlated Student-$t$ target with $nu = 2.5$ (versus $1.6\%$ for Laplace), $90.2\%$ and $89.8\%$ ESS with $0.005$ to $0.006$ error on 4-mode and 8-mode mixtures (where flat $1/M$ Laplace incurs $1.386$ and $2.079$ error), and $89.7\%$ ESS with $0.006$ error on a 100D ill-conditioned Gaussian in $0.07$ s. It lifts Neal's funnel to $9.4\%$ ESS and Pareto $khat = 0.45$ under MIS ($5.5\%$ ESS and $khat = 0.62$ under PoU), and cuts Rosenbrock PoU $|log Zhat|$ error to $2.69$ and holonomy to $2.21$ while flagging residual 10D curved-ridge obstructions via Pareto $khat$.
  ],
  keywords: (
    "Bayesian inference",
    "importance sampling",
    "Taylor-mode automatic differentiation",
    "cellular sheaves",
    "partition of unity",
    "bridge sampling",
  ),
  bib-path: "/01-jet-sheaf-atlas/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.0pt)

= Introduction

Applied Bayesian workflows often need reliable posterior draws and marginal likelihood estimates in seconds, before committing compute to long Markov chain Monte Carlo (MCMC) runs @li2026amortized. Multi-Path Pathfinder @zhang2022pathfinder paired with Pareto Smoothed Importance Sampling (PSIS) @vehtari2024psis meets this need on near-Gaussian targets by fitting quasi-Newton Gaussian approximations along parallel L-BFGS paths and resampling them with a uniform $1/M$ extended-space augmentation.

Two geometric failures limit Gaussian-mixture importance sampling. First, in high dimensions, posterior probability mass concentrates in a thin radial shell away from the mode @betancourt2017conceptual @vershynin2018high. When the target has polynomial tails (such as Student-$t$ or Cauchy posteriors) or radial skew, an elliptical Gaussian proposal decays too quickly in the tails, causing importance weights to explode and Pareto $khat$ to exceed $0.7$ @vehtari2024psis. Second, combining $M$ local charts via flat $1/M$ weighting ignores chart overlap and relative chart mass. On overlapping charts, flat weighting double-counts shared regions unless the full mixture denominator is evaluated; on separated multimodal targets, each Gaussian chart has negligible probability of hitting distant modes in any finite sample, biasing the finite-sample $1/M$ normalizing-constant estimate downward by $-log M$.

Spherical-radial integration @monahan1997spherical @bauwens2004adaptive @geweke1989bayesian avoids elliptical tail collapse by decoupling directions $u in S^(d-1)$ from a one-dimensional radial coordinate $r > 0$. Classical spherical-radial methods, however, expand around a single global center and evaluate the radial density pointwise. Around a single origin, rays shot through multimodal targets, rings, or curved ridges become multimodal along $r$, breaking unimodal radial proposals.

We resolve both failure modes in a single normalizing-flow-free architecture called Jet-Sheaf Atlas. Given a collection of local charts ${(mu_k, L_k)}_(k=1)^M$ discovered during a planning phase, we construct a smooth partition of unity ${rho_k(theta)}_(k=1)^M$ subordinate to the atlas. Multiplying the unnormalized target $ptilde(theta)$ by $rho_k(theta)$ defines localized sheaf sections $ptilde_k(theta) = rho_k(theta) ptilde(theta)$ whose integrals sum identically to $Z$. Along any ray exiting chart $k$, $log rho_k$ smoothly suppresses distant modes without truncating the domain or breaking differentiability. Inside each chart, we parameterize $RR^d without {mu_k}$ in unconstrained log-radius polar coordinates $s = log r in RR$. Two scalar calls to fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) @bettencourt2019taylor @griewank2008evaluating yield exact radial derivatives $(h_0, h_1, h_2, h_3, h_4)$ at $O(1)$ directional cost, from which a damped Halley update fits a closed-form sinh-arcsinh (SAS) Student-$t$ radial proposal @jones2009sinh.

To allocate rays efficiently across charts and detect geometric failures before final sampling, we form the Cech 1-skeleton of overlapping charts @curry2014sheaves @hansen2019spectral. Using only pilot draws and cheap quadratic partition-of-unity evaluations, we compute pairwise Meng-Wong bridge cocycles @meng1996simulating on chart intersections and solve a strictly positive-definite sheaf Laplacian system for globally consistent chart log-masses. During Phase 1, charts with low pilot ESS ($< 25\%$) or high pilot Pareto $khat > 0.7$ trigger pilot-residual ridge-chain chart spawning, which places new tangent-aligned charts at farthest high-weight pilot residuals along uncovered curved ridges or funnel throats. Triangles with triple-overlap holonomy $h_(op("nerve")) > 3.0$ trigger automatic bridge-chart splitting. On curved charts where isotropic rays waste solid angle, we tilt the frozen directional distribution on $S^(d-1)$ using a shrinkage-regularized Angular Central Gaussian (ACG) law @tyler1987statistical. We generate ray directions via Randomized Quasi-Monte Carlo (RQMC) Owen-scrambled Sobol points rotated by a Haar-uniform random orthogonal matrix per chart @dick2013high @brauchart2015distributing, cutting angular Monte Carlo variance while keeping exact unbiasedness.

This paper makes four contributions:
1. A partition-of-unity sheaf decomposition paired with RQMC spherical Sobol rays, frozen ACG directional tilting, and log-radius fourth-order `jax.experimental.jet` radial collapse into exact SAS-Student-$t$ chart densities, with proofs of exact spherical normalization, unbiasedness under Haar-rotated scrambled Sobol rays, and strict heavy-tail dominance for all polynomial Euclidean tails (Proposition 2, Proposition 4, and Theorem 1).
2. A Cech-nerve overlap synchronization solver via Meng-Wong bridge cocycles and a sheaf Laplacian that stays non-singular on disconnected multimodal targets, paired with Phase 1 ridge-chain chart spawning and holonomy-driven bridge splitting (Proposition 3).
3. Two exact importance weighting schemes under a strict two-phase plan/execute split (Proposition 4): an $O(N)$ extended-space partition-of-unity estimator with zero cross-chart jet evaluations, and its $O(N M)$ Rao-Blackwellized balance-heuristic counterpart with strictly lower variance (Theorem 2).
4. Benchmarks and paired isotropic pseudo-random ablations across six 10D to 100D targets comparing Jet-Sheaf variants against flat $1/M$ multi-path Laplace IS and single-origin radial jet IS, showing RQMC variance reduction, finite-variance MIS on Neal's funnel ($khat = 0.45$), and failure-mode diagnostics on coupled 10D banana ridges.

= Related work

*Multi-path Laplace and variational importance sampling.* Pathfinder @zhang2022pathfinder extracts quasi-Newton normal approximations along L-BFGS paths and combines parallel runs via $1/M$ importance resampling with PSIS @vehtari2024psis. Multi-modal Laplace mixtures @egea2026multimodal establish $O(n^(-1/2))$ Hellinger bounds for weighted Gaussian mixtures at local modes, and wrapped Gaussian manifold approximations @hartmann2026beyond push tangent-space Gaussians forward through closed-form contrast maps. All of these retain quadratic or Gaussian local radial tails and omit radial Taylor-mode collapse and Cech-nerve overlap synchronization.

*Spherical-radial integration and directional importance sampling.* Monahan and Genz @monahan1997spherical introduced spherical-radial quadrature around a modal center in $(r, u) in RR_+ times S^(d-1)$. Geweke @geweke1989bayesian proposed split-$t$ directional importance sampling, and Bauwens et al. @bauwens2004adaptive developed adaptive radial-based direction sampling via one-dimensional radial CDF inversion. Bilodeau et al. @bilodeau2024stochastic analyzed stochastic convergence rates of adaptive Bayesian quadrature. These methods expand around a single origin and evaluate the radial density pointwise; they do not use local charts or Taylor-mode automatic differentiation.

*Multiple importance sampling and bridge estimators.* Veach and Guibas @veach1995optimally proved near-optimality of the balance heuristic for combining heterogeneous proposals, extended by defensive mixtures @owen2000safe, adaptive MIS @cornuet2012adaptive @martino2017layered @bugallo2017adaptive, and generalized MIS variance rankings @elvira2019generalized. Meng and Wong @meng1996simulating derived the asymptotically optimal bridge sampling estimator for normalizing-constant ratios, generalized to $K$ overlapping states by MBAR @shirts2008statistically and implemented in `bridgesampling` @gronau2020bridgesampling. Jet-Sheaf Atlas uses Meng-Wong bridges on chart overlaps strictly during planning to build a sheaf Laplacian system, then freezes the atlas so Phase 2 importance weights stay strictly unbiased.

*Taylor-mode automatic differentiation and cellular sheaves.* Univariate Taylor arithmetic propagates $K$-th order directional derivatives in $O(K^2)$ operations without forming $d times d$ Hessians @griewank2008evaluating. Bettencourt et al. @bettencourt2019taylor implemented Taylor-mode AD in JAX (`jax.experimental.jet`), with recent graph-collapsing extensions @dangel2025collapsing and scientific applications in molecular Hamiltonians @yachmenev2025vibrojet. Cellular sheaves and sheaf Laplacians @curry2014sheaves @hansen2019spectral, alongside spectral synchronization and connection Laplacians @singer2011angular @bandeira2013cheeger, formalize global consistency across local overlaps and cycle-based obstruction diagnostics. Jet-Sheaf Atlas combines both tools for exact Bayesian importance sampling.

= Mathematical formulation

Let $ptilde(theta) = exp(ell(theta))$ denote an unnormalized target density on $RR^d$ with unknown normalizing constant $Z = integral_(RR^d) ptilde(theta) d theta$. Assume a planning stage produces $M$ local charts ${(mu_k, L_k)}_(k=1)^M$, where $mu_k in RR^d$ is the chart origin and $Sigma_k = L_k L_k^T succ 0$ is a positive-definite local covariance metric with lower-triangular Cholesky factor $L_k$.

== Smooth partition-of-unity sheaf decomposition

We define a smooth partition of unity ${rho_k(theta)}_(k=1)^M$ subordinate to the atlas with overlap temperature $beta > 0$ (default $beta = 2.0$):
$ rho_k(theta) = frac(exp(-frac(1, 2 beta) norm(L_k^(-1)(theta - mu_k))_2^2 - log |det L_k|), sum_(j=1)^M exp(-frac(1, 2 beta) norm(L_j^(-1)(theta - mu_j))_2^2 - log |det L_j|)). $ <eq:pou>

By construction, $rho_k(theta) > 0$ and $sum_(k=1)^M rho_k(theta) equiv 1$ for every $theta in RR^d$. Multiplying $ptilde$ by $rho_k$ decomposes the global target into $M$ localized sheaf-section densities $ptilde_k(theta) := rho_k(theta) ptilde(theta)$ with chart-local normalizing constants
$ Z_k^(op("PoU")) := integral_(RR^d) rho_k(theta) ptilde(theta) d theta. $ <eq:zk>

#proposition(title: "Exact PoU decomposition and extended-space unbiasedness")[
  For any atlas ${(mu_k, L_k)}_(k=1)^M$, any strictly positive allocation probabilities $tilde(pi)_1, dots, tilde(pi)_M > 0$ with $sum_(k=1)^M tilde(pi)_k = 1$, and any normalized chart proposal densities $q_k(theta)$ with full support on $RR^d$, the sheaf-section normalizing constants satisfy $sum_(k=1)^M Z_k^(op("PoU")) = Z$. Under the joint proposal $Q(k, theta) = tilde(pi)_k q_k(theta)$ on ${1, dots, M} times RR^d$, the extended-space weight
  $ w_(op("PoU"))(k, theta) = frac(rho_k(theta) ptilde(theta), tilde(pi)_k q_k(theta)) $
  satisfies $EE_Q[w_(op("PoU"))(k, theta) f(theta)] = integral_(RR^d) ptilde(theta) f(theta) d theta$ for every integrable test function $f$, and in particular $EE_Q[w_(op("PoU"))(k, theta)] = Z$.
]
#proof[
  Since $rho_k(theta) >= 0$ and $sum_(k=1)^M rho_k(theta) = 1$ pointwise, Tonelli's theorem gives
  $ sum_(k=1)^M Z_k^(op("PoU")) = sum_(k=1)^M integral_(RR^d) rho_k(theta) ptilde(theta) d theta = integral_(RR^d) (sum_(k=1)^M rho_k(theta)) ptilde(theta) d theta = Z. $
  For any integrable $f$, expanding the expectation over $Q(k, theta) = tilde(pi)_k q_k(theta)$ cancels $tilde(pi)_k q_k(theta)$:
  $ EE_Q[w_(op("PoU"))(k, theta) f(theta)] = sum_(k=1)^M tilde(pi)_k integral_(RR^d) q_k(theta) frac(rho_k(theta) ptilde(theta), tilde(pi)_k q_k(theta)) f(theta) d theta = integral_(RR^d) (sum_(k=1)^M rho_k(theta)) ptilde(theta) f(theta) d theta = integral_(RR^d) ptilde(theta) f(theta) d theta. $
  Setting $f equiv 1$ gives $EE_Q[w_(op("PoU"))(k, theta)] = Z$.
]

Equation @eq:pou achieves two goals simultaneously. First, because $sum_k rho_k equiv 1$, overlapping charts never double-count target mass. Second, along any ray originating at $mu_k$, $log rho_k(theta)$ decays quadratically once the ray enters the basin of another chart $j != k$, smoothly suppressing distant modes so the chart-local radial density stays unimodal without truncating $RR^d$.

== Log-radius polar coordinates, RQMC-ACG rays, and fourth-order jet collapse

Inside chart $k$, we parameterize $RR^d without {mu_k}$ using a unit direction $u in S^(d-1)$ and an unconstrained log-radius $s = log r in (-infinity, +infinity)$:
$ theta = Phi_k(s, u) = mu_k + e^s L_k u, quad d theta = |det L_k| e^(d s) d s d sigma(u), $ <eq:polar>
where $d sigma(u)$ is the surface-area measure on $S^(d-1)$ with total area $Omega_d = 2 pi^(d/2) / Gamma(d/2)$.

To concentrate rays along curved tangent subspaces and reduce angular Monte Carlo variance from $O(R^(-1/2))$ toward $O(R^(-1))$ without sacrificing exactness, we combine Randomized Quasi-Monte Carlo (RQMC) spherical Sobol directions @dick2013high @brauchart2015distributing with a frozen Angular Central Gaussian (ACG) distribution @tyler1987statistical parameterized by a symmetric positive-definite shape matrix $Lambda_k = A_k A_k^T succ 0$ (with lower-triangular Cholesky factor $A_k$). For each chart $k$ allocated $R_k$ rays, we draw $R_k$ Owen-scrambled Sobol points $v_(k,1), dots, v_(k,R_k) in (0, 1)^d$, map them through the inverse-normal CDF $z'_(k,r) = Phi^(-1)(v_(k,r))$, apply an independent Haar-uniform random orthogonal rotation $Q_k in O(d)$ (obtained via QR factorization of an i.i.d. standard normal matrix with positive $R$-diagonal correction) to form $z_(k,r) = Q_k z'_(k,r)$, and project through $A_k$:
$ u_(k,r) = frac(A_k z_(k,r), norm(A_k z_(k,r))_2), quad z_(k,r) = Q_k Phi^(-1)(v_(k,r)) tilde.op_(op("marg")) cal(N)(0, I_d). $ <eq:acg_sample>
Because each Owen-scrambled Sobol coordinate is marginally $op("Uniform")(0, 1)$ and $cal(N)(0, I_d)$ is rotationally invariant under $Q_k in O(d)$, every individual ray $u_(k,r)$ has the exact marginal ACG log-density with respect to $d sigma(u)$:
$ log q_(k,op("ang"))(u) = -log Omega_d - frac(1, 2) log |det Lambda_k| - frac(d, 2) log(u^T Lambda_k^(-1) u) = -log Omega_d - log |det A_k| - frac(d, 2) log norm(A_k^(-1) u)_2^2. $ <eq:acg_density>
Setting $Lambda_k = I_d$ recovers the uniform distribution $q_(k,op("ang"))(u) = Omega_d^(-1)$ on $S^(d-1)$. During Phase 1, for any chart whose isotropic pilot ESS ratio falls below $65\%$, we align $Lambda_k$ to the weighted pilot whitened directional scatter $S_k = d sum_(n=1)^(N_0) w_(k,n) u_(k,n) u_(k,n)^T$ with empirical-Bayes shrinkage $lambda_k = op("clip")(max(0.25, d/(d + op("ESS")_k)), 0.25, 0.85)$ toward $I_d$, applying damped Tyler fixed-point refinement only when $op("ESS")_k >= 2 d$ and bounding eigenvalues to $[0.25, 4.0]$ for guaranteed full support on $S^(d-1)$.

#proposition(title: "Exact ACG normalization and Jacobian on S^(d-1)")[
  For any symmetric positive-definite matrix $Lambda_k = A_k A_k^T succ 0$ on $RR^d$, the projected Gaussian direction $u = A_k z / norm(A_k z)_2$ ($z tilde.op cal(N)(0, I_d)$) has exact normalized probability density $q_(k,op("ang"))(u) = Omega_d^(-1) |det Lambda_k|^(-1/2) (u^T Lambda_k^(-1) u)^(-d/2)$ with respect to $d sigma(u)$, satisfying $integral_(S^(d-1)) q_(k,op("ang"))(u) d sigma(u) = 1$ and strictly positive uniform bounds $0 < c_(min) <= q_(k,op("ang"))(u) <= c_(max) < infinity$ on $S^(d-1)$.
]
#proof[
  Let $x = A_k z tilde.op cal(N)(0, Lambda_k)$ with density $(2 pi)^(-d/2) |det Lambda_k|^(-1/2) exp(-frac(1, 2) x^T Lambda_k^(-1) x)$. Passing to polar coordinates $x = r u$ ($r > 0$, $u in S^(d-1)$, $d x = r^(d-1) d r d sigma(u)$) and integrating out $r$ via the substitution $t = frac(1, 2) r^2 (u^T Lambda_k^(-1) u)$ yields
  $ q_(k,op("ang"))(u) = (2 pi)^(-d/2) |det Lambda_k|^(-1/2) frac(2^(d/2 - 1), (u^T Lambda_k^(-1) u)^(d/2)) integral_0^infinity t^(d/2 - 1) e^(-t) d t = frac(Gamma(d/2), 2 pi^(d/2)) |det Lambda_k|^(-1/2) (u^T Lambda_k^(-1) u)^(-d/2). $
  Since $Omega_d = 2 pi^(d/2) / Gamma(d/2)$, this equals @eq:acg_density identically and integrates to $1$ over $S^(d-1)$ by Fubini's theorem. Because $0 < lambda_(min)(Lambda_k) <= (u^T Lambda_k^(-1) u)^(-1) <= lambda_(max)(Lambda_k) < infinity$ for all $u in S^(d-1)$, $q_(k,op("ang"))(u)$ is strictly positive and uniformly bounded above and below.
]

Along a fixed ray $u in S^(d-1)$, folding the polar volume factor $e^(d s)$ into the sheaf-localized log-density yields the exact one-dimensional radial log-target:
$ h_(k,u)(s) := ell(mu_k + e^s L_k u) + log rho_k(mu_k + e^s L_k u) + d dot s. $ <eq:hku>

Starting from the whitened thin-shell radius $s_0 = frac(1, 2)log d$, we evaluate two scalar calls to fourth-order Taylor-mode AD (`jax.experimental.jet`) on $s |-> h_(k,u)(s)$. Each call returns exact derivatives $(h_0, h_1, h_2, h_3, h_4)$ in a single forward pass at cost independent of $d$ @griewank2008evaluating @bettencourt2019taylor. We locate the ray-specific shell peak $s^*(u)$ with two damped Halley updates:
$ Delta_(op("Halley")) = -frac(2 h_1 h_2, 2 h_2^2 - h_1 h_3), $ <eq:halley>
falling back to clipped gradient ascent when local curvature is non-concave ($h_2 >= -kappa_(min)$ or $2 h_2^2 - h_1 h_3 <= 0$). From the curvature $kappa_2 = max(-h_2^*, kappa_(min))$ and standardized third and fourth derivatives $gamma_3 = h_3^* / kappa_2^(3/2)$ and $gamma_4 = h_4^* / kappa_2^2$, we construct a sinh-arcsinh (SAS) Student-$t$ radial proposal $q_(k,op("rad"))(s | u)$ @jones2009sinh pushed forward from $xi tilde.op t_eta(0, 1)$ ($eta = 5$):
$ s = s_(op("loc")) + tau sinh(frac(arcsinh(xi) + epsilon, delta)), quad xi = sinh(delta arcsinh(frac(s - s_(op("loc")), tau)) - epsilon), $ <eq:sas>
with deterministic parameters
$ delta = clip(1.0 - 0.12 gamma_4, 0.90, 1.40), quad epsilon = clip(gamma_3 / 3.0, -0.90, 0.90), $
$ tau = beta_(op("infl")) sqrt(frac(1 + delta^2 / eta, kappa_2)), quad s_(op("loc")) = s^* - tau sinh(epsilon / delta). $ <eq:sas_params>
Matching the second derivative of $log q_(k,op("rad"))(s | u)$ at $xi = 0$ (where $s = s^*$) matches the exact local curvature $-kappa_2$ up to the safety inflation factor $beta_(op("infl")) = 1.08$. Letting $y = (s - s_(op("loc")))/tau$, the change-of-variables Jacobian $|partial xi / partial s| = (delta/tau)sqrt((1+xi^2)/(1+y^2))$ combined with @eq:acg_density yields the exact normalized radial log-density and Euclidean chart log-density:
$ log q_(k,op("rad"))(s | u) = log t_eta(xi) + log delta - log tau + frac(1, 2) log(1 + xi^2) - frac(1, 2) log(1 + y^2), $ <eq:logq_rad>
$ log q_k(theta) = log q_(k,op("rad"))(s_k | u_k) + log q_(k,op("ang"))(u_k) - log |det L_k| - d dot s_k. $ <eq:logq_chart>
Because $(s_(op("loc")), tau, epsilon, delta)$ is a deterministic function of $(k, u)$ with $tau, delta, eta > 0$ and $Lambda_k succ 0$ is frozen in Phase 1, $integral_(RR^d) q_k(theta) d theta = integral_(S^(d-1)) q_(k,op("ang"))(u) (integral_(-infinity)^infinity q_(k,op("rad"))(s | u) d s) d sigma(u) = 1$ identically on $RR^d$ regardless of target non-Gaussianity or Taylor truncation error. Because $q_(k,op("ang"))(u)$ is independent of $s$ and uniformly bounded below by $c_(min) > 0$, Theorem 1 holds verbatim under ACG angular tilting.

#theorem(title: "Heavy-tail dominance in log-radius coordinates")[
  Suppose the unnormalized target satisfies $ptilde(theta) <= C_1 (1 + norm(theta)_2)^(-(nu + d))$ for some constants $C_1 > 0$ and $nu > 0$ (covering all multivariate Student-$t$ and Cauchy posteriors with $nu >= 1$). Then along every chart $k$ and unit direction $u in S^(d-1)$, the log-radius target satisfies $exp(h_(k,u)(s)) = O(e^(-nu s))$ as $s -> +infinity$ and $exp(h_(k,u)(s)) = O(e^(d s))$ as $s -> -infinity$. Consequently, the SAS-Student-$t$ proposal $q_(k,op("rad"))(s | u)$ with parameters $eta > 0$ and $delta > 0$ satisfies
  $ sup_(s in RR) frac(exp(h_(k,u)(s)), q_(k,op("rad"))(s | u)) < infinity, $
  so the importance ratio along every ray is uniformly bounded and has finite variance.
]
#proof[
  Because $rho_k(theta) <= 1$ everywhere, $exp(h_(k,u)(s)) <= ptilde(mu_k + e^s L_k u) e^(d s)$. Let $c_u = norm(L_k u)_2 > 0$. As $s -> +infinity$, $norm(mu_k + e^s L_k u)_2 >= c_u e^s - norm(mu_k)_2 >= frac(1, 2) c_u e^s$ for $s$ sufficiently large, so
  $ exp(h_(k,u)(s)) <= C_1 (frac(1, 2) c_u e^s)^(-(nu + d)) e^(d s) = C_2 e^(-nu s). $
  As $s -> -infinity$, $mu_k + e^s L_k u -> mu_k$ and $ptilde$ is bounded above by $C_1$, so $exp(h_(k,u)(s)) <= C_1 e^(d s)$.

  Now examine the tails of $q_(k,op("rad"))(s | u)$ in @eq:logq_rad. As $|s| -> infinity$, $|y| = |s - s_(op("loc"))|/tau tilde.op |s|/tau$, and $arcsinh(y) = op("sign")(y)(log(2|y|) + o(1))$. Substituting into @eq:sas gives
  $ |xi| = sinh(delta |arcsinh(y)| plus.minus epsilon) asymp C_3 |y|^delta. $
  Since $t_eta(xi) asymp |xi|^(-(eta+1))$ and $sqrt(1+xi^2)/sqrt(1+y^2) asymp |xi|/|y|$, we obtain
  $ q_(k,op("rad"))(s | u) asymp |xi|^(-eta) |y|^(-1) asymp |s|^(-(eta delta + 1)) quad "as" |s| -> infinity. $
  Thus $q_(k,op("rad"))(s | u)$ decays algebraically in $|s|$, whereas $exp(h_(k,u)(s))$ decays exponentially in both directions ($e^(-nu s)$ as $s -> +infinity$ and $e^(d s)$ as $s -> -infinity$). Because $e^(-nu s) |s|^(eta delta+1) -> 0$ as $s -> +infinity$ and $e^(d s) |s|^(eta delta+1) -> 0$ as $s -> -infinity$, and both densities are continuous and strictly positive on compact intervals, the ratio $exp(h_(k,u)(s)) / q_(k,op("rad"))(s | u)$ is uniformly bounded on $RR$.
]

Working in $s = log r$ removes the $r = 0$ boundary (requiring no truncation constants) and converts heavy polynomial tails in $RR^d$ into exponential tails in $s$, where a simple Student-$t$ law dominates every polynomial target tail.

== Cech-nerve overlap synchronization and holonomy diagnostic

Allocating Phase 2 rays in proportion to chart mass ($pi_k prop Z_k^(op("PoU"))$) minimizes extended-space variance. During Phase 1, we draw $N_0$ pilot radial draws per chart using the planning random seed $omega_(op("plan"))$, yielding unary log-mass estimates $hat(z)_k = log hat(Z)_k^(op("unary"))$ with delta-method variance $v_k = max(1/op("ESS")_k - 1/N_0, 10^(-4))$.

We build the Cech 1-skeleton $cal(G) = (V, E)$ by connecting chart pairs $(i, j)$ whose Mahalanobis separation satisfies $(mu_i - mu_j)^T (Sigma_i + Sigma_j)^(-1)(mu_i - mu_j) <= tau_(op("ov"))^2$ ($tau_(op("ov")) = 3.5$). Let $p_k(theta) = rho_k(theta) ptilde(theta)/Z_k^(op("PoU"))$ be the normalized target on chart $k$. For any positive bridge function $alpha_(i j)(theta)$ supported on the overlap, we obtain pairwise log-mass ratios $Delta_(i j) = log Z_j^(op("PoU")) - log Z_i^(op("PoU"))$ using the Meng-Wong optimal bridge weight $alpha_(i j)(theta) = (hat(Z)_i^(op("unary")) rho_j(theta) + hat(Z)_j^(op("unary")) rho_i(theta))^(-1)$ @meng1996simulating. Evaluating $rho_j(theta_(i,n))$ requires zero additional target log-density calls because $rho_j$ is a closed-form quadratic softmax.

Let $B in RR^(|E| times M)$ be the directed incidence matrix with $(B z)_e = z_j - z_i$ for edge $e = (i, j)$, $D_u = diag(1/v_k)$, and $W_E = diag(1/v_(i j))$. We solve the linear system
$ (D_u + B^T W_E B) z^* = D_u hat(z) + B^T W_E hat(Delta) $ <eq:sheaf_lap>
for the synchronized chart log-masses $z^*$, and freeze defensive allocation probabilities $pi_k = (1 - epsilon_(op("def")))softmax(z^*)_k + epsilon_(op("def"))/M$ ($epsilon_(op("def")) = 0.05$). Around every triangle (2-simplex) $(i, j, k) in cal(T)$ in the Cech nerve, we compute the normalized triple-overlap holonomy residual
$ h_(op("nerve")) = max_((i,j,k) in cal(T)) frac(|hat(Delta)_(i j) + hat(Delta)_(j k) + hat(Delta)_(k i)|, sqrt(v_(i j) + v_(j k) + v_(k i))). $ <eq:holonomy>

#proposition(title: "Overlap cocycle identity and sheaf Laplacian well-posedness")[
  Let $p_k(theta) = rho_k(theta) ptilde(theta)/Z_k^(op("PoU"))$. For every positive bridge $alpha_(i j)$ with finite nonzero overlap integral,
  $ Delta_(i j) := log Z_j^(op("PoU")) - log Z_i^(op("PoU")) = log frac(EE_(p_i)[alpha_(i j)(theta) rho_j(theta)], EE_(p_j)[alpha_(i j)(theta) rho_i(theta)]). $
  The exact cocycles satisfy $Delta_(i j) + Delta_(j k) + Delta_(k i) = 0$ on every triangle $(i, j, k) in cal(T)$, and the system matrix $A = D_u + B^T W_E B$ in @eq:sheaf_lap is strictly positive definite for every Cech graph $cal(G)$, including graphs with disconnected components or zero edges.
]
#proof[
  Expanding the numerator expectation gives
  $ EE_(p_i)[alpha_(i j)(theta) rho_j(theta)] = frac(1, Z_i^(op("PoU"))) integral_(RR^d) alpha_(i j)(theta) rho_i(theta) rho_j(theta) ptilde(theta) d theta = frac(Z_j^(op("PoU")), Z_i^(op("PoU"))) EE_(p_j)[alpha_(i j)(theta) rho_i(theta)]. $
  Dividing by $EE_(p_j)[alpha_(i j) rho_i]$ and taking logarithms establishes the cocycle identity. Summing around any triangle $(i, j, k)$ telescopes identically:
  $ Delta_(i j) + Delta_(j k) + Delta_(k i) = (log Z_j^(op("PoU")) - log Z_i^(op("PoU"))) + (log Z_k^(op("PoU")) - log Z_j^(op("PoU"))) + (log Z_i^(op("PoU")) - log Z_k^(op("PoU"))) = 0. $
  Finally, for any nonzero vector $x in RR^M$,
  $ x^T (D_u + B^T W_E B) x = sum_(k=1)^M frac(x_k^2, v_k) + sum_(e=(i,j) in E) frac((x_j - x_i)^2, v_(i j)) >= (min_k v_k^(-1)) norm(x)_2^2 > 0, $
  because $v_k > 0$ and $v_(i j) > 0$. Hence $A succ 0$ is strictly positive definite and uniquely invertible regardless of whether $cal(G)$ is connected.
]

In cellular sheaf terminology @curry2014sheaves @hansen2019spectral, $B^T W_E B$ is the weighted 0-Laplacian of the scalar sheaf of log-normalizing constants over the Cech nerve, and $h_(op("nerve"))$ measures cocycle obstruction (first cohomology discrepancy) on 2-simplices. When overlapping charts miss a ridge or suffer weight degeneracy, their bridge estimates violate cycle closure and $h_(op("nerve"))$ spikes without requiring ground-truth samples.

*Pilot-residual ridge-chain chart spawning (Phase 1 only).* Stage 0 multi-start optimization can collapse onto a single global MAP on curved ridges or narrow funnel throats, leaving outer high-density regions uncovered. Inside Phase 1 ($omega_(op("plan"))$ only), we evaluate each chart's pilot ESS ratio and Zhang-Stephens Pareto $khat_k$. Whenever any chart has pilot ESS $< 25\%$ or pilot $khat_k > 0.7$, we pool the highest-importance-weight pilot residual draws across failing charts and greedily select up to two well-separated origins per round via whitened farthest-point selection (requiring minimum whitened distance $>= 1.25$ and symmetric Mahalanobis separation $>= 0.75$ from all existing and newly placed anchors). At each spawned origin $mu_(op("new"))$, we fit a tangent-aligned Cholesky factor $L_(op("new"))$ by blending the exact local inverse-negative-Hessian with local pilot-weighted covariance, re-run pilot rays, and re-synchronize the Cech nerve. We keep a spawn batch if it improves median pilot $khat$, lifts mean pilot ESS, or captures $>= 5\%$ synchronized posterior mass without degrading $khat$, for up to two chaining rounds (capped at $M <= 12$). On well-covered targets where pilot ESS exceeds $85\%$, spawning never triggers.

*Holonomy-driven automatic chart splitting (Phase 1 only).* After ridge-chain spawning, if $h_(op("nerve")) > 3.0$ (or a pairwise edge discrepancy $|hat(Delta)_(i j) - (hat(z)_j - hat(z)_i)| / sqrt(v_(i j) + v_i + v_j) > 3.0$), we identify the offending overlap pair $(i^*, j^*)$ from the highest-holonomy triangle (or highest-discrepancy edge) and score all pilot draws from charts $i^*$ and $j^*$ by $log w_(i^*,n) + log rho_(j^*)(theta_(i^*,n))$ (and symmetrically for $j^*$). We insert a bridge chart at the highest-scoring pilot point $mu_(op("new"))$ at symmetric Mahalanobis distance $>= 0.75$ from existing charts, fit its local Cholesky metric $L_(op("new"))$, and re-synchronize the Cech nerve using a fresh subkey of $omega_(op("plan"))$. We keep the bridge chart if it lowers $h_(op("nerve"))$ (or pairwise overlap discrepancy), for up to two rounds before freezing $cal(A)$. Because all spawning, splitting, metric refitting, ACG estimation, and re-synchronization use only $omega_(op("plan"))$, Phase 2 stays strictly unbiased.

== Extended-space PoU vs. Rao-Blackwellized balance heuristic

Given the frozen atlas $cal(A)$, Phase 2 allocates $R_k >= 1$ stratified rays to chart $k$ via exact-sum largest-remainder rounding ($sum_(k=1)^M R_k = R_(op("tot"))$) with actual allocation $tilde(pi)_k = R_k / R_(op("tot"))$. Along each ray $u_(k,r) tilde.op op("ACG")(Lambda_k)$, we draw $G = 2 n_(op("pairs"))$ antithetic Student-$t$ radial points $(xi, -xi)$ and push them forward via @eq:sas to obtain $theta_(k,r,g) = Phi_k(s_(k,r,g), u_(k,r))$.

We support two exact weighting schemes:
1. *Fast $O(N)$ extended-space PoU weighting:* Each draw evaluates $q_k(theta)$ only for the generating chart $k$ (already computed during sampling), emitting $w_(op("PoU"))(k, theta) = rho_k(theta) ptilde(theta) / (tilde(pi)_k q_k(theta))$ at $O(1)$ per-draw jet cost.
2. *Rao-Blackwellized $O(N M)$ balance heuristic (MIS):* Conditioning $w_(op("PoU"))(k, theta)$ on the Euclidean draw $theta$ integrates out the chart index $k$ analytically, yielding the Veach-Guibas balance heuristic @veach1995optimally @elvira2019generalized:
$ w_(op("MIS"))(theta) := EE_Q[w_(op("PoU"))(k, theta) | theta] = sum_(k=1)^M frac(tilde(pi)_k q_k(theta), sum_(j=1)^M tilde(pi)_j q_j(theta)) dot frac(rho_k(theta) ptilde(theta), tilde(pi)_k q_k(theta)) = frac(ptilde(theta), sum_(j=1)^M tilde(pi)_j q_j(theta)). $ <eq:wmis>

#theorem(title: "Strict variance reduction of Rao-Blackwellized balance heuristic")[
  For any integrable test function $f$ with finite second moment under $Q$,
  $ Var_Q(w_(op("MIS"))(theta) f(theta)) <= Var_Q(w_(op("PoU"))(k, theta) f(theta)), $
  with equality if and only if $w_(op("PoU"))(k, theta) f(theta)$ is almost surely independent of $k$ given $theta$.
]
#proof[
  Let $Y = w_(op("PoU"))(k, theta) f(theta)$. Since $EE_Q[Y | theta] = w_(op("MIS"))(theta) f(theta)$ by @eq:wmis, the law of total variance gives
  $ Var_Q(Y) = Var_Q(EE_Q[Y | theta]) + EE_Q[Var_Q(Y | theta)] = Var_Q(w_(op("MIS"))(theta) f(theta)) + EE_Q[Var_Q(Y | theta)]. $
  Because $Var_Q(Y | theta) >= 0$ almost surely, the inequality holds, and equality holds if and only if $Var_Q(Y | theta) = 0$ almost surely.
]

#proposition(title: "Zero adaptive bias under two-phase plan/execute splitting")[
  Suppose the frozen atlas $cal(A)$ is constructed strictly from the planning random key $omega_(op("plan"))$, and Phase 2 draws ${(theta_n, k_n)}_(n=1)^N$ and computes $Zhat = frac(1, N)sum_(n=1)^N w_n$ (using either $w_(op("PoU"))$ or $w_(op("MIS"))$) strictly from an independent execution random key $omega_(op("exec"))$, discarding all Phase 1 target evaluations from $Zhat$. Then $EE[Zhat | cal(A)] = Z$ almost surely and $EE[Zhat] = Z$ for every finite sample size $N$.
]
#proof[
  Conditional on $cal(A)$ (including any Phase 1 ridge-chain spawned charts, holonomy-inserted bridge charts, and frozen ACG matrices $Lambda_k = A_k A_k^T succ 0$), every chart proposal $q_k$ is a fixed normalized density on $RR^d$ by Proposition 2, and the stratified allocation $tilde(pi)_k = R_k / R_(op("tot"))$ satisfies $tilde(pi)_k > 0$ for all $k$. For each chart $k$, each Owen-scrambled Sobol point $v_(k,r)$ is marginally $op("Uniform")((0, 1)^d)$, so $z_(k,r) = Q_k Phi^(-1)(v_(k,r)) tilde.op_(op("marg")) cal(N)(0, I_d)$ under the independent Haar-random orthogonal rotation $Q_k in O(d)$, giving every ray $u_(k,r) = A_k z_(k,r) / norm(A_k z_(k,r))_2$ the exact marginal density $op("ACG")(Lambda_k)$. Conditional on $u_(k,r)$, antithetic pairs $(xi, -xi)$ each have exact marginal distribution $t_eta(0, 1)$, so every marginal draw $theta_(k,r,g)$ has exact density $q_k$. By linearity of expectation (which requires only exact marginals, not independence across rays) and Proposition 1 (and @eq:wmis for $w_(op("MIS"))$),
  $ EE[Zhat | cal(A)] = frac(1, R_(op("tot")) G) sum_(k=1)^M sum_(r=1)^(R_k) sum_(g=1)^G EE[w_(k,r,g) | cal(A)] = sum_(k=1)^M tilde(pi)_k integral_(RR^d) q_k(theta) w(k, theta) d theta = Z. $
  Taking expectation over $omega_(op("plan"))$ yields $EE[Zhat] = EE[EE[Zhat | cal(A)]] = Z$ by the tower property.
]

= Algorithm and implementation

Algorithm 1 summarizes the complete two-phase Jet-Sheaf Atlas procedure.

#algorithm(title: "Two-Phase Jet-Sheaf Atlas")[
  *Inputs:* Target log-density $ell(theta)$, dimension $d$, independent random keys $omega_(op("plan"))$ and $omega_(op("exec"))$, pilot rays $R_0$, execution rays $R_(op("tot"))$, radial pairs $n_(op("pairs"))$, weighting mode (`PoU` or `MIS`).
  + *Stage 0 (Mahalanobis-pruned chart discovery, $omega_(op("plan"))$ only):* Run multi-start L-BFGS-B from diverse initializations, compute regularized inverse-negative-Hessian Cholesky factors ${L_k}$, and greedily merge redundant scouts within symmetric Mahalanobis distance $< 1.5$. If a single mode remains ($d <= 30$), run a heavy-tailed $t_(1.5)$ defensive probe (mixing a broad origin component if the mode hits the box boundary) and seed overlapping tangent charts via importance-weighted $k$-means++ when probe ESS $< 12\%$, mean shift $> 1.5$, or boundary divergence occurs.
  + *Stage 1 (Pilot jets, ridge-chain spawning, holonomy splitting, ACG tilting, and Cech sync, $omega_(op("plan"))$ only):* Draw $R_0$ pilot rays per chart via two fourth-order `jax.experimental.jet` Halley steps on @eq:hku, evaluate $log rho_j$ (zero extra $ell$ calls), compute overflow-safe Meng-Wong bridge cocycles $hat(Delta)_(i j)$, solve @eq:sheaf_lap for $z^*$, and compute $h_(op("nerve"))$ via @eq:holonomy. Whenever any chart has pilot ESS $< 25\%$ or pilot $khat_k > 0.7$, spawn up to 2 farthest-point high-weight residual charts per round (up to 2 rounds, $M <= 12$) with tangent-aligned Cholesky factors and re-synchronize. If $h_(op("nerve")) > 3.0$ (or edge discrepancy $> 3.0$), insert a bridge chart at the highest-weight pilot point inside the offending overlap, refit $L_(op("new"))$, and re-synchronize (retaining splits that reduce holonomy, up to 2 rounds). Fit shrinkage-regularized ACG shape factors $A_k$ on charts with pilot ESS $< 65\%$, re-synchronize if tilted, and freeze $cal(A)$ with $pi_k = (1 - epsilon_(op("def")))softmax(z^*)_k + epsilon_(op("def"))/M$.
  + *Stage 2 (Frozen RQMC execution, $omega_(op("exec"))$ only):* Allocate $R_k >= 1$ rays per chart ($sum_k R_k = R_(op("tot"))$). Generate per-chart Owen-scrambled Sobol normals rotated by an independent Haar-random orthogonal matrix $Q_k in O(d)$, project through $A_k$ to obtain RQMC-ACG rays $u_(k,r)$, and draw antithetic radial points in a single vectorized `jax.vmap` batch. Compute exact weights $w_(op("PoU"))$ (or $w_(op("MIS"))$ via padded batched cross-chart chart-density evaluation). Return draws, normalized log-weights, $log Zhat$, and diagnostics.
]

Two implementation details preserve exactness and throughput. First, `jax.scipy.special.logsumexp` uses a custom JVP rule that cannot be traced by `jax.experimental.jet`; we stabilize @eq:pou inside each jet call using a constant primal shift $m = max_j op("logit")_j$ evaluated outside `jet`, which preserves exact Taylor derivatives to all orders. Second, we keep the log-radius $s$ unclipped when mapping $Phi_k(s, u) = mu_k + e^s L_k u$, bound $delta in [0.90, 1.40]$, and pad chart arrays to a fixed compile-time width with a zero mask during batched ray sampling. This keeps the Jacobians exact everywhere and avoids XLA recompilation across chart counts.

= Experiments

We evaluate Jet-Sheaf Atlas across six analytical benchmark targets, each with known normalizing constant $log Z = 0$ and an exact analytical reference sampler:
1. `student_t_10d`: 10D correlated Student-$t$ ($nu = 2.5$, AR(1) covariance with $rho = 0.5$), testing heavy polynomial tails.
2. `gmm_4mode_10d`: 10D asymmetric 4-mode Gaussian mixture (weights $0.15, 0.25, 0.35, 0.25$, $sigma = 0.6$), testing multimodal coverage and relative mode weights.
3. `gmm_8mode_20d`: 20D asymmetric 8-mode Gaussian mixture ($sigma = 0.6$), testing higher-dimensional multimodality.
4. `ill_cond_gaussian_100d`: 100D rotated Gaussian with condition number $10^4$, testing high-dimensional thin-shell scaling.
5. `rosenbrock_10d`: 10D curved banana ridge ($b = 25$), stress-testing non-star-shaped local geometry.
6. `neals_funnel_10d`: 10D hierarchical funnel, stress-testing multiscale throat curvature.

We compare five exact-IS methods across 5 independent random seeds (`0..4`) at a matched Phase 2 budget of $N = 1,024$ exact draws ($R_(op("tot")) = 256$ rays, $n_(op("pairs")) = 2$, $R_0 = 32$ pilot rays) in `float64` on CPU:
- *Jet-Sheaf (PoU):* Full algorithm with Mahalanobis scout merging, pilot-residual ridge-chain chart spawning, holonomy-driven bridge splitting, frozen ACG angular tilting, RQMC spherical Sobol rays, and $O(N)$ extended-space PoU weights.
- *Jet-Sheaf (MIS):* Paired variant using the same frozen atlas and RQMC draws with $O(N M)$ Rao-Blackwellized balance-heuristic weights.
- *Jet-Sheaf (Iso PoU):* Paired ablation on the same Stage 0 charts with isotropic pseudo-random rays on $S^(d-1)$ and ridge-chain spawning, ACG tilting, holonomy splitting, and RQMC disabled.
- *Flat Multi-Path Laplace:* Pathfinder-style $1/M$ extended-space Gaussian IS using the same Stage 0 discovered charts ${(mu_k, L_k)}_(k=1)^M$.
- *Single-Origin Jet (M=1):* Single-chart ablation ($M = 1$) using only the highest-density mode with isotropic pseudo-random rays and no sheaf PoU.

We report ESS ratio ($op("ESS")/N$ in percent), absolute normalizing-constant error $|log Zhat - log Z|$, 2-Sliced Wasserstein Distance (SWD against 4,000 exact reference draws), mode-weight total variation distance (TVD) on mixtures, Pareto $khat$ @vehtari2024psis, Cech-nerve holonomy $h_(op("nerve"))$, and Phase 2 execution time.

== Main benchmark results

@fig:ess and @fig:logz summarize ESS ratio and normalizing-constant error across all six targets, with complete numerical statistics in @tab:main.

#figure(
  image("../results/figures/fig1_ess_comparison.svg", width: 96%),
  caption: [Importance sampling efficiency (ESS ratio %, mean $plus.minus$ 1 SD across 5 seeds, $N = 1,024$ frozen draws). Jet-Sheaf Atlas achieves $89.7\%$ to $93.1\%$ ESS on heavy-tailed Student-$t$, 4-mode and 8-mode mixtures, and 100D ill-conditioned Gaussian targets while lifting Neal's funnel to $9.4\%$ ESS under MIS ($5.5\%$ under PoU) and flagging residual 10D banana-ridge obstructions on Rosenbrock.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_logz_error.svg", width: 96%),
  caption: [Absolute normalizing-constant error $|log Zhat - log Z|$ on a log scale (exact $log Z = 0$, dashed line at $0.05$). Flat $1/M$ Multi-Path Laplace suffers systematic $log M$ missing-mass error on separated mixtures ($1.386$ on 4-mode, $2.079$ on 8-mode) and heavy-tail error on Student-$t$ ($0.905$), whereas Jet-Sheaf Atlas achieves $0.003$ to $0.006$ on all non-ridge targets with RQMC spherical Sobol rays.],
) <fig:logz>

#figure(
  text(size: 7.5pt)[#include "../results/tables/tab1_main_benchmark.typ"],
  caption: [Main benchmark summary across six analytical targets and five methods (mean $plus.minus$ 1 SD over 5 seeds, $N = 1,024$ draws).],
) <tab:main>

*Heavy-tailed 10D Student-$t$ ($nu = 2.5$).* Flat Multi-Path Laplace collapses to $1.6\% plus.minus 1.6\%$ ESS with $|log Zhat| = 0.905 plus.minus 0.368$ and Pareto $khat = 1.01 plus.minus 0.15$, because Gaussian tails decay faster than polynomial target tails. With Mahalanobis scout merging ($d_M < 1.5$), the heavy-tailed $t_(1.5)$ Stage 0 probe, and RQMC spherical Sobol rays, Jet-Sheaf Atlas keeps a single centered chart ($M = 1.0 plus.minus 0.0$, zero spawns) across all five seeds, reaching $93.1\% plus.minus 0.2\%$ ESS, $|log Zhat| = 0.003 plus.minus 0.002$, SWD $= 0.85$, and $khat = -1.79 plus.minus 0.08$ in $0.02$ s.

*Separated multimodal mixtures (10D 4-mode and 20D 8-mode).* @tab:multimodal isolates the multimodal benchmarks. Single-Origin Jet ($M=1$) misses $M - 1$ modes completely, giving mode TVD of $0.650$ (4-mode) and $0.820$ (8-mode) and $|log Zhat|$ error above $1.0$. Flat Multi-Path Laplace visits all modes when given the discovered charts and achieves low mode TVD after self-normalization, yet its finite-sample evidence estimate is biased by $-log M$: $|log Zhat| = 1.386 plus.minus 0.000 approx log 4$ on `gmm_4mode_10d` and $2.079 plus.minus 0.000 approx log 8$ on `gmm_8mode_20d`. Because each Gaussian $q_k$ has negligible probability of sampling a distant mode $j != k$, the unnormalized $1/M$ estimator misses $(M-1)/M$ of the integral in any finite sample. Jet-Sheaf (PoU) removes this finite-sample bias through the partition-of-unity decomposition, reaching $90.2\%$ and $89.8\%$ ESS, mode TVD of $0.008$ and $0.011$, and $|log Zhat| = 0.005 plus.minus 0.003$ and $0.006 plus.minus 0.002$ in $0.02$ s. RQMC spherical rays reduce SWD relative to pseudo-random `Iso PoU` from $0.12 -> 0.10$ (4-mode) and $0.11 -> 0.09$ (8-mode).

#figure(
  include "../results/tables/tab2_multimodal.typ",
  caption: [Multimodal ablation on 4-mode (10D) and 8-mode (20D) Gaussian mixtures (mean $plus.minus$ 1 SD across 5 seeds).],
) <tab:multimodal>

*High-dimensional thin shell (`ill_cond_gaussian_100d`, $kappa = 10^4$).* In 100 dimensions, Mahalanobis scout merging collapses redundant flat-valley L-BFGS-B endpoints into one exact chart ($M = 1.0$). Jet-Sheaf (PoU) reaches $89.7\% plus.minus 0.3\%$ ESS, $|log Zhat| = 0.006 plus.minus 0.003$, SWD $= 0.29$ (versus $0.36$ for pseudo-random `Iso PoU`, a $19\%$ error drop from RQMC rays), and $khat = -1.22 plus.minus 0.04$ in $0.07$ s with zero holonomy obstruction. On separated mixtures where chart overlaps vanish, PoU and MIS produce identical weights to machine precision, so $O(N)$ PoU matches MIS without cross-chart jet evaluations.

== Curved-ridge ablation and diagnostic reliability

@fig:khat and @tab:nerve evaluate the zero-oracle diagnostics (Pareto $khat$ and Cech-nerve holonomy $h_(op("nerve"))$) and the paired before/after ablation (`Jet-Sheaf (PoU)` and `Jet-Sheaf (MIS)` vs. `Jet-Sheaf (Iso PoU)`) on the curved-ridge stress tests (`rosenbrock_10d` and `neals_funnel_10d`).

#figure(
  image("../results/figures/fig3_pareto_khat.svg", width: 96%),
  caption: [PSIS Pareto $khat$ across all 5 seeds (capped at $2.5$). Dotted line at $0.5$ marks finite IS variance; dashed line at $0.7$ marks the reliability boundary @vehtari2024psis. Jet-Sheaf stays far below $0.5$ on Student-$t$, GMMs, and 100D Gaussian, brings Neal's funnel MIS into the finite-variance regime ($khat = 0.45$) and PoU below $0.7$ ($khat = 0.62$), and flags residual 10D curved-ridge difficulty above $0.7$ on Rosenbrock.],
) <fig:khat>

#figure(
  text(size: 7.6pt)[#include "../results/tables/tab3_cech_nerve.typ"],
  caption: [Cech-nerve topology, Phase 1 ridge-chain spawns, holonomy-driven bridge splits, triple-overlap holonomy $h_(op("nerve"))$, Pareto $khat$, and evidence error for Jet-Sheaf (PoU) across all six targets.],
) <tab:nerve>

On `neals_funnel_10d`, pairing pilot-residual ridge-chain spawning ($2.4$ spawned charts/seed) and holonomy splitting ($1.0$ split/seed, $M = 6.0 -> 9.4$) with ACG tilting and RQMC rays lifts PoU ESS to $5.5\% plus.minus 2.6\%$ and lowers Pareto $khat$ to $0.62 plus.minus 0.30$ (below the $0.7$ reliability threshold) in $0.01$ s. Under Rao-Blackwellized MIS, ESS rises to $9.4\% plus.minus 3.3\%$ ($4.7 times$ Laplace's $2.0\%$), Pareto $khat$ drops to $0.45 plus.minus 0.18$ (inside the $khat < 0.5$ finite-variance regime), and SWD reaches $10.30$, the lowest of all five methods (versus $11.19$ for Laplace). On `rosenbrock_10d`, ridge-chain spawning ($1.2$ spawns/seed) and holonomy splitting ($0.6$ splits/seed, $M = 5.2 -> 7.0$) cut PoU $|log Zhat|$ error from $3.203$ (`Iso PoU`) and $5.872$ (Laplace) down to $2.687 plus.minus 0.873$ (`PoU`) and $2.686 plus.minus 1.016$ (`MIS`), while reducing triple-overlap holonomy from $3.52$ (`Iso PoU`) to $2.21 plus.minus 1.29$.

Even with spawning, ACG tilting, holonomy splitting, and RQMC rays, Jet-Sheaf Atlas does not fail silently on extreme curved ridges. On `rosenbrock_10d`, Pareto $khat = 1.62$ (`PoU`) and $1.53$ (`MIS`) stay well above $0.7$, showing that five coupled parabolic manifolds in 10D still exceed the solid-angle capacity of linear local charts. The Phase 1 holonomy residual and Phase 2 Pareto $khat$ therefore act together as direct escalation gates to MCMC @li2026amortized.

== External SOTA reference points and posteriordb validation

To place Jet-Sheaf Atlas alongside standard inference engines, we compare `Jet-Sheaf (PoU)` and `Jet-Sheaf (MIS)` ($N = 1,024$ draws) against two external baselines from BlackJAX @cabezas2024blackjax: window-adapted NUTS (4 chains, 250 warmup steps, 300 posterior draws per chain, giving $1,200$ draws) and Multi-Path Pathfinder @zhang2022pathfinder (8 paths, $N = 1,024$ importance-weighted draws). We run 3 seeds on three analytical benchmarks (`student_t_10d`, `gmm_4mode_10d`, `neals_funnel_10d`) and on three real Bayesian posteriors from `posteriordb` @magnusson2024posteriordb: Bayesian linear regression (`blr`, 6D), a two-component Gaussian mixture (`low_dim_gauss_mix`, 5D), and non-centered Eight Schools (`eight_schools_noncentered`, 10D). On `posteriordb` models, we score constrained posterior means and standard deviations against the published reference moments using the root-mean-square standardized mean error (`RMS z`) and root-mean-square relative standard deviation error (`SD err`). @tab:sota summarizes the results.

#figure(
  text(size: 7.5pt)[#include "../results/tables/tab4_sota_posteriordb.typ"],
  caption: [External reference-point comparison against BlackJAX Multi-Path Pathfinder (8 paths, $N = 1,024$) and BlackJAX window-adapted NUTS (4 chains, $1,200$ draws) across 3 seeds. Analytical rows report SWD and $|log Zhat|$ error (`--` for NUTS, which does not estimate $log Z$). Rows marked `pdb` report `posteriordb` reference `RMS z` and `SD err`. ESS (%) is IS ESS/$N$ for importance samplers and min-ESS/$N$ for NUTS; the last column reports Pareto $khat$ for importance samplers and max $Rhat$ for NUTS.],
) <tab:sota>

The comparison shows where each inference family fits best. On `student_t_10d`, Jet-Sheaf achieves $93.0\%$ ESS, $0.003$ $|log Zhat|$ error, and $0.85$ SWD ($khat = -1.83$), whereas BlackJAX Multi-Path Pathfinder drops to $10.2\%$ ESS and $1.211$ $|log Zhat|$ error, and NUTS reaches $57.5\%$ min-ESS/$N$ and $1.02$ SWD without a normalizing-constant estimate. On `gmm_4mode_10d`, NUTS chains trap in individual modes ($Rhat = 7.12$, mode TVD $= 0.400$, SWD $= 1.33$), and BlackJAX Pathfinder incurs $1.405$ $|log Zhat|$ error (near $log 4$) with $0.291$ mode TVD; Jet-Sheaf recovers all four modes with $0.007$ mode TVD, $0.10$ SWD, and $0.006$ $|log Zhat|$ error. On `neals_funnel_10d`, NUTS achieves lower SWD ($9.20$ vs. $10.19$ for MIS) at the cost of $3.3$ divergences per run and $Rhat = 1.09$, while Jet-Sheaf MIS retains $9.4\%$ ESS, $khat = 0.64$, and an unbiased evidence estimate.

On the `posteriordb` models, Jet-Sheaf matches or beats NUTS on unimodal sharp-scale and low-dimensional mixture targets while also returning exact $log Zhat$. On `blr`, where posterior regression scales are $10^(-3)$, Jet-Sheaf reaches $79.4\%$ ESS, $0.019$ `RMS z`, $0.013$ `SD err`, $khat = -0.86$, and $log Zhat = -195.66 plus.minus 0.01$ (vs. $0.043$ `RMS z` for NUTS and $1.0\%$ ESS with $khat = 2.50$ for BlackJAX Pathfinder). On `low_dim_gauss_mix`, Jet-Sheaf reaches $89.9\%$ ESS, $0.021$ `RMS z`, $0.014$ `SD err`, $khat = -0.12$, and $log Zhat = -2123.52 plus.minus 0.01$, matching NUTS accuracy ($0.029$ `RMS z`, $89.9\%$ min-ESS/$N$) without MCMC warmup. On `eight_schools_noncentered`, NUTS clearly wins on posterior moment accuracy ($0.035$ `RMS z`, $0.034$ `SD err`, $46.8\%$ min-ESS/$N$, $Rhat = 1.00$, zero divergences) because its Hamiltonian trajectories adapt smoothly to the curved hierarchical geometry. Jet-Sheaf MIS still improves over BlackJAX Pathfinder ($0.163$ vs. $0.504$ `RMS z`, $khat = 0.39$ vs. $0.92$) and supplies an unbiased evidence estimate ($log Zhat = -32.16 plus.minus 0.44$), while its lower ESS ($6.5\%$) and higher `PoU` $khat$ ($0.71$) signal when to hand off to NUTS.

= Limitations and extensions

Our experiments mark the geometric boundary of local linear radial-jet atlases. Jet-Sheaf Atlas reaches $89.7\%$ to $93.1\%$ ESS and $0.003$ to $0.006$ $|log Zhat|$ error across heavy-tailed, multimodal, and 100D ill-conditioned targets in $0.02$ to $0.07$ s of Phase 2 CPU time, and brings Neal's funnel into the finite-variance regime ($khat = 0.45$, $9.4\%$ ESS under MIS; $khat = 0.62$, $5.5\%$ ESS under PoU). On coupled 10D banana ridges (`rosenbrock_10d`), however, even 7-chart linear atlases are limited by the small solid angle of five coupled parabolic manifolds, and Pareto $khat$ flags the mismatch.

The natural extension inside the frozen-atlas framework is *curved local diffeomorphisms*: replacing linear chart maps $Phi_k(s, u) = mu_k + e^s L_k u$ with closed-form quadratic or low-rank curved charts aligned to each chart's third-order jet would straighten coupled banana ridges before radial collapse while preserving exact normalization.

= Conclusion

Jet-Sheaf Atlas combines fourth-order directional Taylor-mode automatic differentiation in log-radius coordinates, RQMC spherical Sobol rays with frozen ACG directional tilting, a smooth partition-of-unity sheaf decomposition, and Cech-nerve overlap synchronization with Phase 1 ridge-chain spawning and holonomy-driven splitting. It preserves exact normalization, dominates arbitrary polynomial Euclidean tails, removes the $-log M$ finite-sample missing-mass bias of flat $1/M$ multi-path Laplace mixtures, and keeps Phase 2 free of adaptive bias through plan/execute key separation. On benchmarks, it delivers finite-variance MIS on Neal's funnel ($khat = 0.45$) and flags residual coupled-ridge obstructions through Pareto $khat$ and triple-overlap holonomy without ground-truth samples.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
