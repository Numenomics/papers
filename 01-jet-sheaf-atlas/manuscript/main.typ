#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases",
  subtitle: "Exact Importance Sampling via Log-Radius Directional Jets and Cech-Nerve Synchronization",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Project",
    ),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Fast variational importance sampling methods such as Multi-Path Pathfinder approximate a posterior with local Gaussian densities along optimization trajectories and reweight draws using a uniform $1/M$ extended-space scheme. That strategy breaks down on heavy-tailed targets, high-dimensional thin shells, and separated multimodal mixtures where finite-sample $1/M$ evidence estimates suffer systematic missing-mass bias. We introduce Jet-Sheaf Atlas, a normalizing-flow-free exact importance sampling engine that combines two geometric primitives. First, a smooth partition of unity subordinate to a local chart atlas splits the unnormalized target into localized sheaf sections whose normalizing constants sum identically to the global evidence $Z$. Second, inside each chart, two scalar calls to fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) collapse the sheaf-localized radial density in unconstrained log-radius coordinates $s = log r$ into a closed-form sinh-arcsinh Student-$t$ proposal. We prove that this log-radius parameterization strictly dominates arbitrary polynomial Euclidean tails, that Meng-Wong bridge cocycles on the Cech 1-skeleton synchronize chart log-masses via a strictly positive-definite sheaf Laplacian even across disconnected modes, and that conditioning the $O(N)$ extended-space estimator yields the $O(N M)$ Rao-Blackwellized balance heuristic with strictly lower variance. A strict two-phase plan/execute split prevents adaptive bias. Across six benchmark geometries in 10 to 100 dimensions, Jet-Sheaf Atlas achieves 91% effective sample size and 0.013 to 0.014 absolute $log Z$ error on 4-mode and 8-mode mixtures (where flat $1/M$ Laplace incurs 1.386 and 2.079 error), reaches 65.0% mean effective sample size on a 10-dimensional correlated Student-$t$ target with $nu = 2.5$ (versus 3.4% for Laplace), and flags mis-covered curved ridges on Rosenbrock and Neal's funnel through both Pareto $khat$ and a zero-oracle triple-overlap holonomy diagnostic.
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

= Introduction

Applied Bayesian workflows often need reliable posterior draws and marginal likelihood estimates in seconds, before committing compute to long Markov chain Monte Carlo (MCMC) runs @li2026amortized. Multi-Path Pathfinder @zhang2022pathfinder paired with Pareto Smoothed Importance Sampling (PSIS) @vehtari2024psis meets this need on near-Gaussian targets by fitting quasi-Newton Gaussian approximations along parallel L-BFGS paths and resampling them with a uniform $1/M$ extended-space augmentation.

Two geometric failures limit Gaussian-mixture importance sampling. First, in high dimensions, posterior probability mass concentrates in a thin radial shell away from the mode @betancourt2017conceptual @vershynin2018high. When the target has polynomial tails (such as Student-$t$ or Cauchy posteriors) or radial skew, an elliptical Gaussian proposal decays too quickly in the tails, causing importance weights to explode and Pareto $khat$ to exceed $0.7$ @vehtari2024psis. Second, combining $M$ local charts via flat $1/M$ weighting ignores chart overlap and relative chart mass. On overlapping charts, flat weighting double-counts shared regions unless the full mixture denominator is evaluated; on separated multimodal targets, each Gaussian chart has negligible probability of hitting distant modes in any finite sample, biasing the finite-sample $1/M$ normalizing-constant estimate downward by $-log M$.

Spherical-radial integration @monahan1997spherical @bauwens2004adaptive @geweke1989bayesian avoids elliptical tail collapse by decoupling directions $u in S^(d-1)$ from a one-dimensional radial coordinate $r > 0$. Classical spherical-radial methods, however, expand around a single global center and evaluate the radial density pointwise. Around a single origin, rays shot through multimodal targets, rings, or curved ridges become multimodal along $r$, breaking unimodal radial proposals.

We resolve both failure modes in a single normalizing-flow-free architecture called Jet-Sheaf Atlas. Given a collection of local charts ${(mu_k, L_k)}_(k=1)^M$ discovered during a planning phase, we construct a smooth partition of unity ${rho_k(theta)}_(k=1)^M$ subordinate to the atlas. Multiplying the unnormalized target $ptilde(theta)$ by $rho_k(theta)$ defines localized sheaf sections $ptilde_k(theta) = rho_k(theta) ptilde(theta)$ whose integrals sum identically to $Z$. Along any ray exiting chart $k$, $log rho_k$ smoothly suppresses distant modes without truncating the domain or breaking differentiability. Inside each chart, we parameterize $RR^d without {mu_k}$ in unconstrained log-radius polar coordinates $s = log r in RR$. Two scalar calls to fourth-order Taylor-mode automatic differentiation (`jax.experimental.jet`) @bettencourt2019taylor @griewank2008evaluating yield exact radial derivatives $(h_0, h_1, h_2, h_3, h_4)$ at $O(1)$ directional cost, from which a damped Halley update fits a closed-form sinh-arcsinh (SAS) Student-$t$ radial proposal @jones2009sinh.

To allocate rays efficiently across charts and detect geometric failures before final sampling, we form the Cech 1-skeleton of overlapping charts @curry2014sheaves @hansen2019spectral. Using only pilot draws and cheap quadratic partition-of-unity evaluations, we compute pairwise Meng-Wong bridge cocycles @meng1996simulating on chart intersections and solve a strictly positive-definite sheaf Laplacian system for globally consistent chart log-masses. Around every triangle (2-simplex) in the Cech nerve, the normalized cocycle curl yields a triple-overlap holonomy diagnostic that flags mis-covered ridges and weight degeneracy at zero extra target-evaluation cost.

This paper makes four contributions:
1. A partition-of-unity sheaf decomposition paired with log-radius fourth-order `jax.experimental.jet` radial collapse into exact SAS-Student-$t$ chart densities, with a proof of strict heavy-tail dominance for all polynomial Euclidean tails (Theorem 1).
2. A Cech-nerve overlap synchronization solver via Meng-Wong bridge cocycles and a sheaf Laplacian that remains non-singular on disconnected multimodal targets, together with a zero-oracle triple-overlap holonomy diagnostic (Proposition 2).
3. Two exact importance weighting schemes under a strict two-phase plan/execute split (Proposition 3): an $O(N)$ extended-space partition-of-unity estimator with zero cross-chart jet evaluations, and its $O(N M)$ Rao-Blackwellized balance-heuristic counterpart with strictly lower variance (Theorem 2).
4. Empirical benchmarks across six 10D to 100D targets comparing both Jet-Sheaf variants against flat $1/M$ multi-path Laplace IS and single-origin radial jet IS, including honest failure-mode analysis on curved ridges.

= Related work

*Multi-path Laplace and variational importance sampling.* Pathfinder @zhang2022pathfinder extracts quasi-Newton normal approximations along L-BFGS paths and combines parallel runs via $1/M$ importance resampling with PSIS @vehtari2024psis. Multi-modal Laplace mixtures @egea2026multimodal establish $O(n^(-1/2))$ Hellinger bounds for weighted Gaussian mixtures at local modes, and wrapped Gaussian manifold approximations @hartmann2026beyond push tangent-space Gaussians forward through closed-form contrast maps. All of these retain quadratic or Gaussian local radial tails and do not perform radial Taylor-mode collapse or Cech-nerve overlap synchronization.

*Spherical-radial integration and directional importance sampling.* Monahan and Genz @monahan1997spherical introduced spherical-radial quadrature around a modal center in $(r, u) in RR_+ times S^(d-1)$. Geweke @geweke1989bayesian proposed split-$t$ directional importance sampling, and Bauwens et al. @bauwens2004adaptive developed adaptive radial-based direction sampling via one-dimensional radial CDF inversion. Bilodeau et al. @bilodeau2024stochastic analyzed stochastic convergence rates of adaptive Bayesian quadrature. These methods operate around a single origin and evaluate the radial profile pointwise rather than collapsing local charts via Taylor-mode automatic differentiation.

*Multiple importance sampling and bridge estimators.* Veach and Guibas @veach1995optimally proved near-optimality of the balance heuristic for combining heterogeneous proposals, extended by defensive mixtures @owen2000safe, adaptive MIS @cornuet2012adaptive @martino2017layered @bugallo2017adaptive, and generalized MIS variance rankings @elvira2019generalized. Meng and Wong @meng1996simulating derived the asymptotically optimal bridge sampling estimator for normalizing-constant ratios, generalized to $K$ overlapping states by MBAR @shirts2008statistically and implemented in `bridgesampling` @gronau2020bridgesampling. Jet-Sheaf Atlas uses Meng-Wong bridges on chart overlaps strictly during planning to build a sheaf Laplacian system, then freezes the atlas so Phase 2 importance weights remain strictly unbiased.

*Taylor-mode automatic differentiation and cellular sheaves.* Univariate Taylor arithmetic propagates $K$-th order directional derivatives in $O(K^2)$ operations without forming $d times d$ Hessians @griewank2008evaluating. Bettencourt et al. @bettencourt2019taylor implemented Taylor-mode AD in JAX (`jax.experimental.jet`), with recent graph-collapsing extensions @dangel2025collapsing and scientific applications in molecular Hamiltonians @yachmenev2025vibrojet. Cellular sheaves and sheaf Laplacians @curry2014sheaves @hansen2019spectral, alongside spectral synchronization and connection Laplacians @singer2011angular @bandeira2013cheeger, formalize global consistency across local overlaps and cycle-based obstruction diagnostics. Jet-Sheaf Atlas brings both tools together for exact Bayesian importance sampling.

= Mathematical formulation

Let $ptilde(theta) = exp(ell(theta))$ denote an unnormalized target density on $RR^d$ with unknown normalizing constant $Z = integral_(RR^d) ptilde(theta) d theta$. Assume a planning stage produces $M$ local charts ${(mu_k, L_k)}_(k=1)^M$, where $mu_k in RR^d$ is the chart origin and $Sigma_k = L_k L_k^T succ 0$ is a positive-definite local covariance metric with lower-triangular Cholesky factor $L_k$.

== Smooth partition-of-unity sheaf decomposition

We define a smooth partition of unity ${rho_k(theta)}_(k=1)^M$ subordinate to the atlas with overlap temperature $beta > 0$ (default $beta = 2.0$):
$ rho_k(theta) = frac(exp(-frac(1, 2 beta) norm(L_k^(-1)(theta - mu_k))_2^2 - log |det L_k|), sum_(j=1)^M exp(-frac(1, 2 beta) norm(L_j^(-1)(theta - mu_j))_2^2 - log |det L_j|)). $ <eq:pou>

By construction, $rho_k(theta) > 0$ and $sum_(k=1)^M rho_k(theta) equiv 1$ for every $theta in RR^d$. Multiplying $ptilde$ by $rho_k$ decomposes the global target into $M$ localized sheaf-section densities $ptilde_k(theta) := rho_k(theta) ptilde(theta)$ with chart-local normalizing constants
$ Z_k^(op("PoU")) := integral_(RR^d) rho_k(theta) ptilde(theta) d theta. $ <eq:zk>

#proposition(title: "Exact PoU decomposition and extended-space unbiasedness")[
  For any atlas ${(mu_k, L_k)}_(k=1)^M$, any strictly positive allocation probabilities $tilde(pi)_1, dots, tilde(pi)_M > 0$ with $sum_(k=1)^M tilde(pi)_k = 1$, and any normalized chart proposal densities $q_k(theta)$ with full support on $RR^d$, the sheaf-section normalizing constants satisfy $sum_(k=1)^M Z_k^(op("PoU")) = Z$. Moreover, under the joint proposal $Q(k, theta) = tilde(pi)_k q_k(theta)$ on ${1, dots, M} times RR^d$, the extended-space weight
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

== Log-radius polar coordinates and fourth-order jet collapse

Inside chart $k$, we parameterize $RR^d without {mu_k}$ using a unit direction $u in S^(d-1)$ and an unconstrained log-radius $s = log r in (-infinity, +infinity)$:
$ theta = Phi_k(s, u) = mu_k + e^s L_k u, quad d theta = Omega_d |det L_k| e^(d s) d s d macron(sigma)(u), $ <eq:polar>
where $Omega_d = 2 pi^(d/2) / Gamma(d/2)$ is the surface area of $S^(d-1)$ and $d macron(sigma)(u) = d sigma(u)/Omega_d$ is the uniform probability measure on $S^(d-1)$.

Along a fixed ray $u in S^(d-1)$, folding the polar volume factor $e^(d s)$ into the sheaf-localized log-density yields the exact one-dimensional radial log-target:
$ h_(k,u)(s) := ell(mu_k + e^s L_k u) + log rho_k(mu_k + e^s L_k u) + d dot s. $ <eq:hku>

Starting from the whitened thin-shell radius $s_0 = frac(1, 2)log d$, we evaluate two scalar calls to fourth-order Taylor-mode AD (`jax.experimental.jet`) on $s |-> h_(k,u)(s)$. Each call returns exact derivatives $(h_0, h_1, h_2, h_3, h_4)$ in a single forward pass at cost independent of $d$ @griewank2008evaluating @bettencourt2019taylor. We locate the ray-specific shell peak $s^*(u)$ with two damped Halley updates:
$ Delta_(op("Halley")) = -frac(2 h_1 h_2, 2 h_2^2 - h_1 h_3), $ <eq:halley>
falling back to clipped gradient ascent when local curvature is non-concave ($h_2 >= -kappa_(min)$ or $2 h_2^2 - h_1 h_3 <= 0$). From the curvature $kappa_2 = max(-h_2^*, kappa_(min))$ and standardized third and fourth derivatives $gamma_3 = h_3^* / kappa_2^(3/2)$ and $gamma_4 = h_4^* / kappa_2^2$, we construct a sinh-arcsinh (SAS) Student-$t$ radial proposal $q_(k,op("rad"))(s | u)$ @jones2009sinh pushed forward from $xi tilde.op t_eta(0, 1)$ ($eta = 5$):
$ s = s_(op("loc")) + tau sinh(frac(arcsinh(xi) + epsilon, delta)), quad xi = sinh(delta arcsinh(frac(s - s_(op("loc")), tau)) - epsilon), $ <eq:sas>
with deterministic parameters
$ delta = clip(1.0 - 0.12 gamma_4, 0.90, 1.40), quad epsilon = clip(gamma_3 / 3.0, -0.90, 0.90), $
$ tau = beta_(op("infl")) sqrt(frac(1 + delta^2 / eta, kappa_2)), quad s_(op("loc")) = s^* - tau sinh(epsilon / delta). $ <eq:sas_params>
Matching the second derivative of $log q_(k,op("rad"))(s | u)$ at $xi = 0$ (where $s = s^*$) matches the exact local curvature $-kappa_2$ up to the safety inflation factor $beta_(op("infl")) = 1.08$. Letting $y = (s - s_(op("loc")))/tau$, the change-of-variables Jacobian $|partial xi / partial s| = (delta/tau)sqrt((1+xi^2)/(1+y^2))$ yields the exact normalized radial log-density and Euclidean chart log-density:
$ log q_(k,op("rad"))(s | u) = log t_eta(xi) + log delta - log tau + frac(1, 2) log(1 + xi^2) - frac(1, 2) log(1 + y^2), $ <eq:logq_rad>
$ log q_k(theta) = log q_(k,op("rad"))(s_k | u_k) - log Omega_d - log |det L_k| - d dot s_k. $ <eq:logq_chart>
Because $(s_(op("loc")), tau, epsilon, delta)$ is a deterministic function of $(k, u)$ with $tau, delta, eta > 0$, $q_k(theta)$ integrates to $1$ on $RR^d$ regardless of target non-Gaussianity or Taylor truncation error.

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

Allocating Phase 2 rays in proportion to chart mass ($pi_k prop Z_k^(op("PoU"))$) minimizes extended-space variance. During Phase 1, we draw $N_0$ pilot radial draws per chart using `plan_key`, yielding unary log-mass estimates $hat(z)_k = log hat(Z)_k^(op("unary"))$ with delta-method variance $v_k = max(1/op("ESS")_k - 1/N_0, 10^(-4))$.

We build the Cech 1-skeleton $cal(G) = (V, E)$ by connecting chart pairs $(i, j)$ whose Mahalanobis separation satisfies $(mu_i - mu_j)^T (Sigma_i + Sigma_j)^(-1)(mu_i - mu_j) <= tau_(op("ov"))^2$ ($tau_(op("ov")) = 3.5$). Let $p_k(theta) = rho_k(theta) ptilde(theta)/Z_k^(op("PoU"))$ be the normalized target on chart $k$. For any positive bridge function $alpha_(i j)(theta)$ supported on the overlap, we obtain pairwise log-mass ratios $Delta_(i j) = log Z_j^(op("PoU")) - log Z_i^(op("PoU"))$ using the Meng-Wong optimal bridge weight $alpha_(i j)(theta) = (hat(Z)_i^(op("unary")) rho_j(theta) + hat(Z)_j^(op("unary")) rho_i(theta))^(-1)$ @meng1996simulating. Evaluating $rho_j(theta_(i,n))$ requires zero additional target log-density calls because $rho_j$ is a closed-form quadratic softmax.

Let $B in RR^(|E| times M)$ be the directed incidence matrix with $(B z)_e = z_j - z_i$ for edge $e = (i, j)$, $D_u = diag(1/v_k)$, and $W_E = diag(1/v_(i j))$. We solve the linear system
$ (D_u + B^T W_E B) z^* = D_u hat(z) + B^T W_E hat(Delta) $ <eq:sheaf_lap>
for the synchronized chart log-masses $z^*$, and freeze defensive allocation probabilities $pi_k = (1 - epsilon_(op("def")))softmax(z^*)_k + epsilon_(op("def"))/M$ ($epsilon_(op("def")) = 0.05$). Around every triangle (2-simplex) $(i, j, k) in cal(T)$ in the Cech nerve, we compute the normalized triple-overlap holonomy residual
$ h_(op("nerve")) = max_((i,j,k) in cal(T)) frac(|hat(Delta)_(i j) + hat(Delta)_(j k) + hat(Delta)_(k i)|, sqrt(v_(i j) + v_(j k) + v_(k i))). $ <eq:holonomy>

#proposition(title: "Overlap cocycle identity and sheaf Laplacian well-posedness")[
  Let $p_k(theta) = rho_k(theta) ptilde(theta)/Z_k^(op("PoU"))$. For every positive bridge $alpha_(i j)$ with finite nonzero overlap integral,
  $ Delta_(i j) := log Z_j^(op("PoU")) - log Z_i^(op("PoU")) = log frac(EE_(p_i)[alpha_(i j)(theta) rho_j(theta)], EE_(p_j)[alpha_(i j)(theta) rho_i(theta)]). $
  Furthermore, the exact cocycles satisfy $Delta_(i j) + Delta_(j k) + Delta_(k i) = 0$ on every triangle $(i, j, k) in cal(T)$, and the system matrix $A = D_u + B^T W_E B$ in @eq:sheaf_lap is strictly positive definite for every Cech graph $cal(G)$, including graphs with disconnected components or zero edges.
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

== Extended-space PoU vs. Rao-Blackwellized balance heuristic

Given the frozen atlas $cal(A)$, Phase 2 allocates $R_k = max(1, op("round")(pi_k R_(op("tot"))))$ stratified rays to chart $k$ with actual allocation $tilde(pi)_k = R_k / R_(op("tot"))$. Along each ray $u_(k,r) tilde.op Unif(S^(d-1))$, we draw $G = 2 n_(op("pairs"))$ antithetic Student-$t$ radial points $(xi, -xi)$ and push them forward via @eq:sas to obtain $theta_(k,r,g) = Phi_k(s_(k,r,g), u_(k,r))$.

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
  Suppose the frozen atlas $cal(A)$ is constructed strictly from random key `plan_key`, and Phase 2 draws ${(theta_n, k_n)}_(n=1)^N$ and computes $Zhat = frac(1, N)sum_(n=1)^N w_n$ (using either $w_(op("PoU"))$ or $w_(op("MIS"))$) strictly from an independent random key `exec_key`, discarding all Phase 1 target evaluations from $Zhat$. Then $EE[Zhat | cal(A)] = Z$ almost surely and $EE[Zhat] = Z$ for every finite sample size $N$.
]
#proof[
  Conditional on $cal(A)$, every chart proposal $q_k$ is a fixed normalized density on $RR^d$, and the stratified allocation $tilde(pi)_k = R_k / R_(op("tot"))$ satisfies $tilde(pi)_k > 0$ for all $k$. Along each ray $u tilde.op Unif(S^(d-1))$, antithetic pairs $(xi, -xi)$ each have exact marginal distribution $t_eta(0, 1)$, so every marginal draw $theta_(k,r,g)$ has exact density $q_k$. By linearity of expectation and Proposition 1 (and @eq:wmis for $w_(op("MIS"))$),
  $ EE[Zhat | cal(A)] = frac(1, R_(op("tot")) G) sum_(k=1)^M sum_(r=1)^(R_k) sum_(g=1)^G EE[w_(k,r,g) | cal(A)] = sum_(k=1)^M tilde(pi)_k integral_(RR^d) q_k(theta) w(k, theta) d theta = Z. $
  Taking expectation over `plan_key` yields $EE[Zhat] = EE[EE[Zhat | cal(A)]] = Z$ by the tower property.
]

= Algorithm and implementation

Algorithm 1 summarizes the complete two-phase Jet-Sheaf Atlas procedure implemented in `code/python/jet_sheaf_atlas.py`.

#algorithm(title: "Two-Phase Jet-Sheaf Atlas")[
  *Inputs:* Target log-density $ell(theta)$, dimension $d$, independent PRNG keys `plan_key` and `exec_key`, pilot rays $R_0$, execution rays $R_(op("tot"))$, radial pairs $n_(op("pairs"))$, weighting mode (`PoU` or `MIS`).
  + *Stage 0 (Chart discovery, `plan_key` only):* Run multi-start L-BFGS-B from diverse initializations, cluster distinct modes ${mu_k}$, and compute regularized inverse-negative-Hessian Cholesky factors ${L_k}$. If a single mode shows low defensive-pilot ESS ($< 15\%$) or large mean shift, seed overlapping tangent charts via importance-weighted $k$-means++.
  + *Stage 1 (Pilot jets and Cech synchronization, `plan_key` only):* For each chart $k = 1, dots, M$, draw $R_0$ uniform rays on $S^(d-1)$, fit SAS-Student-$t$ parameters via two fourth-order `jax.experimental.jet` Halley steps on @eq:hku, and draw $2 n_(op("pairs"))$ antithetic points per ray. Evaluate $log rho_j$ on pilot draws (zero extra $ell$ calls), compute overflow-safe log-space Meng-Wong bridge cocycles $hat(Delta)_(i j)$, solve @eq:sheaf_lap for $z^*$, compute holonomy $h_(op("nerve"))$ via @eq:holonomy, and freeze $cal(A)$ with $pi_k = (1 - epsilon_(op("def")))softmax(z^*)_k + epsilon_(op("def"))/M$.
  + *Stage 2 (Frozen execution, `exec_key` only):* Allocate $R_k = max(1, op("round")(pi_k R_(op("tot"))))$ rays per chart. Draw fresh rays and antithetic radial points in a single vectorized `jax.vmap` batch. Compute exact weights $w_(op("PoU"))$ (or $w_(op("MIS"))$ via batched cross-chart `eval_chart_log_q`). Return draws, normalized log-weights, $log Zhat$, and diagnostics.
]

Two implementation details preserve exactness in floating-point arithmetic. First, `jax.scipy.special.logsumexp` uses a custom JVP rule that cannot be traced by `jax.experimental.jet`; we stabilize @eq:pou inside each jet call using a constant primal shift $m = max_j op("logit")_j$ evaluated outside `jet`, which preserves exact Taylor derivatives to all orders. Second, we keep the log-radius $s$ unclipped when mapping $Phi_k(s, u) = mu_k + e^s L_k u$ and bound $delta in [0.90, 1.40]$, ensuring that @eq:logq_chart is the exact Jacobian of $Phi_k$ at every sample without overflow.

= Experiments

We evaluate Jet-Sheaf Atlas on six analytical benchmark targets from the Harlequin suite, each with known normalizing constant $log Z = 0$ and an exact analytical reference sampler:
1. `student_t_10d`: 10D correlated Student-$t$ ($nu = 2.5$, AR(1) covariance with $rho = 0.5$), testing heavy polynomial tails.
2. `gmm_4mode_10d`: 10D asymmetric 4-mode Gaussian mixture (weights $0.15, 0.25, 0.35, 0.25$, $sigma = 0.6$), testing multimodal coverage and relative mode weights.
3. `gmm_8mode_20d`: 20D asymmetric 8-mode Gaussian mixture ($sigma = 0.6$), testing higher-dimensional multimodality.
4. `ill_cond_gaussian_100d`: 100D rotated Gaussian with condition number $10^4$, testing high-dimensional thin-shell scaling.
5. `rosenbrock_10d`: 10D curved banana ridge ($b = 25$), stress-testing non-star-shaped local geometry.
6. `neals_funnel_10d`: 10D hierarchical funnel, stress-testing multiscale throat curvature.

We compare four methods across 5 independent random seeds (`0..4`) at a matched Phase 2 budget of $N = 1,024$ exact draws ($R_(op("tot")) = 256$ rays, $n_(op("pairs")) = 2$, $R_0 = 32$ pilot rays) in `float64` on CPU:
- *Jet-Sheaf (PoU):* Full #77 + #79 algorithm with $O(N)$ extended-space PoU weights.
- *Jet-Sheaf (MIS):* Paired ablation using the same frozen atlas and draws with $O(N M)$ Rao-Blackwellized balance-heuristic weights.
- *Flat Multi-Path Laplace:* Pathfinder-style $1/M$ extended-space Gaussian IS using the same Stage 0 discovered charts ${(mu_k, L_k)}_(k=1)^M$.
- *Single-Origin Jet (#77):* Single-chart ablation ($M = 1$) using only the highest-density mode without sheaf PoU.

We report ESS ratio ($op("ESS")/N$ in percent), absolute normalizing-constant error $|log Zhat - log Z|$, 2-Sliced Wasserstein Distance (SWD against 4,000 exact reference draws), mode-weight total variation distance (TVD) on mixtures, Pareto $khat$ @vehtari2024psis, Cech-nerve holonomy $h_(op("nerve"))$, and Phase 2 execution time.

== Main benchmark results

@fig:ess and @fig:logz summarize ESS ratio and normalizing-constant error across all six targets, with complete numerical statistics in @tab:main.

#figure(
  image("../results/figures/fig1_ess_comparison.svg", width: 96%),
  caption: [Importance sampling efficiency (ESS ratio %, mean $plus.minus$ 1 SD across 5 seeds, $N = 1,024$ frozen draws). Jet-Sheaf Atlas achieves high ESS on heavy-tailed Student-$t$, 4-mode and 8-mode mixtures, and 100D ill-conditioned Gaussian targets while flagging curved-ridge failure on Rosenbrock and Neal's funnel.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_logz_error.svg", width: 96%),
  caption: [Absolute normalizing-constant error $|log Zhat - log Z|$ on a log scale (exact $log Z = 0$, dashed line at $0.05$). Flat $1/M$ Multi-Path Laplace suffers systematic $log M$ missing-mass error on separated mixtures ($1.386$ on 4-mode, $2.079$ on 8-mode) and heavy-tail error on Student-$t$, whereas Jet-Sheaf Atlas stays near $0.01$ to $0.05$.],
) <fig:logz>

#figure(
  include "../results/tables/tab1_main_benchmark.typ",
  caption: [Main benchmark summary across six Harlequin targets and four methods (mean $plus.minus$ 1 SD over 5 seeds, $N = 1,024$ draws).],
) <tab:main>

Three empirical patterns emerge from @tab:main.

*Heavy-tailed 10D Student-$t$ ($nu = 2.5$).* Flat Multi-Path Laplace collapses to $3.4\% plus.minus 6.2\%$ ESS with $|log Zhat| = 0.487 plus.minus 0.335$ and Pareto $khat = 1.42 plus.minus 1.07$, confirming that Gaussian tails fail to dominate polynomial target tails. Jet-Sheaf (PoU) achieves $65.0\% plus.minus 41.5\%$ mean ESS ($92.4\%$ to $94.1\%$ on the three seeds where Stage 0 retains a single centered chart) with $|log Zhat| = 0.048 plus.minus 0.090$ and mean $khat = -0.86$. On seed 1, where Stage 0 splits the heavy-tailed cloud into 6 noisy off-center charts, both $khat = 0.93$ and $h_(op("nerve")) = 4.94$ flag the suboptimal chart placement immediately.

*Separated multimodal mixtures (10D 4-mode and 20D 8-mode).* @tab:multimodal isolates the multimodal benchmarks. Single-Origin Jet (#77) misses $M - 1$ modes completely, yielding mode TVD of $0.650$ (4-mode) and $0.820$ (8-mode) and $|log Zhat|$ error above $1.0$. Flat Multi-Path Laplace visits all modes when given the discovered charts, achieving low mode TVD after self-normalization, yet its finite-sample evidence estimate is systematically biased by $-log M$: $|log Zhat| = 1.386 plus.minus 0.000 approx log 4$ on `gmm_4mode_10d` and $2.079 plus.minus 0.000 approx log 8$ on `gmm_8mode_20d`. Because each Gaussian $q_k$ has negligible probability of sampling a distant mode $j != k$, the unnormalized $1/M$ estimator misses $(M-1)/M$ of the integral in any finite sample. Jet-Sheaf (PoU) eliminates this finite-sample bias through the partition-of-unity decomposition, achieving $91.0\%$ and $90.7\%$ ESS, mode TVD of $0.009$ and $0.016$, and $|log Zhat| = 0.013 plus.minus 0.008$ and $0.014 plus.minus 0.008$.

#figure(
  include "../results/tables/tab2_multimodal.typ",
  caption: [Multimodal ablation on 4-mode (10D) and 8-mode (20D) Gaussian mixtures (mean $plus.minus$ 1 SD across 5 seeds).],
) <tab:multimodal>

*High-dimensional thin shell (`ill_cond_gaussian_100d`, $kappa = 10^4$).* On 100 dimensions, Jet-Sheaf (PoU) attains $85.5\% plus.minus 0.3\%$ ESS and $|log Zhat| = 0.019 plus.minus 0.016$ with $khat = -0.04$. Enabling the Rao-Blackwellized balance heuristic (Jet-Sheaf MIS) raises ESS to $88.8\% plus.minus 0.8\%$ and lowers $|log Zhat|$ to $0.016 plus.minus 0.009$, directly confirming Theorem 2 when 12 overlapping charts cover the same 100D mode. On separated mixtures where chart overlaps vanish, PoU and MIS produce identical weights to machine precision, so $O(N)$ PoU matches MIS without cross-chart jet evaluations.

== Diagnostic reliability and curved-ridge failure modes

@fig:khat and @tab:nerve evaluate the zero-oracle diagnostics (Pareto $khat$ and Cech-nerve holonomy $h_(op("nerve"))$) across all targets, including the curved-ridge stress tests (`rosenbrock_10d` and `neals_funnel_10d`).

#figure(
  image("../results/figures/fig3_pareto_khat.svg", width: 96%),
  caption: [PSIS Pareto $khat$ across all 5 seeds (capped at $2.5$). Dotted line at $0.5$ marks finite IS variance; dashed line at $0.7$ marks the reliability boundary @vehtari2024psis. Jet-Sheaf stays well below $0.5$ on Student-$t$, GMMs, and 100D Gaussian while failing loudly above $0.7$ on Rosenbrock and Neal's funnel.],
) <fig:khat>

#figure(
  include "../results/tables/tab3_cech_nerve.typ",
  caption: [Cech-nerve topology, triple-overlap holonomy $h_(op("nerve"))$, Pareto $khat$, and evidence error for Jet-Sheaf (PoU) across all six targets.],
) <tab:nerve>

On `rosenbrock_10d` and `neals_funnel_10d`, all four isotropic or Gaussian-chart methods struggle because thin curved ridges subtend a small solid angle on $S^(d-1)$ @betancourt2017conceptual. Jet-Sheaf (PoU) still outperforms flat Laplace on both targets ($1.7\%$ vs. $0.4\%$ ESS and $khat = 1.93$ vs. $7.98$ on Rosenbrock; $|log Zhat| = 1.08$ vs. $3.38$ on Neal's funnel), yet the absolute evidence error ($2.75$ and $1.08$) remains unacceptable for standalone inference. Crucially, Jet-Sheaf Atlas never fails silently: Pareto $khat$ exceeds $0.7$ on both targets ($1.93$ and $0.78$), and the Cech-nerve holonomy residual spikes to $h_(op("nerve")) = 4.99 plus.minus 3.82$ (reaching $10.15$) on `rosenbrock_10d` and $2.27 plus.minus 0.98$ (reaching $3.18$) on `neals_funnel_10d`. Thus, the Phase 1 holonomy check and Phase 2 Pareto $khat$ act as principled escalation gates to MCMC @li2026amortized.

= Limitations and extensions

Our experiments clarify the exact geometric boundary of isotropic radial chart atlases. On heavy-tailed, multimodal, and high-dimensional elliptical targets, log-radius `jax.experimental.jet` collapse paired with partition-of-unity sheaf synchronization delivers high ESS and accurate $log Z$ in under two seconds on CPU. On strongly curved thin ridges (`rosenbrock_10d`) and multiscale throats (`neals_funnel_10d`), uniform directions $u tilde.op Unif(S^(d-1))$ miss the narrow ridge subspace, causing both $khat$ and $h_(op("nerve"))$ to flag poor coverage.

Three extensions fit directly into the frozen-atlas framework without losing exactness:
1. *Angular Central Gaussian (ACG) directional tilting:* Replacing uniform rays on $S^(d-1)$ with a frozen ACG directional proposal @tyler1987statistical aligned to each chart's local tangent subspace preserves a closed-form angular density $log q_(k,op("ang"))(u)$ while concentrating rays along curved ridges.
2. *Quasi-Monte Carlo spherical rays:* Replacing pseudo-random normal-projected rays with randomized low-discrepancy sequences on $S^(d-1)$ @dick2013high reduces directional Monte Carlo variance while keeping Phase 2 unbiased.
3. *Holonomy-driven chart splitting:* Inserting a bridge chart at the highest-weight pilot point inside any offending overlap whenever $h_(op("nerve")) > 3.0$ during Phase 1 refines curved atlases automatically before freezing $cal(A)$ for `exec_key`.

= Conclusion

Jet-Sheaf Atlas fuses fourth-order directional Taylor-mode automatic differentiation in log-radius coordinates with a smooth partition-of-unity sheaf decomposition and Cech-nerve overlap synchronization. The resulting engine provably dominates arbitrary polynomial Euclidean tails, eliminates the $-log M$ finite-sample missing-mass bias of flat $1/M$ multi-path Laplace mixtures, guarantees zero adaptive bias through strict plan/execute key separation, and exposes mis-covered curved manifolds through Pareto $khat$ and triple-overlap holonomy without requiring ground-truth samples.
