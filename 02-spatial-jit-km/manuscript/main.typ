#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC",
  subtitle: "Beyond-Leapfrog Heterogeneous Switching with Exact Target Invariance",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hamiltonian Monte Carlo (HMC) stalls on multiscale posteriors because a single global step size must resolve the stiffest neck of the density while wasting gradient evaluations across the smooth bulk.
    Recent locally adaptive samplers such as WALNUTS and Delayed-Rejection HMC reduce step sizes inside stiff regions, yet they stay within one integrator class (explicit leapfrog) and one floating-point precision (`fp64`).
    We introduce Spatial-JIT Krylov-Magnus Mixed-Precision HMC, a reversible 3-tier cascade sampler that switches both arithmetic precision and integrator class across phase space while preserving the exact `fp64` target density in exact arithmetic.
    Using two nested, position-only, flip-symmetric 1-HVP Rayleigh-quotient curvature guards $A_1, A_2$, the sampler partitions phase space into a smooth Fast Set $cal(F)_1$ (`bf16`-force / `fp64`-state leapfrog), a moderate-curvature or precision-limited Mid Set $cal(F)_2 subset.eq cal(F)_1^c$ (`fp64` leapfrog), and a genuinely stiff complement $cal(S) = (cal(F)_1 union cal(F)_2)^c$ integrated by a local, matrix-free Shifted Krylov-Magnus exponential integrator in `fp64` ($O(m d)$ per modal application after $m$ Lanczos HVPs and $O(m^2 d + m^3)$ basis assembly) around a pilot-calibrated midpoint anchor.
    We prove three exact-arithmetic results: Lebesgue measure preservation and $F$-reversibility of `bf16`-force / `fp64`-state shears, the *Recursive Nested Closure Theorem* guaranteeing zero reverse-check overhead on $cal(F)_1$ and only a lower-tier $w in.not cal(F)_1$ check on $cal(F)_2$, and skew-detailed balance (target invariance) with zero Lanczos truncation bias on $cal(S)$.
    Under an emulated `bf16`-I/O benchmark with a modeled gradient-cost metric ($0.25 times$ `bf16` gradient/probe, $1.0 times$ `fp64` gradient/HVP), the 3-tier cascade lifts minimum ESS per 1,000 modeled gradients by $1.68 times$ to $2.24 times$ over the 2-tier ablation on funnels, Eight Schools, and 100D Gaussian, beats a 2-level reversible leapfrog baseline by $2.5 times$ to $4.0 times$ across all five standard targets, passes exact-start stationarity permutation tests on four exact-sampleable targets ($p in [0.260, 1.000]$), and gains $24.37 times$ over Standard `fp64` HMC ($127.91 times$ over 2-level reversible leapfrog) with $8 times$ lower SWD on an extreme-stiffness ($kappa = 10^6$) rotated oscillator where explicit leapfrog stalls.
    We also report where the method does not win: on all five standard targets, pure `bf16`-force HMC achieves higher modeled efficiency and lower CPU wall time because Tier 3 triggers rarely ($0\%$ to $5\%$), whereas pure `bf16`-force HMC collapses to $0.19$ acceptance on the $kappa = 10^6$ oscillator.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "exponential integrators",
    "Krylov-Magnus",
    "mixed-precision MCMC",
    "reversible deoptimization",
    "multiscale posteriors",
  ),
  bib-path: "/02-spatial-jit-km/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.0pt)

= Introduction

Hierarchical Bayesian models such as Neal's funnel @neal2003slice, hierarchical Eight Schools @rubin1981estimation (both centered and non-centered parameterizations), curved Rosenbrock ridges @pagani2022ndim, and stiff differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb have local curvature that varies by several orders of magnitude across the typical set.
Standard Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc and the No-U-Turn Sampler (NUTS) @hoffman2014nouturn rely on a single global step size $h$.
To avoid numerical divergence in the stiffest region where the mass-whitened Hessian has largest eigenvalue $lambda_(max)$, explicit velocity Verlet must shrink $h < 2 / sqrt(lambda_(max))$ everywhere, spending most of its gradient budget crawling through well-conditioned regions.

Recent work has addressed multiscale geometry by adapting the leapfrog step size locally along each trajectory.
Within-Orbit Adaptive Leapfrog NUTS (WALNUTS) @bou-rabee2026walnuts and locally adaptive HMC @tran2026locally shrink the step size dyadically inside macro-intervals and enforce reversibility through forward-backward step-size checks or Gibbs Self-Tuning (GIST) weights @bou-rabee2026gist @bou-rabee2024localgist.
Delayed-Rejection HMC (DR-HMC) @modi2024delayed and DR-G-HMC @turok2024sampling fall back to finer leapfrog step sizes after a proposal is rejected.
These methods share two structural constraints.
First, they stay inside a single integrator class (explicit leapfrog), so entering a stiff funnel throat still demands $O(sqrt(lambda_(max)))$ sub-steps.
Second, they run every force evaluation in homogeneous full precision (`fp64` or `fp32`), even across flat regions where reduced-precision forces suffice.

A parallel line of research attacks linear stiffness with exponential integrators @hochbruck2010exponential @blanes2009magnus or position-dependent Riemannian metrics @girolami2011riemann @betancourt2013general.
Exponential HMC @chao2015exponential splits the potential using a single global Gaussian approximation, which works when stiff modes are globally fixed but degrades when stiff directions rotate or change scale locally.
Riemannian Manifold HMC (RMHMC) @girolami2011riemann and SoftAbs @betancourt2013general adapt the metric continuously, at an $O(d^3)$ dense factorization cost per step.
Meanwhile, hardware-aware MCMC studies @sountsov2024running @hoffman2021chees warn that `bfloat16` arithmetic inside leapfrog steps degrades energy conservation. Recent mixed-precision bounds @solinas2026neural analyze asymptotic bias in discrete Metropolis-Hastings; they do not construct exact-invariant continuous HMC kernels.

Our sampler moves beyond homogeneous leapfrog by combining heterogeneous precision with a recursive 3-tier deoptimization cascade.
Instead of shrinking a scalar leapfrog step size in `fp64`, it partitions phase space disjointly into a smooth Fast Set $cal(F)_1$, a moderate-curvature Mid Set $cal(F)_2 subset.eq cal(F)_1^c$, and a genuinely stiff complement $cal(S) = (cal(F)_1 union cal(F)_2)^c$:
- On $cal(F)_1$, the sampler integrates canonical `fp64` coordinates $(q, p)$ using quantized `bfloat16` gradient evaluations (`bf16`-force / `fp64`-state shears) with zero reverse checks.
- On $cal(F)_2$, states that fail the `bf16` guard due to quantization error or moderate curvature take `fp64` leapfrog steps, avoiding Lanczos Hessian-vector products (HVPs) and auxiliary-anchor variance while requiring only a single lower-tier reverse check $w in.not cal(F)_1$.
- On $cal(S)$, genuinely stiff states short-circuit both leapfrog tiers and deoptimize into a local, matrix-free Shifted Krylov-Magnus exponential integrator in `fp64` ($m$ Classical Gram-Schmidt reorthogonalized Lanczos HVPs @lanczos1950iteration, $O(m^2 d + m^3)$ basis assembly, and $O(m d)$ per modal application) around a midpoint-targeted auxiliary anchor.

Preserving exact target invariance (skew-detailed balance under momentum flip) across all three tiers requires solving three problems: `bf16` rounding destroys leapfrog invertibility if applied to state updates; naive state-dependent regime switching breaks detailed balance across the smooth/stiff boundary; and position-dependent Krylov Hessians break both time-reversibility and unit-Jacobian volume preservation unless anchored on an extended space.
We solve all three problems in exact arithmetic with formal proofs and check stationarity empirically using exact-start permutation stress tests.

#figure(
  table(
    columns: 6,
    align: (left, left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Method*], [*Adaptation*], [*Integrator*], [*Reversibility*], [*Precision*], [*Stiffness Cost*]),
    table.hline(stroke: 0.6pt),
    [WALNUTS @bou-rabee2026walnuts], [Dyadic micro-step $epsilon_i$], [Leapfrog only], [Backward micro-step check], [Homog. `fp64`], [$O(sqrt(lambda_(max)))$ sub-steps],
    [DR-HMC @modi2024delayed], [Rejection fallback], [Leapfrog only], [Delayed-rejection MH], [Homog. `fp64`], [Coarse + fine leapfrog],
    [Exp-HMC @chao2015exponential], [Static global split], [Global exponential], [Symmetric splitting], [Homog. `fp64`], [$O(d^3)$ global cov.],
    [RMHMC @girolami2011riemann], [Local metric $G(q)$], [Implicit leapfrog], [Fixed-point solves], [Homog. `fp64`], [$O(d^3)$ per step],
    [*Spatial-JIT 3-Tier KM-MP*], [*Nested 3-tier guards*], [*`bf16` LF $arrow.r$ `fp64` LF $arrow.r$ KM*], [*Recursive Closure*], [*`bf16` / `fp64`*], [*$m$ HVPs + $O(m^2 d + m^3)$*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning Spatial-JIT Krylov-Magnus Mixed-Precision HMC against multiscale and geometric HMC methods. Unlike WALNUTS and DR-HMC, our sampler switches both integrator class and force precision while avoiding reverse checks on the fast path; our empirical comparison in Section 3 tests a 2-level reversible leapfrog baseline rather than full WALNUTS or DR-HMC.],
) <tab:positioning>

= Exact Mathematical Formulation

We target a canonical `fp64` density $pi(z) prop exp(-H_(op("fp64"))(z))$ on phase space $z = (q, p) in RR^(2 d)$, where $U_(op("fp64"))(q) = -log p_(op("fp64"))(q)$ is the negative log-density, $M = diag(m_1, dots, m_d)$ is a frozen diagonal mass matrix with inverse square root $s = M^(-1/2)$, and
$ H_(op("fp64"))(q, p) = U_(op("fp64"))(q) + 1/2 norm(s dot.o p)_2^2. $ <eq:hamiltonian>
Let $F(q, p) = (q, -p)$ denote the momentum-flip involution, which satisfies $F compose F = op("id")$, $|det nabla F| = 1$, and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$.
All mass matrices, step sizes, and guard thresholds are frozen in a Phase-1 planning stage that is strictly separated from Phase-2 sampling, preventing adaptive-bias leakage.

== Mixed-Precision Fast Path: `bf16` Forces with `fp64` Canonical Shears

Updating $(q, p)$ directly in `bfloat16` loses roughly $2^(-7) approx 7.8 times 10^(-3)$ relative accuracy per addition and breaks bijective invertibility.
We keep $(q, p)$ strictly in `fp64` and restrict `bfloat16` arithmetic to a deterministic force oracle:
$ g_(op("bf16"))(q) := op("cast")_(op("fp64"))(op("cast")_(op("bf16"))(nabla U_(op("bf16"))(op("cast")_(op("bf16"))(q)))). $ <eq:bf16-oracle>
Each substep of the fast macro-integrator $Phi_(op("fast"))$ applies $n_(op("fast"))$ velocity Verlet steps of size $h_(op("fast"))$ in `fp64`:
$ p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q), quad q arrow.l q + h_(op("fast")) (s^2 dot.o p), quad p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q). $ <eq:fast-verlet>

#proposition(title: "Lebesgue Measure Preservation and Reversibility of Quantized-Force Shears")[
  Let $g_(op("bf16")) : RR^d -> RR^d$ be any finite measurable map depending solely on position $q$.
  In exact real arithmetic, the velocity Verlet composition $Phi_(op("fast"))$ in @eq:fast-verlet is Lebesgue measure-preserving (with $det nabla Phi_(op("fast"))(z) = 1$ Lebesgue-almost everywhere, away from quantization boundaries where $g_(op("bf16"))$ is locally constant) and strictly $F$-reversible:
  $ F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1). $
] <prop:mp-shear>

#proof[
  Write one substep as $Phi_h = K_(h/2) compose D_h compose K_(h/2)$, where the kick map is $K_t(q, p) = (q, p - t g_(op("bf16"))(q))$ and the drift map is $D_h(q, p) = (q + h s^2 dot.o p, p)$.
  In exact real arithmetic, each kick translates $p$ by a function of $q$ alone, so $(K_t)^(-1) = K_(-t)$ holds identically and $K_t$ preserves Lebesgue measure by Fubini's theorem without requiring differentiability of $g_(op("bf16"))$.
  Away from the measure-zero set of quantization boundaries, $g_(op("bf16"))$ is locally constant with classical derivative zero, so $nabla K_t$ exists and has determinant $1$ Lebesgue-a.e.
  Similarly, $D_h$ translates $q$ by a function of $p$ alone and preserves Lebesgue measure with $(D_h)^(-1) = D_(-h)$.
  For momentum reversal, $F compose K_t compose F(q, p) = (q, p + t g_(op("bf16"))(q)) = K_(-t)(q, p) = K_t^(-1)(q, p)$ and $F compose D_h compose F(q, p) = (q - h s^2 dot.o p, p) = D_h^(-1)(q, p)$.
  Because $Phi_h$ is palindromic, $F compose Phi_h compose F = K_(-h/2) compose D_(-h) compose K_(-h/2) = Phi_h^(-1)$.
  Induction over $n_(op("fast"))$ substeps gives $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$ and Lebesgue measure preservation.
]

*Floating-point caveat.*
Proposition 1 is an exact real-arithmetic statement. In IEEE-754 binary64 arithmetic, finite-precision addition is not strictly bijective (for example, round-to-nearest maps distinct small perturbations to the same representable float), so $(K_t)^(-1) = K_(-t)$ and $F$-reversibility hold up to `fp64` rounding error $O(epsilon_(op("mach")))$ rather than as a discrete permutation of machine states.
Likewise, evaluating the endpoint Hamiltonian $H_(op("fp64"))$ in `fp64` corrects `bf16` force-oracle error in the continuum target, while leaving standard `fp64` rounding behavior unchanged.

Proposition 1 generalizes the surrogate-trajectory principle @rasmussen2003gaussian to quantized force oracles: in exact arithmetic, because the Metropolis-Hastings (MH) ratio evaluates $H_(op("fp64"))$ at the trajectory endpoints, `bf16` force quantization affects only acceptance probability, never the invariant distribution.

== Recursive 3-Tier Curvature Guards and the Recursive Nested Closure Theorem

A naive gradient-norm stiffness proxy $sigma_(op("grad"))(q) = norm(s dot.o g_(op("bf16"))(q))_2$ conflates steep linear slopes in smooth tails with genuine high curvature, triggering false deoptimizations and boundary bounces even on well-conditioned densities.
To measure local curvature heuristically at $O(d)$ cost without touching momentum $p$, we define the *1-HVP Rayleigh-Quotient Curvature Proxy*:
$ sigma_(op("curv"))(q) := (|tilde(g)(q)^top tilde(H)(q) tilde(g)(q)|) / (norm(tilde(g)(q))_2^2 + epsilon) = |u(q)^top tilde(H)(q) u(q)|, $ <eq:curv-proxy>
where $tilde(g)(q) = s dot.o g_(op("bf16"))(q)$ is the whitened `bf16`-quantized gradient and $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + epsilon)$ is its unit-normalized direction ($epsilon = 10^(-12)$).
Because $g_(op("bf16"))(q)$ is piecewise-constant, its classical Jacobian is zero almost everywhere and undefined on quantization boundaries; instead, $tilde(H)(q) u(q) := s dot.o (nabla^2 U(op("cast")_(op("bf16"))(q))(s dot.o u(q)))$ denotes the directional Hessian-vector product of the smooth potential $U$ evaluated at the `bf16`-quantized position $op("cast")_(op("bf16"))(q)$ along the whitened direction $s dot.o u(q)$, implemented in JAX via a forward-mode JVP with straight-through `astype` tangent propagation.
If any entry of $g_(op("bf16"))(q)$ or the JVP is non-finite, we set $sigma_(op("curv"))(q) = infinity$.
Normalizing $u(q)$ before the JVP prevents overflow or underflow while preserving the Rayleigh quotient.
As a heuristic routing rule, @eq:curv-proxy has a known blind spot: whenever $nabla U(q)$ is nearly orthogonal to a stiff eigenspace (for example near a mode or saddle), or when opposite-sign eigenvalues cancel on an indefinite Hessian, the single directional quotient can underestimate the largest eigenvalue $lambda_(max)$.
Exact target invariance never requires $sigma_(op("curv"))$ to bound $lambda_(max)$; it relies solely on $sigma_(op("curv"))(q)$ depending on position $q$ alone (hence being $F$-invariant).
Because $sigma_(op("curv"))(q)$ carries physical squared-frequency units ($omega^2$), it aligns with the explicit velocity-Verlet stability scale $h^2 omega^2 < 4$. We apply a Verlet curvature stability floor $tau_1 = max(q_(0.90)(sigma_(op("curv"))), 2 / h_(op("fast"))^2)$ for Tier 1 and $tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ for Tier 2 during Phase-1 planning (using $q_(0.80)$ and capped $h_(op("fast")) = min(1.5 h_(op("bulk")), 0.22)$ on the 100D Gaussian).

In a 2-tier scheme (`bf16` leapfrog $arrow.r$ `fp64` Krylov-Magnus), every state that leaves the `bf16` fast set (even one failing only due to `bf16` rounding error or moderate curvature) pays $m$ Lanczos HVPs and auxiliary-anchor variance.
To avoid this waste without sacrificing exact invariance, we introduce two flip-symmetric admission predicates $A_1, A_2 : RR^(2 d) times RR^(2 d) -> {0, 1}$:
$ A_k(z, z') := ind[op("finite")(z, z') and max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) <= tau_k and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_k], quad k in {1, 2}. $ <eq:guard>
Because $sigma_(op("curv"))$ depends strictly on position $q$ (never on $p$) and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$, both predicates are strictly flip-symmetric:
$ A_k(z, z') = A_k(F(z'), F(z)) quad forall z, z' in RR^(2 d), quad k in {1, 2}. $ <eq:guard-sym>
Note that while $sigma_(op("curv"))$ is position-only, $A_k(z, z')$ depends on both $q$ and $p$ through the trial endpoint $z' = Phi_k(z)$ and its energy error.
Let $Phi_1 = Phi_(op("fast"))$ be the Tier-1 `bf16`-force / `fp64`-state leapfrog map ($h_(op("fast")), n_(op("fast"))$) and $Phi_2 = Phi_(op("mid"))$ be the Tier-2 exact `fp64` leapfrog map ($h_(op("mid")), n_(op("mid"))$).
We partition phase space disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$:
$ cal(F)_1 := {z : A_1(z, Phi_1(z)) = 1}, quad cal(F)_2 := {z in cal(F)_1^c : A_2(z, Phi_2(z)) = 1}, quad cal(S) := (cal(F)_1 union cal(F)_2)^c. $ <eq:partition>

#theorem(title: "Recursive Nested Closure")[
  Let $Phi_1, dots, Phi_(K-1)$ be Lebesgue measure-preserving, $F$-reversible maps on $RR^(2 d)$ with flip-symmetric predicates $A_1, dots, A_(K-1)$, and define recursively $cal(F)_k := {z in.not union.big_(j < k) cal(F)_j : A_k(z, Phi_k(z)) = 1}$.
  Then in exact arithmetic, for every tier $k in {1, dots, K-1}$ and every state $z in cal(F)_k$, the time-reversed image $w = F(Phi_k(z))$ automatically satisfies $A_k(w, Phi_k(w)) = 1$.
  Consequently:
  1. For Tier 1 ($k = 1$), $cal(F)_1$ is strictly closed under $F compose Phi_1$: $w in cal(F)_1$ holds automatically with *zero* reverse checks.
  2. For Tier $k >= 2$, verifying $w in cal(F)_k$ reduces to checking only the lower-tier exclusion $w in.not union.big_(j < k) cal(F)_j$, with *zero* reverse evaluations of $Phi_k$.
] <thm:closure>

#proof[
  Let $z in cal(F)_k$ and $w = F(Phi_k(z))$.
  Because $Phi_k$ is $F$-reversible ($F compose Phi_k compose F = Phi_k^(-1)$ by Proposition 1 for `bf16`-force Verlet and standard symmetry for `fp64` Verlet), we have
  $ Phi_k(w) = Phi_k(F(Phi_k(z))) = F(Phi_k^(-1)(Phi_k(z))) = F(z). $
  Applying flip-symmetry @eq:guard-sym of $A_k$ yields
  $ A_k(w, Phi_k(w)) = A_k(F(Phi_k(z)), F(z)) = A_k(z, Phi_k(z)) = 1. $
  For $k = 1$, there are no lower tiers, so $w in cal(F)_1$ immediately.
  For $k >= 2$, by definition $w in cal(F)_k$ holds if and only if $A_k(w, Phi_k(w)) = 1$ and $w in.not union.big_(j < k) cal(F)_j$; since the first condition is already guaranteed, checking $w in.not union.big_(j < k) cal(F)_j$ is both necessary and sufficient.
]

In IEEE-754 `fp64`, rounding error $F compose Phi_k compose F compose Phi_k(z) = z + O(epsilon_(op("mach")))$ can flip an indicator $A_k$ on an $O(epsilon_(op("mach")))$-measure boundary layer; away from that layer, Theorem 1 has three computational consequences for our $K = 3$ cascade:
First, Tier 1 ($cal(F)_1$) requires *zero reverse checks* and accepts with the `fp64` ratio $min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z')))$.
Second, Tier 2 ($cal(F)_2$) handles `bf16` rounding failures and moderate-curvature states using $(n_(op("mid")) + 1)$ `fp64` gradients, zero Krylov HVPs, and zero anchor variance (in addition to its guard probes and any rejected Tier-1 trial trajectory), checking only $w in.not cal(F)_1$ (which short-circuits with zero reverse `bf16` integrations whenever $sigma_(op("curv"))(q') > tau_1$).
Third, both Tier 1 and Tier 2 short-circuit *before* running leapfrog whenever $sigma_(op("curv"))(q) > tau_k$ (since $max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) > tau_k$ guarantees $A_k = 0$ identically), routing genuinely extreme-stiffness states straight to Tier-3 Krylov-Magnus with zero wasted leapfrog evaluations.

== Midpoint-Targeted Auxiliary-Anchor Shifted Krylov-Magnus

When $z in cal(S)$, linearizing the Hessian around the start point $q$ breaks time-reversibility, while linearizing around an implicit midpoint breaks unit-Jacobian volume preservation.
We avoid both errors by introducing a stochastic auxiliary anchor $a in RR^d$ on an extended state space $(z, a)$, following the involutive MCMC framework @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating.
Freezing a single anchor $a$ over the macro-segment yields a constant-coefficient linear operator (a single-point midpoint Magnus approximation @magnus1954exponential @blanes2009magnus) integrated analytically inside symmetric Strang splitting.

*Step 1: Flip-antisymmetric midpoint anchor with Phase-1 width calibration.*
Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2). $ <eq:anchor-mean>
Here the displacement from $q$ is odd in $p$ and bounded by $R = 3 sqrt(d)$. Choosing $c_a approx 1/2 n_(op("stiff")) h_(op("stiff"))$ places $mu_a(q, p)$ near the trajectory midpoint $q_(op("mid"))$ so that $mu_a(q', -p')$ and $mu_a(q, p)$ are aimed at the same region; exactness relies only on evaluating $log r(a | q', -p') - log r(a | q, p)$ in the MH ratio.
A fixed heuristic $sigma_a$ can be too narrow in strongly curved throats (inflating anchor-ratio variance) or too wide near the fast/stiff boundary (causing local Hessian mismatch and boundary bounces).
During Phase-1 planning, we evaluate four candidate widths $sigma_a in {0.75, 1.0, 1.5, 2.25} times max(n_(op("stiff")) h_(op("stiff")), 0.75)$ on 16 pilot states spanning the top quartile of $sigma_(op("curv"))(q)$.
For each candidate, we run one Krylov-Magnus proposal per pilot state and maximize the pilot score $hat(alpha)_(op("stiff")) - op("bounce_rate") - 0.15 sqrt(op("Var")(op("clip")(log r_(op("ratio")))))$, where the pilot bounce term uses the sufficient endpoint condition $sigma_(op("curv"))(q') > tau$ and clips log ratios before computing variance; we then freeze the winning $sigma_a$ inside the immutable plan before Phase-2 sampling begins.
Because calibration uses only Phase-1 pilot draws and an independent planning PRNG key, Phase-2 invariance is preserved with zero adaptive bias.

*Step 2: Matrix-free positive-curvature Lanczos operator.*
Holding $a$ frozen, shift to canonical whitened coordinates $tilde(q) = s^(-1) dot.o (q - a)$ and $tilde(p) = s dot.o p$ (preserving $d q and d p = d tilde(q) and d tilde(p)$).
Run $m$ steps of Classical Gram-Schmidt (CGS) reorthogonalized Lanczos @lanczos1950iteration on the whitened `fp64` Hessian-vector product $tilde(H)(a) v = s dot.o (nabla^2 U_(op("fp64"))(a)(s dot.o v))$ (replacing non-finite HVP entries with zero), seeded deterministically from $v_1(a) = op("normalize")(s dot.o nabla U_(op("fp64"))(a))$ (falling back to $e_0$ if $norm(s dot.o nabla U_(op("fp64"))(a))_2 <= 10^(-12)$ or non-finite).
If lucky breakdown occurs at step $r <= m$ ($beta_r <= 10^(-10)$), remaining basis rows are zero-padded so the active Krylov subspace has orthonormal rank $r$.
Building the basis costs $m$ `fp64` HVPs, $O(m^2 d)$ CGS orthogonalization and Ritz-vector assembly work, an $O(m^3)$ dense $m times m$ tridiagonal eigensolve $T_m = U_m diag(lambda_1, dots, lambda_m) U_m^top$ @moler2003nineteen, and $O(m d + m^2)$ storage; once built, each modal application costs $O(m d)$.
We cap eigenvalues at $10^8$, set $omega_j = sqrt(max(lambda_j, 0))$, and define the active mode set $I_+ := {j : omega_j > omega_(min)}$ with $omega_(min) = 10^(-3)$:
$ tilde(A)_m^+(a) := sum_(j in I_+) omega_j^2 w_j w_j^top = W_m^top diag(omega_j^2 ind[j in I_+]) W_m, quad W_m := U_m^top Q_m^top. $ <eq:lanczos-op>

*Step 3: Exact Shifted-Oscillator Strang splitting.*
Let $tilde(g)_0 = s dot.o nabla U_(op("fp64"))(a)$ and project it onto the same active set $I_+$: $hat(g)_j = (W_m tilde(g)_0)_j ind[j in I_+]$, with shifts $d_j = hat(g)_j / omega_j^2$ for $j in I_+$ and $d_j = 0$ for $j in.not I_+$ (avoiding any $0/0$ division), and $tilde(g)_(parallel) = W_m^top hat(g)$.
Split the whitened `fp64` Hamiltonian algebraically into a shifted harmonic oscillator and a smooth residual using the identical active operator @eq:lanczos-op:
$ tilde(H)(tilde(q), tilde(p)) = underbrace(1/2 norm(tilde(p))_2^2 + 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) + tilde(g)_(parallel)^top tilde(q), tilde(H)_0(tilde(q), tilde(p); a)) + underbrace(U_(op("fp64"))(a + s dot.o tilde(q)) - 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) - tilde(g)_(parallel)^top tilde(q), tilde(R)(tilde(q); a)). $ <eq:km-split>
Each Krylov-Magnus step of size $h_(op("stiff"))$ applies symmetric Strang splitting @strang1968construction @hairer2006geometric: a residual half-kick on $tilde(p)$ using $-nabla_(tilde(q)) tilde(R)(tilde(q); a)$, an exact analytical exponential flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ via closed-form $cos(omega_j h_(op("stiff")))$ and $sin(omega_j h_(op("stiff")))$ rotations on $(c_(q,j) + d_j, c_(p,j))$ for active modes $j in I_+$ plus free drift on inactive modes ($j in.not I_+$) and on the orthogonal complement, and a second residual half-kick.
Repeating for $n_(op("stiff"))$ steps and mapping back via $(q, p) = (a + s dot.o tilde(q), s^(-1) dot.o tilde(p))$ defines the macro-map $Phi_(op("KM"))(dot ; a)$.

#theorem(title: "Skew-Detailed Balance, Target Invariance, and Zero Lanczos Truncation Bias")[
  In exact arithmetic, for any frozen anchor $a in RR^d$, the Shifted Krylov-Magnus integrator $Phi_(op("KM"))(dot ; a)$ satisfies $tilde(H)_0 + tilde(R) equiv tilde(H)$ (zero Lanczos truncation bias at the invariant-law level), $|det nabla_z Phi_(op("KM"))(z; a)| equiv 1$, and $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.
  Define the unified involutive MH kernel $B$ that proposes $T(z) = F(Phi_k(z))$ on $cal(F)_k$ ($k in {1, 2}$) and $T_a(z) = F(Phi_(op("KM"))(z; a))$ on $cal(S)$ with acceptance probability
  $ alpha_(op("stiff"))(z -> z'; a) = ind[w in cal(S)] dot min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z') + log r(a | w) - log r(a | z))), $ <eq:stiff-mh>
  where $z' = Phi_(op("KM"))(z; a)$ and $w = F(z')$, staying at $z$ on rejection.
  Then:
  1. $B$ satisfies *ordinary detailed balance* with respect to $pi(z) prop exp(-H_(op("fp64"))(z))$.
  2. Applying the momentum flip $F$ after $B$ (accepting $Phi(z)$ and bouncing to $F(z)$ on rejection) yields a *skew-reversible* kernel $K_(op("MH")) = F B$ satisfying modified detailed balance $pi(d z) K_(op("MH"))(z, d z') = pi(d z') K_(op("MH"))(F(z'), F(d z))$ and preserving $pi(z)$.
  3. Composing $K_(op("MH"))$ with Ornstein-Uhlenbeck (OU) partial momentum refreshment $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ ($xi ~ Normal(0, I_d)$) preserves $pi(z)$ identically (stationarity of Algorithm 1).
] <thm:km-exact>

#proof[
  *Zero Lanczos truncation bias.*
  In @eq:km-split, the exact same active operator $tilde(A)_m^+(a)$ (with $omega_j^2$ masked to $0$ for $j in.not I_+$) and linear shift $tilde(g)_(parallel)$ are added to $tilde(H)_0$ and subtracted from $tilde(R)$, so $tilde(H)_0 + tilde(R) equiv tilde(H)$ holds identically for every $m >= 1$ and regardless of whether Lanczos converges or encounters lucky breakdown at reduced active rank $r <= m$.
  Uncaptured low-curvature, non-positive, or inactive modes remain inside $tilde(R)$ and are integrated by the outer kicks; any splitting error is corrected at the invariant-law level by the `fp64` endpoint MH ratio.

  *Unit Jacobian and $F$-reversibility at fixed $a$.*
  Because $a$ is frozen across all $n_(op("stiff"))$ substeps, $W_m$, $Omega$, $I_+$, and $hat(g)$ are constants.
  The residual kick shifts $tilde(p)$ by a function of $tilde(q)$ alone (symplectic, unit Jacobian, $F$-reversible).
  On the reduced active orthonormal basis of rank $r <= m$ (with zero-padded inactive rows contributing zero projection and free drift), the exact flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ consists of $2 times 2$ symplectic rotations with determinant $cos^2(omega_j h) + sin^2(omega_j h) = 1$ on each active mode $j in I_+$ and unit-Jacobian free drift on the inactive modes and orthogonal complement; reversing $tilde(p)$ reverses the flow identically.
  Since the whitened change of variables is canonical ($det(s^(-1)) det(s) = 1$), the palindromic Strang composition satisfies $|det nabla_z Phi_(op("KM"))(z; a)| equiv 1$ and $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.

  *Ordinary detailed balance of $B$, skew-detailed balance of $F B$, and stationarity.*
  The phase space partitions disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$.
  On $cal(F)_1$, Theorem 1 guarantees $w = T_1(z) = F(Phi_1(z)) in cal(F)_1$ whenever $z in cal(F)_1$, so the accepted flux of $B$ on $cal(F)_1$ has symmetric graph measure $ind[z in cal(F)_1] ind[w in cal(F)_1] min(pi(z), pi(w)) delta_(T_1(z))(d w) d z$.
  On $cal(F)_2$, Theorem 1 guarantees $A_2(w, Phi_2(w)) = 1$ for $w = T_2(z) = F(Phi_2(z))$, so multiplying the `fp64` MH ratio by $ind[w in.not cal(F)_1]$ yields the symmetric accepted flux $ind[z in cal(F)_2] ind[w in cal(F)_2] min(pi(z), pi(w)) delta_(T_2(z))(d w) d z$.
  On $cal(S) = (cal(F)_1 union cal(F)_2)^c$, augment $z$ with $a ~ r(a | z)$ and define the deterministic involution $Psi(z, a) = (T_a(z), a) = (w, a)$.
  Because $Phi_(op("KM"))(dot ; a)$ is volume-preserving and $F$-reversible at fixed $a$, $Psi compose Psi = op("id")$ and $|det nabla_(z, a) Psi| = 1$.
  Under acceptance probability @eq:stiff-mh with $ind[w in cal(S)] = ind[w in.not cal(F)_1 and w in.not cal(F)_2]$, the accepted flux on the extended space is
  $ ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)) delta_(T_a(z))(d w) d z d a, $
  which is symmetric in $(z, w)$ for every $a$.
  Integrating over $a in RR^d$ yields a symmetric marginal transition kernel $B$ on $RR^(2 d)$ with zero probability mass crossing between $cal(F)_1$, $cal(F)_2$, and $cal(S)$ during the MH step, so $B$ satisfies ordinary detailed balance with respect to $pi(z)$.
  Applying the momentum flip $F$ to the output of $B$ (yielding $(q', p')$ on accept and $(q, -p)$ on reject, the persistent-momentum bounce @horowitz1991generalized) preserves $pi(z)$ because $F$ is a $pi$-preserving involution, and satisfies modified (skew) detailed balance.
  Finally, composing $F B$ with the exact OU transition for $Normal(0, M)$ preserves $pi(q) Normal(p | 0, M)$ identically (note that the full persistent-momentum + OU chain is stationary and skew-reversible, not ordinarily reversible).
]

*Irreducibility and cross-boundary mixing.*
Because zero probability mass crosses between $cal(F)_1$, $cal(F)_2$, and $cal(S)$ during a single deterministic MH step $F B$, transitions between the corresponding position regions $Q_1 = {q : sigma_(op("curv"))(q) <= tau_1}$, $Q_2 without Q_1$, and $Q_2^c$ occur exclusively through OU momentum refreshment ($rho in [0, 1)$).
Refreshing $p$ at a fixed position $q$ changes the trial endpoint $Phi_k(q, p)$ and its energy error, moving $(q, p)$ across tier membership boundaries so the next step can enter a neighboring spatial region.
Irreducibility therefore requires non-degenerate momentum refreshment ($rho < 1$) and positive overlap of the refreshed momentum distribution across tier boundaries; narrow transition strips can produce high boundary bounce rates, as observed in our sensitivity grid below.

*Curvature short-circuiting.*
Both forward evaluations and reverse membership checks short-circuit before integrating: if $sigma_(op("curv"))(q) > tau_1$, Tier 1 is skipped with zero `bf16` steps; if $sigma_(op("curv"))(q) > tau_2$, Tier 2 is also skipped with zero `fp64` leapfrog steps, routing extreme-stiffness states directly to Tier-3 Krylov-Magnus.
Symmetrically, a reverse endpoint $q'$ with $sigma_(op("curv"))(q') > tau_k$ certifies $w in.not cal(F)_k$ with zero reverse integrations.

#algorithm(title: "Single Step of 3-Tier Spatial-JIT Krylov-Magnus Mixed-Precision HMC")[
  *Input:* Current `fp64` state $z = (q, p)$, frozen Phase-1 plan $(s, h_(op("fast")), n_(op("fast")), h_(op("mid")), n_(op("mid")), h_(op("stiff")), n_(op("stiff")), m, tau_1, tau_2, Delta H_1, Delta H_2, c_a, R, sigma_a, rho)$.
  1. Compute $H_0 = H_(op("fp64"))(q, p)$ and $sigma_0 = sigma_(op("curv"))(q)$ via @eq:curv-proxy. Initialize `tier1_admitted = false`, `tier2_admitted = false`.
  2. *Tier 1 (`bf16` Fast Leapfrog, $cal(F)_1$):* If $sigma_0 <= tau_1$, run $z_1 = (q_1, p_1) = Phi_1(z)$ in `fp64` with `bf16` forces. If finite, $sigma_(op("curv"))(q_1) <= tau_1$, and $|H_(op("fp64"))(z_1) - H_0| <= Delta H_1$, set `tier1_admitted = true`, $(q', p') = z_1$, and $log alpha = min(0, H_0 - H_(op("fp64"))(z_1))$ (zero reverse check by Theorem 1). Otherwise fall through to Tier 2.
  3. *Tier 2 (`fp64` Mid Leapfrog, $cal(F)_2 subset.eq cal(F)_1^c$):* If not `tier1_admitted` and $sigma_0 <= tau_2$, run $z_2 = (q_2, p_2) = Phi_2(z)$ in `fp64`. If finite, $sigma_(op("curv"))(q_2) <= tau_2$, and $|H_(op("fp64"))(z_2) - H_0| <= Delta H_2$, set `tier2_admitted = true`, $(q', p') = z_2$, check only $w_2 = (q_2, -p_2) in.not cal(F)_1$ (short-circuited if $sigma_(op("curv"))(q_2) > tau_1$), and set $log alpha = min(0, H_0 - H_(op("fp64"))(z_2))$ if $w_2 in.not cal(F)_1$, else $-infinity$ (reverse-membership bounce; do not fall through). Otherwise fall through to Tier 3.
  4. *Tier 3 (`fp64` Shifted Krylov-Magnus, $cal(S) = (cal(F)_1 union cal(F)_2)^c$):* If not `tier1_admitted` and not `tier2_admitted`:
     a. Sample midpoint anchor $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$ via @eq:anchor-mean and build rank-$m$ operator $(W_m, Omega, I_+, hat(g))$ via $m$ CGS-reorthogonalized Lanczos HVPs at $a$.
     b. Integrate $z_s = (q_s, p_s) = Phi_(op("KM"))(z; a)$ in `fp64` via Shifted-Oscillator Strang splitting; compute $H_s = H_(op("fp64"))(z_s)$.
     c. *Reverse membership check:* Verify $w_s = (q_s, -p_s) in.not cal(F)_1$ and $w_s in.not cal(F)_2$ (short-circuited when $sigma_(op("curv"))(q_s) > tau_1$ or $tau_2$).
     d. Set $(q', p') = z_s$ and $log alpha = min(0, H_0 - H_s + log r(a | w_s) - log r(a | z))$ if $w_s in cal(S)$ and finite, else $-infinity$ (reverse-membership bounce).
  5. *Involutive MH + OU refreshment:* Accept $(q', p')$ with probability $exp(log alpha)$, else bounce to $(q, -p)$; refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

= Experimental Evaluation

We implement Algorithm 1 in `fp64`-enabled JAX, strictly separating Phase-1 calibration from frozen Phase-2 execution.
Unless noted otherwise, the main benchmark runs on CPU JAX across 3 random seeds, 4 parallel chains, and 400 post-warmup macro-steps per seed; the boundary stress test uses 128 exact-start chains for 40 steps; and the BlackJAX NUTS reference comparison uses 1 seed, 4 chains, and 480 post-warmup draws.

== Benchmark Targets and Baselines

We evaluate six targets spanning localized funnel stiffness, curved ridges, hierarchical shrinkage, uniform global ill-conditioning, and extreme-stiffness oscillation:
- *Neal's Funnel (10D)* @neal2003slice: $v ~ Normal(0, 9)$, $x_j | v ~ Normal(0, e^v)$, with exponential curvature growth in the neck $v < 0$.
- *Stiff Quartic Funnel (12D)*: $v ~ Normal(0, 4)$, anisotropic $z_j | v ~ Normal(0, s_j^2 e^v)$ with $s_j in [0.025, 1.0]$ (condition number $1600$ at $v = 0$) composed with a volume-preserving shear $x_1 = z_1 + 0.35 z_2^2$ so the stiff subspace rotates continuously. Exact analytical sampling is available via the inverse shear.
- *Rosenbrock (10D)* @pagani2022ndim: five independent curved banana pairs (with nonlinear dependence within each pair) at stiffness $b = 25$.
- *Eight Schools (10D)* @rubin1981estimation: non-centered hierarchical normal model in Table 1 (scored against a 400-step `fp64` HMC reference; Table 4 evaluates both centered and non-centered `posteriordb` models against reference posterior moments).
- *Ill-Conditioned Gaussian (100D)*: dense random orthogonal rotation with eigenvalues spaced geometrically from $10^(-2)$ to $10^2$ ($kappa = 10^4$ globally everywhere).
- *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*: three independent Gaussian stiff modes with standard deviations $(10^(-3), 2 times 10^(-3), 5 times 10^(-3))$ ($lambda_(max) = 10^6$) and nine smooth $O(1)$ modes with a volume-preserving quadratic shear acting on the smooth block, mixed by a dense deterministic orthogonal matrix $R in O(12)$. Every coordinate has $O(1)$ marginal variance ($approx 0.75$), so diagonal preconditioning cannot remove the stiffness and explicit leapfrog hits the stability barrier $h < 2 / sqrt(lambda_(max)) = 2 times 10^(-3)$. Exact analytical sampling is available via the inverse shear and $R^top$. Because the three stiff modes are globally constant-Hessian and decoupled from the smooth-block shear, dense-mass-matrix NUTS or global Exponential HMC @chao2015exponential could also solve this target; we use it to isolate stiff-mode exponential integration rather than spatially rotating stiff eigenspaces.

We compare four samplers sharing the same Phase-1 diagonal preconditioner $s$, OU momentum persistence $rho = 0.75$, and fixed macro-step structure ($n_(op("fast")) = 4$, $n_(op("mid")) = 3$, $n_(op("stiff")) = 4$, $Delta H_1 = Delta H_2 = 0.9$, $R = 3 sqrt(d)$, $omega_(min) = 10^(-3)$):
1. *Spatial-JIT 3-Tier KM-MP (Ours)*: recursive 3-tier cascade (`bf16` fast leapfrog $arrow.r$ `fp64` mid leapfrog with $h_(op("mid")) = 0.55 h_(op("fast")), tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ $arrow.r$ `fp64` Shifted Krylov-Magnus with $h_(op("stiff")) = 0.6 h_(op("fast"))$) using the 1-HVP curvature proxy @eq:curv-proxy, Phase-1 pilot-calibrated $sigma_a$, speculative fast step $1.25 h_(op("bulk"))$ (or $min(1.5 h_(op("bulk")), 0.22)$ with $tau_1$ floor at $q_(0.80)$ on the 100D Gaussian), and Krylov rank $m = 6$ for $d <= 20$ ($m = 10$ for $d = 100$). On the $kappa = 10^6$ oscillator, where Shifted Krylov-Magnus integrates the stiff modes analytically, we set $h_(op("stiff")) = 0.20$ while explicit leapfrog baselines run at their stability-safe step $h = 0.0015$.
2. *Standard `fp64` HMC*: fixed-step `fp64` velocity Verlet at $h_(op("bulk"))$ (billed $n + 1 = 5$ gradients per step without endpoint caching).
3. *2-Level Reversible Leapfrog*: a custom 2-level reversible step-halving `fp64` leapfrog baseline (not full WALNUTS or Modi et al.'s DR-HMC) that attempts a 4-step coarse trajectory at $1.25 h_(op("bulk"))$ (or $4 h_(op("CFL"))$ on the $kappa = 10^6$ oscillator) with energy guard $Delta H = 0.45$ (half of KM-MP's $0.9$) and falls back to 16 `fp64` sub-steps with reverse coarse verification upon guard violation.
4. *Pure `bf16`-Force HMC*: mixed-precision ablation using emulated `bf16` inner gradients with `fp64` state and MH endpoints, without Spatial-JIT deoptimization or Krylov-Magnus.

*Emulated `bf16` disclosure and modeled cost accounting.*
Our `bf16` benchmarks emulate quantized inputs and outputs on CPU (and T4 GPU) without custom Tensor Core `bf16` log-density kernels: `q` is cast to `bf16` and cast back to `fp64` before evaluating the target log-density, and the resulting gradient is cast to `bf16`.
Accordingly, `ESS/1kG` is a *modeled* `fp64`-equivalent gradient efficiency metric that weights each emulated `bf16` gradient or 1-HVP curvature probe at $0.25 times$ `fp64` and charges $1.0 times$ `fp64` for every Tier-2 leapfrog gradient, Lanczos HVP, and residual gradient (whereas unspecialized forward-over-reverse autodiff HVPs typically cost $2 times$ to $3 times$ a gradient).
We therefore report both modeled `ESS/1kG` and warm post-JIT CPU wall-clock time (averaged over seeds 1 and 2, dropping seed 0 JIT compilation).
For heavy-tailed funnels, Sliced Wasserstein Distance (SWD, averaged over 128 random unit projections) and energy distance are evaluated in smooth bijective $arcsinh$ coordinates so extreme-tail outliers do not mask finite-sample bias.

== Main Benchmark Results and Extreme-Stiffness Stress Test

#figure(
  image("../results/figures/fig1_efficiency.svg", width: 98%),
  caption: [Minimum split-ESS per 1,000 modeled `fp64`-equivalent gradient evaluations across all six targets (mean $plus.minus$ SD across 3 seeds, log scale). Spatial-JIT 3-Tier KM-MP outperforms 2-Level Reversible Leapfrog across every target ($2.52 times$ to $127.91 times$) and surpasses Standard `fp64` HMC on five of six targets (including $24.37 times$ on the $kappa = 10^6$ oscillator), while Pure `bf16`-Force HMC leads on all five standard targets under this modeled metric.],
) <fig:efficiency>

#figure(
  text(size: 7.3pt)[#include "../results/tables/table1_main_bench.typ"],
  caption: [Multi-seed benchmark results across all six targets (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps; Extreme-Stiff Osc. has $kappa = 10^6$). `Fast/Mid` shows the fraction of steps admitted to Tier 1 (`bf16` fast leapfrog) and Tier 2 (`fp64` mid leapfrog); the remainder enters Tier 3 (`fp64` Shifted Krylov-Magnus). `Bounce` is the fraction rejected by reverse tier guards; `ESS/1kG` uses modeled gradient weights (`0.25x` emulated `bf16`, `1.0x` `fp64`/HVP); `Wall (ms)` is post-JIT CPU execution time ($n = 2$ post-JIT seeds).],
) <tab:main-bench>

@fig:efficiency and @tab:main-bench show four main findings:

1. *Comparison against Standard `fp64` HMC and 2-Level Reversible Leapfrog on the five standard targets.*
   Under the modeled gradient metric, Spatial-JIT 3-Tier KM-MP beats 2-Level Reversible Leapfrog on all five standard targets ($2.52 times$ to $3.95 times$) and beats Standard `fp64` HMC on four of five, losing on Stiff Quartic Funnel ($2.06$ vs. $2.69$ ESS/1kG, though achieving lower SWD $0.127$ vs. $0.141$).
   Specifically, it reaches $2.25$ ESS/1kG on *Neal's Funnel (10D)* ($1.39 times$ Standard `fp64` HMC, $3.95 times$ 2-Level Rev. Leapfrog), $1.24$ on *Rosenbrock (10D)* ($1.57 times$ Standard `fp64` HMC, $2.76 times$ 2-Level Rev. Leapfrog), $192.92$ on *Eight Schools (10D)* ($2.26 times$ Standard `fp64` HMC, $3.36 times$ 2-Level Rev. Leapfrog), and $1.16$ on *Ill-Conditioned Gaussian (100D)* ($2.04 times$ Standard `fp64` HMC, $2.52 times$ 2-Level Rev. Leapfrog).
   Two caveats apply to these 400-step runs: four of the five standard targets exhibit small raw `Min-ESS` ($4.8$ to $12.7$ across 4 chains), which limits ranking precision and yields large seed-to-seed standard deviations; and 2-Level Reversible Leapfrog used a tighter energy guard ($Delta H = 0.45$ vs. $0.9$).
2. *Pure `bf16`-Force HMC beats 3-Tier KM-MP on all five standard targets.*
   Because Tier-3 Krylov-Magnus triggers rarely on the five standard targets ($0\%$ to $5\%$), Pure `bf16`-Force HMC avoids all guard probes and reverse checks, outperforming 3-Tier KM-MP by $1.69 times$ to $4.64 times$ in modeled ESS/1kG ($7.21$ vs. $2.25$ on Neal's Funnel, $9.56$ vs. $2.06$ on Stiff Quartic Funnel, $3.46$ vs. $1.24$ on Rosenbrock, $325.16$ vs. $192.92$ on Eight Schools, and $2.37$ vs. $1.16$ on 100D Gaussian) and by $7 times$ to $11 times$ in CPU wall time.
3. *In the extreme-stiffness regime ($kappa = 10^6$), explicit leapfrog and Pure `bf16` HMC stall while Shifted Krylov-Magnus integrates the stiff modes analytically.*
   On *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*, all explicit leapfrog samplers stall behind the stability barrier $h < 2 / sqrt(lambda_(max)) = 2 times 10^(-3)$: Standard `fp64` HMC gets only $4.0$ Min-ESS ($0.50$ ESS/1kG, SWD $0.699$), 2-Level Reversible Leapfrog gets $4.2$ Min-ESS ($0.10$ ESS/1kG, SWD $0.587$), and Pure `bf16`-Force HMC collapses to $0.19$ acceptance due to `bf16` cancellation on the $10^(-3)$-scale rotated modes (SWD $0.727$).
   In contrast, Spatial-JIT 3-Tier KM-MP detects $sigma_(op("curv"))(q) tilde 10^5$ to $10^6 >> tau_2$, short-circuits both leapfrog tiers on $100\%$ of steps, captures the three stiff modes with $m = 6$ Lanczos HVPs, and integrates them analytically at $h_(op("stiff")) = 0.20$. Computed from unrounded seed means ($12.29102$, $0.50431$, $0.09609$), it reaches $245.8$ Min-ESS ($61 times$ higher), $12.29$ ESS/1kG ($24.37 times$ Standard `fp64` HMC, $127.91 times$ 2-Level Reversible Leapfrog, $6.08 times$ Pure `bf16`-Force HMC), and $8 times$ lower SWD ($0.087$).
   Note that across these six benchmarks, the 3-tier cascade is not jointly exercised at high occupancy on a single target (Tier 3 runs $0\%$ to $5\%$ on the first five targets and $100\%$ on the oscillator).
4. *CPU wall-clock vs. accelerator cost.*
   Because our test machine runs CPU JAX without Tensor Cores, `jax.vmap` over `jax.lax.cond` executes all branches whenever any chain in a 4-chain batch deoptimizes, and `bf16` arithmetic is software-emulated.
   Post-JIT CPU wall-clock time is $24.7$ to $37.2$ ms on 10D to 12D targets ($267.0$ ms on 100D) for Spatial-JIT 3-Tier KM-MP versus $2.4$ to $59.1$ ms for fixed-step HMC.
   Realizing wall-clock speedups on GPU/TPU fleets requires native Tensor Core `bfloat16` log-density kernels plus chain-bucketing dispatch or finite-state-machine scheduling @dance2025efficiently to avoid warp divergence.

== Methodological Ablation: 3-Tier Cascade vs. 2-Tier Variants

To isolate the impact of the curvature proxy and Tier-2 mid leapfrog, we compare three variants across all five standard targets using identical random seeds and initializations:
(i) *2-Tier Grad-Norm + Fixed* (gradient-norm proxy $sigma_(op("grad"))$ with fixed $sigma_a$ and no Tier 2),
(ii) *2-Tier Curvature + Calibrated* (1-HVP Rayleigh curvature proxy $sigma_(op("curv"))$ sharing the 3-tier calibrated $sigma_a$, no Tier 2), and
(iii) *3-Tier Cascade (Ours)* (adding Tier-2 `fp64` mid leapfrog governed by Theorem 1).

#figure(
  image("../results/figures/fig4_proxy_ablation.svg", width: 98%),
  caption: [Three-way methodological ablation across all five standard targets (3-seed mean). Left: fraction of steps dispatched to Tier-3 Krylov-Magnus drops sharply under the 3-tier cascade, avoiding unnecessary Krylov HVPs. Right: relative modeled ESS per 1k `fp64`-equivalent gradients versus the 2-Tier Curvature + Calibrated ablation rises $1.68 times$ to $2.24 times$ on funnels, Eight Schools, and 100D Gaussian.],
) <fig:ablation>

#figure(
  text(size: 7.6pt)[#include "../results/tables/table3_proxy_ablation.typ"],
  caption: [Three-way ablation comparing 2-Tier Grad-Norm, 2-Tier Curvature + Calibrated Anchor, and 3-Tier Cascade (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps; modeled `ESS/1kG`).],
) <tab:ablation>

@fig:ablation and @tab:ablation quantify the progression from the 2-tier baseline to the 3-tier cascade:
- *1-HVP curvature proxy + anchor calibration (2-Tier)* cuts boundary bounces relative to Grad-Norm across four of five targets (e.g., $7.9% -> 1.9%$ on Neal's Funnel, $10.3% -> 4.1%$ on Eight Schools, $13.3% -> 7.6%$ on 100D Gaussian) and lifts modeled ESS/1kG by $1.81 times$ on Eight Schools and $2.30 times$ on 100D Gaussian.
- *Recursive 3-Tier Cascade* adds a second gain over 2-Tier Curvature + Calibrated: routing moderate-curvature and `bf16`-rounding states ($9\%$ to $21\%$ of steps) to 3-step `fp64` leapfrog instead of paying $m$ Lanczos HVPs and anchor variance lifts modeled ESS/1kG by $1.99 times$ on Neal's Funnel ($1.13 -> 2.25$, acceptance $0.76 -> 0.88$), $1.78 times$ on Stiff Quartic Funnel ($1.16 -> 2.06$, SWD $0.162 -> 0.127$), $2.24 times$ on Eight Schools ($85.97 -> 192.92$), and $1.68 times$ on 100D Ill-Conditioned Gaussian ($0.69 -> 1.16$). On Rosenbrock, modeled ESS/1kG changes only slightly ($1.23 -> 1.24$) and raw `Min-ESS` drops from $6.5$ to $5.4$, while SWD improves ($1.074 -> 0.964$).

== Exact-Start Stationarity Boundary Stress Test

To test empirically that the 3-tier nested cascade preserves target stationarity under frequent multi-tier visits, we initialize $128$ parallel chains from exact analytical draws of four exact-sampleable targets (three multiscale targets plus the $kappa = 10^6$ oscillator; the 100D Gaussian also admits exact sampling and was not included in this test) and run $40$ macro-steps with nested thresholds deliberately set to $tau_1 = q_(0.50)(sigma_(op("curv")))$ and $tau_2 = q_(0.80)(sigma_(op("curv")))$.
Note that terminal position marginals diagnose stationarity rather than distinguishing ordinary from skew-reversibility.
On the three multiscale targets, all three tiers are visited ($14\%$ to $30\%$ Tier 1, $41\%$ to $46\%$ Tier 2, $24\%$ to $45\%$ Tier 3), whereas the oscillator remains $100\%$ in Tier 3.
We compare terminal draws against fresh exact draws using mean/SWD tolerances (`SWD <= 0.55`, `max |mean diff| <= 0.55`, relaxed to `0.62`/`0.85` on Rosenbrock and `0.85` mean tolerance on Neal's Funnel) and a 199-replicate unbiased energy-distance permutation test (Monte Carlo resolution $1/200 = 0.005$), contrasted against a broken-guard negative control with reverse membership checks disabled on the three multiscale targets.

#figure(
  image("../results/figures/fig2_boundary_stress.svg", width: 96%),
  caption: [Exact-start stationarity stress test for the 3-tier cascade at nested thresholds $(tau_1, tau_2) = (q_(0.50), q_(0.80))$ plus the $kappa = 10^6$ oscillator. The exact reversible guard passes all four tested targets with permutation $p in [0.260, 1.000]$, whereas disabling reverse checks inflates energy distance $33 times$ on Neal's Funnel and fails on Stiff Quartic Funnel ($p = 0.005$).],
) <fig:stress>

#figure(
  text(size: 7.5pt)[#include "../results/tables/table2_stress_test.typ"],
  caption: [Exact-start stationarity stress test metrics ($128$ exact-start chains, $40$ macro-steps). In the recorded run, negative unbiased energy-distance U-statistics were clamped at $0.0$ before permutation comparison, producing $p = 1.000$ ties on Rosenbrock and Stiff Quartic Funnel (code has since been patched to permute the signed U-statistic).],
) <tab:stress>

As @fig:stress and @tab:stress show, the exact reversible 3-tier cascade passes the exact-start stationarity test on all four tested targets with permutation p-values of $0.345$ (Neal's Funnel), $1.000$ (Rosenbrock), $1.000$ (Stiff Quartic Funnel), and $0.260$ (Extreme-Stiffness Oscillator, $kappa = 10^6$).
As noted in the caption, clamping negative unbiased energy-distance U-statistics to $0.0$ in the recorded run created $p = 1.000$ ties when the observed U-statistic was non-positive.
For the broken-guard negative control, two of three tested targets still pass the finite-sample gate at 40 steps (Neal's Funnel: energy distance rises $33 times$ from $0.0012$ to $0.0398$ with $p = 0.095$; Rosenbrock: $p = 1.000$), while Stiff Quartic Funnel fails both the permutation test ($p = 0.005$, energy distance $0.1345$) and the mean-discrepancy tolerance ($0.635 > 0.55$, although `SWD = 0.291 < 0.55`).

== Hyperparameter Sensitivity Grid

We examine sensitivity to the Tier-1 curvature threshold $tau_1$ and the auxiliary anchor width $sigma_a$ by sweeping $tau_1$ across four pilot curvature quantiles (`p20`, `p50`, `p80`, `p95`) and scaling $sigma_a$ by $0.5 times$, $1.0 times$, and $2.0 times$ on Neal's Funnel (10D) under the 3-tier cascade (one seed per grid cell).

#figure(
  image("../results/figures/fig3_sensitivity_plateau.svg", width: 92%),
  caption: [Sensitivity of Min-ESS per 1k modeled gradients to pilot curvature quantile $tau_1$ and anchor width $sigma_a$ on Neal's Funnel (10D) under the 3-tier cascade (single seed per cell). Point size indicates Tier-1 fast-path fraction.],
) <fig:sensitivity>

@fig:sensitivity shows that efficiency varies substantially across the grid rather than forming a flat plateau: at anchor width multiplier $1.0 times$, modeled `ESS/1kG` across `p20`, `p50`, `p80`, `p95` is $1.74$, $1.28$, $0.85$, and $3.32$, with the dip at `p80` driven by a $49.6\%$ boundary bounce rate (`SWD = 0.762`, acceptance $0.461$).
At `p95`, doubling $sigma_a$ from $1.0 times$ to $2.0 times$ cuts modeled `ESS/1kG` roughly $3 times$ ($3.32 -> 1.14$).
Multi-seed replication across thresholds and anchor widths remains necessary to characterize sensitivity uncertainty cleanly.

== Reference Comparison Against Window-Adapted NUTS and `posteriordb`

To place our fixed-trajectory 3-tier sampler next to a tuned production baseline, we compare Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS @cabezas2024blackjax @hoffman2014nouturn (1 seed per target, 400 warmup steps, 480 post-warmup draws, 4 chains, `fp64`) on three multiscale targets from above and two hierarchical models from `posteriordb` @magnusson2025posteriordb: centered and non-centered Eight Schools @rubin1981estimation.
Both samplers are evaluated with the same split-chain ESS and $hat(R)$ diagnostics.
For the two `posteriordb` models, constrained draws are scored against the reference posterior means and standard deviations using maximum and root-mean-square standardized mean error (`Max z`, `RMS z`) and maximum relative standard-deviation error (`Max SD Err`).
*Setup asymmetry disclosure:* On the $kappa = 10^6$ oscillator, KM-MP was initialized from exact analytical draws with exact analytical diagonal variances and explicit overrides ($tau_1 = 50, tau_2 = 200, h_(op("stiff")) = 0.20, sigma_a = 1.5$), whereas BlackJAX NUTS started cold from $Normal(0, 0.5^2 I)$ and adapted from scratch.
In addition, KM-MP does not instrument NUTS-style leapfrog divergence counters (non-finite or high-energy proposals are rejected via MH), so `Div.` is reported as `--` for KM-MP in @tab:sota-pdb.

#figure(
  text(size: 6.7pt)[#include "../results/tables/table4_sota_posteriordb.typ"],
  caption: [Single-seed reference comparison of Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS (4 chains, 480 draws after 400 warmup steps, CPU JAX). Synthetic targets report `SWD` against exact draws; `posteriordb` models (`pdb`) report standardized mean errors (`Max z`, `RMS z`) and relative SD error (`Max SD Err`) against reference moments. `Div.` reports observed post-warmup leapfrog divergences for NUTS (`--` for KM-MP, which does not log NUTS divergences); `ESS/1kG` uses modeled `fp64`-equivalent gradients for KM-MP and exact `fp64` gradients for NUTS; `Wall (s)` is total CPU wall time.],
) <tab:sota-pdb>

@tab:sota-pdb separates two regimes and highlights trade-offs in both accuracy and wall time:
- *Where window-adapted NUTS excels.* On moderately conditioned targets, NUTS uses dynamic U-turn trajectories to earn higher raw `Min-ESS` per draw on Neal's Funnel ($61.3$ vs. $28.9$, lower SWD $0.279$ vs. $0.354$) and non-centered Eight Schools ($895.8$ vs. $607.8$), and achieves nearly $2 times$ lower SWD on Stiff Quartic Funnel ($0.084$ vs. $0.158$). On non-centered Eight Schools, both samplers match `posteriordb` reference means to within $0.035$ posterior SD (`RMS z` $0.020$ vs. $0.019$, zero NUTS divergences), while KM-MP reaches $1.88 times$ higher modeled gradient efficiency ($105.12$ vs. $55.77$ ESS/1kG). On centered Eight Schools, NUTS achieves tighter moment errors (`Max z` $0.075$ vs. $0.164$, `Max SD Err` $0.041$ vs. $0.177$) by building longer trajectories, at the cost of $62$ post-warmup divergences ($3.2%$ of draws). Moreover, in single-seed CPU wall time (`Wall (s)`), BlackJAX NUTS is slightly faster than KM-MP on all five targets (e.g., $4.69$ s vs. $4.95$ s on the oscillator, $7.33$ s vs. $8.12$ s on centered Eight Schools).
- *Where Spatial-JIT 3-Tier KM-MP reduces stiff-regime gradient evaluations.* On the $kappa = 10^6$ Extreme-Stiffness Oscillator (under the exact-start vs. cold-start asymmetry noted above), NUTS requires $1.95 times 10^6$ total gradient evaluations to reach $120.0$ Min-ESS ($0.0614$ ESS/1kG, SWD $0.107$, zero divergences). Spatial-JIT 3-Tier KM-MP integrates the stiff modes analytically in $2.40 times 10^4$ modeled gradients, reaching $356.6$ Min-ESS, $14.86$ ESS/1kG ($241.84 times$ higher from unrounded JSON values), and lower SWD ($0.080$). On Stiff Quartic Funnel, NUTS drops to $13.1$ Min-ESS ($hat(R) = 1.131$, $0.253$ ESS/1kG, $1$ divergence), whereas KM-MP reaches $48.3$ Min-ESS ($hat(R) = 1.031$, $6.37$ ESS/1kG, $25.22 times$ higher from unrounded values) with worse SWD ($0.158$ vs. $0.084$). On centered Eight Schools, KM-MP delivers $4.02 times$ higher modeled gradient efficiency ($5.68$ vs. $1.41$ ESS/1kG).
- *Preliminary T4 GPU cold-start timing check.* We also ran a sequential JIT-warmed timing check on a dedicated NVIDIA T4 (16 GB) GPU (recorded in `papers/results/colab_walltime_bench.json`). Unlike the CPU Table 4 run, the T4 script initialized both samplers cold from $Normal(0, 0.5^2 I)$ with uncalibrated unit diagonal covariance (`cov_diag = 1`) and unmatched budgets (480 sampling steps for KM-MP vs. 200 warmup plus 200 sampling steps for NUTS). Under that cold-start, uncalibrated setup on the $kappa = 10^6$ oscillator, KM-MP ran in $0.44$ s with only $3.2$ Min-ESS ($7.2$ ESS/s) versus $356.6$ Min-ESS in the exact-initialized CPU run, while NUTS ran in $53.30$ s with $18.1$ Min-ESS ($0.3$ ESS/s); on centered Eight Schools, KM-MP ran in $0.50$ s ($3.3$ Min-ESS, $6.6$ ESS/s) while NUTS ran in $3.93$ s ($67.8$ Min-ESS, $17.3$ ESS/s). Matched-initialization, multi-seed GPU throughput benchmarks remain future work.

Because Spatial-JIT 3-Tier KM-MP uses fixed macro-segment lengths rather than dynamic U-turn trees, combining its 3-tier integrator with dynamic trajectory-length adaptation remains an open direction for moderate-stiffness models.

= Discussion and Limitations

*When heterogeneous 3-tier switching helps.*
Across multiscale targets, the Recursive Nested Closure Theorem separates three regimes while preserving exact target invariance in exact arithmetic. Smooth regions run in `bf16`-force / `fp64`-state leapfrog with zero reverse checks, and moderate-curvature or `bf16`-rounding regions fall back to `fp64` leapfrog without paying Lanczos HVPs or anchor variance. Genuinely stiff regimes ($lambda_(max) tilde 10^5$ to $10^6$) short-circuit both leapfrog tiers and integrate stiff modes analytically via Shifted Krylov-Magnus ($m$ HVPs, $O(m^2 d + m^3)$ basis assembly, and $O(m d)$ modal application), avoiding the $O(sqrt(lambda_(max)))$ stability barrier of explicit leapfrog as well as the $O(d^3)$ dense metric cost of RMHMC @girolami2011riemann @betancourt2013general.

*Limitations.*
First, Pure `bf16`-Force HMC beats Spatial-JIT 3-Tier KM-MP on *all five standard targets* (including Neal's Funnel, Stiff Quartic Funnel, Rosenbrock, Eight Schools, and 100D Gaussian) by $1.69 times$ to $4.64 times$ in modeled `ESS/1kG` and $7 times$ to $11 times$ in CPU wall time, because Tier 3 triggers rarely ($0\%$ to $5\%$) while guard probes add overhead. Once coupled extreme stiffness appears ($kappa = 10^6$), however, Pure `bf16`-Force HMC collapses to $0.19$ acceptance while the 3-tier cascade stays accurate and efficient.
Second, our `bf16` fast path emulates quantized inputs and outputs around an `fp64` log-density evaluation and reports a modeled cost metric ($0.25 times$ `bf16`, $1.0 times$ HVP); verifying genuine hardware speedups requires native Tensor Core `bfloat16` log-density kernels, empirical HVP cost profiling, and chain-bucketing dispatch or finite-state-machine scheduling @dance2025efficiently to remove `jax.vmap` / `lax.cond` branch divergence.
Third, the $kappa = 10^6$ oscillator has globally constant, decoupled Gaussian stiff modes (where dense-mass-matrix NUTS or global Exponential HMC would also work) and triggers Tier 3 on $100\%$ of steps; demonstrating all three tiers jointly active on a target with spatially rotating nonlinear stiff curvature, with matched cold-start initialization against dense-mass NUTS and longer chains ($"Min-ESS" >= 100$), remains important future work.
Fourth, Spatial-JIT KM-MP is a local geometric sampler; separated multimodal posteriors still require multi-chain initialization or tempering.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
