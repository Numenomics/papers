#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC",
  subtitle: "Beyond-Leapfrog Heterogeneous Switching with Exact Float64 Detailed Balance",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hamiltonian Monte Carlo (HMC) stalls on multiscale posteriors because a single global step size must resolve the stiffest neck of the density while wasting gradient evaluations across the smooth bulk.
    Recent locally adaptive samplers such as WALNUTS and Delayed-Rejection HMC reduce step sizes inside stiff regions, yet they stay within one integrator class (explicit leapfrog) and one floating-point precision (`fp64`).
    We introduce Spatial-JIT Krylov-Magnus Mixed-Precision HMC, a reversible 3-tier cascade sampler that switches both arithmetic precision and integrator class across phase space while preserving the exact `fp64` target density.
    Using two nested, position-only, flip-symmetric 1-HVP Rayleigh-quotient curvature guards $A_1, A_2$, the sampler partitions phase space into a smooth Fast Set $cal(F)_1$ (`bf16`-force / `fp64`-state leapfrog), a moderate-curvature or precision-limited Mid Set $cal(F)_2 subset.eq cal(F)_1^c$ (`fp64` leapfrog), and a genuinely stiff complement $cal(S) = (cal(F)_1 union cal(F)_2)^c$ integrated by a local, matrix-free $O(m d)$ Shifted Krylov-Magnus exponential integrator in `fp64` around a pilot-calibrated midpoint anchor.
    We prove three exactness results: unit-Jacobian reversibility of `bf16`-force / `fp64`-state shears, the *Recursive Nested Closure Theorem* guaranteeing zero reverse-check overhead on $cal(F)_1$ and only a lower-tier $w in.not cal(F)_1$ check on $cal(F)_2$, and exact extended-space detailed balance with zero Lanczos truncation bias on $cal(S)$.
    Across six multiscale and stiff benchmarks, the 3-tier cascade lifts minimum ESS per 1,000 `fp64`-equivalent gradients by $1.68 times$ to $2.24 times$ over the 2-tier ablation on funnels, Eight Schools, and 100D Gaussian, beats reversible adaptive leapfrog by $2.5 times$ to $4.0 times$ across all five standard targets, passes exact-start invariance permutation tests on all four exact-sampleable targets ($p in [0.260, 1.000]$), and gains $24.6 times$ in efficiency over Standard `fp64` HMC ($123 times$ over adaptive leapfrog) with $8 times$ lower SWD on an extreme-stiffness ($kappa = 10^6$) rotated nonlinear oscillator where explicit leapfrog stalls.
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

Hierarchical Bayesian models such as Neal's funnel @neal2003slice, centered Eight Schools @rubin1981estimation, curved Rosenbrock ridges @pagani2022ndim, and stiff differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb have local curvature that varies by several orders of magnitude across the typical set.
Standard Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc and the No-U-Turn Sampler (NUTS) @hoffman2014nouturn rely on a single global step size $h$.
To avoid numerical divergence in the stiffest region of local condition number $kappa$, explicit velocity Verlet must shrink $h$ proportionally to $kappa^(-1/2)$ everywhere, spending most of its gradient budget crawling through well-conditioned regions.

Recent work has addressed multiscale geometry by adapting the leapfrog step size locally along each trajectory.
Within-Orbit Adaptive Leapfrog NUTS (WALNUTS) @bou-rabee2026walnuts @bourabee2025walnuts and locally adaptive HMC @tran2026locally shrink the step size dyadically inside macro-intervals and enforce reversibility through forward-backward step-size checks or Gibbs Self-Tuning (GIST) weights @bou-rabee2026gist @bou-rabee2024localgist.
Delayed-Rejection HMC (DR-HMC) @modi2024delayed and DR-G-HMC @turok2024sampling fall back to finer leapfrog step sizes after a proposal is rejected.
These methods share two structural constraints.
First, they stay inside a single integrator class (explicit leapfrog), so entering a stiff funnel throat still demands $O(kappa^(1/2))$ sub-steps.
Second, they run every force evaluation in homogeneous full precision (`fp64` or `fp32`), even across flat regions where reduced-precision forces suffice.

A parallel line of research attacks linear stiffness with exponential integrators @hochbruck2010exponential @blanes2009magnus or position-dependent Riemannian metrics @girolami2011riemann @betancourt2013general.
Exponential HMC @chao2015exponential splits the potential using a single global Gaussian approximation, which fails when stiff directions rotate or change scale locally.
Riemannian Manifold HMC (RMHMC) @girolami2011riemann and SoftAbs @betancourt2013general adapt the metric continuously, at an $O(d^3)$ dense factorization cost per step.
Meanwhile, hardware-aware MCMC studies @sountsov2024running @hoffman2021chees warn that `bfloat16` arithmetic inside leapfrog steps degrades energy conservation. Recent mixed-precision bounds @solinas2026neural analyze asymptotic bias in discrete Metropolis-Hastings; they do not construct exact `fp64`-invariant continuous HMC kernels.

Our sampler extends WALNUTS beyond leapfrog by combining heterogeneous precision with a recursive 3-tier deoptimization cascade.
Instead of shrinking a scalar leapfrog step size in `fp64`, it partitions phase space disjointly into a smooth Fast Set $cal(F)_1$, a moderate-curvature Mid Set $cal(F)_2 subset.eq cal(F)_1^c$, and a genuinely stiff complement $cal(S) = (cal(F)_1 union cal(F)_2)^c$:
- On $cal(F)_1$, the sampler integrates canonical `fp64` coordinates $(q, p)$ using cheap `bfloat16` gradient evaluations (`bf16`-force / `fp64`-state shears) with zero reverse checks.
- On $cal(F)_2$, states that fail the `bf16` guard due to quantization error or moderate curvature take cheap `fp64` leapfrog steps, avoiding Lanczos Hessian-vector products (HVPs) and auxiliary-anchor variance while requiring only a single lower-tier reverse check $w in.not cal(F)_1$.
- On $cal(S)$, genuinely stiff states short-circuit both leapfrog tiers and deoptimize into a local, matrix-free $O(m d)$ Shifted Krylov-Magnus exponential integrator in `fp64`, built from $m$ Modified Gram-Schmidt Lanczos HVPs @lanczos1950iteration around a midpoint-targeted auxiliary anchor.

Preserving exact `fp64` detailed balance across all three tiers requires solving three problems: `bf16` rounding destroys leapfrog invertibility if applied to state updates; naive state-dependent regime switching breaks detailed balance across the smooth/stiff boundary; and position-dependent Krylov Hessians break both time-reversibility and unit-Jacobian volume preservation unless anchored on an extended space.
We solve all three problems with formal proofs and verify exact invariance empirically using start-invariance permutation stress tests.

#figure(
  table(
    columns: 6,
    align: (left, left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Method*], [*Adaptation*], [*Integrator*], [*Reversibility*], [*Precision*], [*Stiffness Cost*]),
    table.hline(stroke: 0.6pt),
    [WALNUTS @bou-rabee2026walnuts], [Dyadic micro-step $epsilon_i$], [Leapfrog only], [Backward micro-step check], [Homog. `fp64`], [$O(kappa^(1/2))$ sub-steps],
    [DR-HMC @modi2024delayed], [Rejection fallback], [Leapfrog only], [Delayed-rejection MH], [Homog. `fp64`], [Wasted coarse + fine],
    [Exp-HMC @chao2015exponential], [Static global split], [Global exponential], [Symmetric splitting], [Homog. `fp64`], [$O(d^3)$ global cov.],
    [RMHMC @girolami2011riemann], [Local metric $G(q)$], [Implicit leapfrog], [Fixed-point solves], [Homog. `fp64`], [$O(d^3)$ per step],
    [*Spatial-JIT 3-Tier KM-MP*], [*Nested 3-tier guards*], [*`bf16` LF $arrow.r$ `fp64` LF $arrow.r$ KM*], [*Recursive Closure*], [*`bf16` / `fp64`*], [*$O(m d)$ local HVPs*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning Spatial-JIT Krylov-Magnus Mixed-Precision HMC against direct multiscale and geometric HMC baselines. Unlike WALNUTS and DR-HMC, our sampler switches both integrator class and arithmetic precision while avoiding reverse checks on the fast path.],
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

#proposition(title: "Unit-Jacobian Reversibility of Mixed-Precision Shears")[
  Let $g_(op("bf16")) : RR^d -> RR^d$ be any deterministic map depending solely on position $q$.
  Then the `fp64` velocity Verlet composition $Phi_(op("fast"))$ in @eq:fast-verlet is volume-preserving and $F$-reversible:
  $ det nabla Phi_(op("fast"))(z) equiv 1, quad F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1) $
  up to `fp64` machine precision, even though $g_(op("bf16"))$ is piecewise-constant and non-differentiable almost everywhere.
] <prop:mp-shear>

#proof[
  Write one substep as $Phi_h = K_(h/2) compose D_h compose K_(h/2)$, where the kick map is $K_t(q, p) = (q, p - t g_(op("bf16"))(q))$ and the drift map is $D_h(q, p) = (q + h s^2 dot.o p, p)$.
  Each kick shifts $p$ by a function of $q$ alone, so $(K_t)^(-1) = K_(-t)$ holds identically in `fp64` arithmetic and the map preserves Lebesgue measure (by Fubini's theorem, translating $p$ at fixed $q$ has Jacobian determinant $1$ without requiring differentiability of $g_(op("bf16"))$).
  Similarly, $D_h$ shifts $q$ by a function of $p$ alone and preserves Lebesgue measure with $(D_h)^(-1) = D_(-h)$.
  For momentum reversal, $F compose K_t compose F(q, p) = (q, p + t g_(op("bf16"))(q)) = K_(-t)(q, p) = K_t^(-1)(q, p)$ and $F compose D_h compose F(q, p) = (q - h s^2 dot.o p, p) = D_h^(-1)(q, p)$.
  Because $Phi_h$ is palindromic, $F compose Phi_h compose F = K_(-h/2) compose D_(-h) compose K_(-h/2) = Phi_h^(-1)$.
  Induction over $n_(op("fast"))$ substeps gives $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$ and unit volume preservation.
]

Proposition 1 generalizes the surrogate-trajectory principle @rasmussen2003gaussian to quantized hardware oracles: because the Metropolis-Hastings (MH) ratio evaluates $H_(op("fp64"))$ at the trajectory endpoints, `bf16` quantization error affects only acceptance probability, never the invariant distribution.

== Recursive 3-Tier Curvature Guards and the Recursive Nested Closure Theorem

A naive gradient-norm stiffness proxy $sigma_(op("grad"))(q) = norm(s dot.o g_(op("bf16"))(q))_2$ conflates steep linear slopes in smooth tails with genuine high curvature, triggering false deoptimizations and boundary bounces even on well-conditioned densities.
To measure local curvature directly at $O(d)$ cost without touching momentum $p$, we define the *1-HVP Rayleigh-Quotient Curvature Proxy* in `bfloat16`:
$ sigma_(op("curv"))(q) := (|tilde(g)(q)^top tilde(H)(q) tilde(g)(q)|) / (norm(tilde(g)(q))_2^2 + epsilon) = |u(q)^top tilde(H)(q) u(q)|, $ <eq:curv-proxy>
where $tilde(g)(q) = s dot.o g_(op("bf16"))(q)$ is the whitened `bf16` gradient, $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + epsilon)$ is its unit-normalized direction ($epsilon = 10^(-12)$), and $tilde(H)(q) u(q) = s dot.o (nabla g_(op("bf16"))(q)(s dot.o u(q)))$ is evaluated via a single forward-mode directional Jacobian-vector product (JVP).
If any entry of $g_(op("bf16"))(q)$ or the JVP is non-finite, we set $sigma_(op("curv"))(q) = infinity$.
Normalizing $u(q)$ before the JVP prevents `bf16` overflow or underflow while computing the exact algebraic Rayleigh quotient.
Because $sigma_(op("curv"))(q)$ carries physical squared-frequency units ($omega^2$), it matches the explicit velocity-Verlet linear stability boundary $h^2 omega^2 < 4$. We therefore apply a Verlet curvature stability floor $tau_1 = max(q_(0.90)(sigma_(op("curv"))), 2 / h_(op("fast"))^2)$ for Tier 1 and $tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ for Tier 2 during Phase-1 planning.

In a 2-tier scheme (`bf16` leapfrog $arrow.r$ `fp64` Krylov-Magnus), every state that leaves the `bf16` fast set (even one failing only due to `bf16` rounding error or moderate curvature) pays $m$ Lanczos HVPs and auxiliary-anchor variance.
To eliminate this waste without sacrificing exact `fp64` detailed balance, we introduce two flip-symmetric admission predicates $A_1, A_2 : RR^(2 d) times RR^(2 d) -> {0, 1}$:
$ A_k(z, z') := ind[op("finite")(z, z') and max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) <= tau_k and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_k], quad k in {1, 2}. $ <eq:guard>
Because $sigma_(op("curv"))$ depends strictly on position $q$ (never on $p$) and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$, both predicates are strictly flip-symmetric:
$ A_k(z, z') = A_k(F(z'), F(z)) quad forall z, z' in RR^(2 d), quad k in {1, 2}. $ <eq:guard-sym>
Let $Phi_1 = Phi_(op("fast"))$ be the Tier-1 `bf16`-force / `fp64`-state leapfrog map ($h_(op("fast")), n_(op("fast"))$) and $Phi_2 = Phi_(op("mid"))$ be the Tier-2 exact `fp64` leapfrog map ($h_(op("mid")), n_(op("mid"))$).
We partition phase space disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$:
$ cal(F)_1 := {z : A_1(z, Phi_1(z)) = 1}, quad cal(F)_2 := {z in cal(F)_1^c : A_2(z, Phi_2(z)) = 1}, quad cal(S) := (cal(F)_1 union cal(F)_2)^c. $ <eq:partition>

#theorem(title: "Recursive Nested Closure")[
  Let $Phi_1, dots, Phi_(K-1)$ be volume-preserving, $F$-reversible maps on $RR^(2 d)$ with flip-symmetric predicates $A_1, dots, A_(K-1)$, and define recursively $cal(F)_k := {z in.not union.big_(j < k) cal(F)_j : A_k(z, Phi_k(z)) = 1}$.
  Then for every tier $k in {1, dots, K-1}$ and every state $z in cal(F)_k$, the time-reversed image $w = F(Phi_k(z))$ automatically satisfies $A_k(w, Phi_k(w)) = 1$.
  Consequently:
  1. For Tier 1 ($k = 1$), $cal(F)_1$ is strictly closed under $F compose Phi_1$: $w in cal(F)_1$ holds automatically with *zero* reverse checks.
  2. For Tier $k >= 2$, verifying $w in cal(F)_k$ reduces to checking only the strictly cheaper lower-tier exclusion $w in.not union.big_(j < k) cal(F)_j$, with *zero* reverse evaluations of $Phi_k$.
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

Theorem 1 has three immediate computational consequences for our $K = 3$ cascade:
First, Tier 1 ($cal(F)_1$) requires *zero reverse checks* and accepts with the exact `fp64` ratio $min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z')))$.
Second, Tier 2 ($cal(F)_2$) handles `bf16` rounding failures and moderate-curvature states at only $(n_(op("mid")) + 1)$ `fp64` gradients, zero HVPs, and zero anchor variance, checking only $w in.not cal(F)_1$ (which itself short-circuits with zero `bf16` integrations whenever $sigma_(op("curv"))(q') > tau_1$).
Third, both Tier 1 and Tier 2 short-circuit *before* running leapfrog whenever $sigma_(op("curv"))(q) > tau_k$ (since $max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) > tau_k$ guarantees $A_k = 0$ identically), routing genuinely extreme-stiffness states straight to Tier-3 Krylov-Magnus with zero wasted leapfrog evaluations.

== Midpoint-Targeted Auxiliary-Anchor Shifted Krylov-Magnus

When $z in cal(S)$, linearizing the Hessian around the start point $q$ breaks time-reversibility, while linearizing around an implicit midpoint breaks unit-Jacobian volume preservation.
We avoid both errors by introducing a stochastic auxiliary anchor $a in RR^d$ on an extended state space $(z, a)$, following the involutive MCMC framework @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating.

*Step 1: Flip-antisymmetric midpoint anchor with Phase-1 width calibration.*
Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2). $ <eq:anchor-mean>
Choosing $c_a approx 1/2 n_(op("stiff")) h_(op("stiff"))$ places $mu_a(q, p)$ near the trajectory midpoint $q_(op("mid"))$, so $mu_a(q', -p') approx q_(op("mid")) approx mu_a(q, p)$.
Consequently, the anchor density ratio $log r(a | q', -p') - log r(a | q, p)$ stays close to zero while the local Hessian is evaluated right at the midpoint of the stiff segment.
A fixed heuristic $sigma_a$ can still be too narrow in strongly curved throats (inflating $op("Var")(log r(a | q', -p') - log r(a | q, p))$) or too wide near the fast/stiff boundary (causing local Hessian mismatch and boundary bounces).
During Phase-1 planning, we evaluate four candidate widths $sigma_a in {0.75, 1.0, 1.5, 2.25} times max(n_(op("stiff")) h_(op("stiff")), 0.75)$ on 16 pilot states spanning the top quartile of $sigma_(op("curv"))(q)$ (covering both the boundary transition zone and the stiff throat).
For each candidate, we run one Krylov-Magnus proposal per pilot state and maximize the pilot score $hat(alpha)_(op("stiff")) - op("bounce_rate") - 0.15 sqrt(op("Var")(log r_(op("ratio"))))$, then freeze the winning $sigma_a$ inside the immutable plan before Phase-2 sampling begins.
Because calibration uses only Phase-1 pilot draws and an independent planning PRNG key, exact Phase-2 detailed balance is preserved with zero adaptive bias.

*Step 2: Matrix-free $O(m d)$ positive-curvature Lanczos operator.*
Holding $a$ frozen, shift to canonical whitened coordinates $tilde(q) = s^(-1) dot.o (q - a)$ and $tilde(p) = s dot.o p$ (preserving $d q and d p = d tilde(q) and d tilde(p)$).
Run $m$ steps of Modified Gram-Schmidt Lanczos @lanczos1950iteration on the whitened `fp64` Hessian-vector product $tilde(H)(a) v = s dot.o (nabla^2 U_(op("fp64"))(a)(s dot.o v))$, seeded deterministically from $v_1(a) = op("normalize")(s dot.o nabla U_(op("fp64"))(a))$.
This produces an orthonormal basis $Q_m in RR^(d times m)$ and symmetric tridiagonal $T_m in RR^(m times m)$ in $O(m d)$ work and $m$ Hessian-vector products (HVPs).
Eigendecompose the small $m times m$ matrix $T_m = U_m diag(lambda_1, dots, lambda_m) U_m^top$ @moler2003nineteen and retain strictly positive curvature modes $omega_j = sqrt(max(lambda_j, 0))$:
$ tilde(A)_m^+(a) := (Q_m U_m) diag(omega_1^2, dots, omega_m^2) (Q_m U_m)^top =: W_m^top Omega^2 W_m. $ <eq:lanczos-op>

*Step 3: Exact Shifted-Oscillator Strang splitting.*
Let $tilde(g)_0 = s dot.o nabla U_(op("fp64"))(a)$ and project it onto modes with $omega_j > omega_(min)$: $hat(g)_j = (W_m tilde(g)_0)_j ind[omega_j > omega_(min)]$, with shifts $d_j = hat(g)_j / omega_j^2$ and $tilde(g)_(parallel) = W_m^top hat(g)$.
Split the whitened `fp64` Hamiltonian algebraically into a shifted harmonic oscillator and a smooth residual:
$ tilde(H)(tilde(q), tilde(p)) = underbrace(1/2 norm(tilde(p))_2^2 + 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) + tilde(g)_(parallel)^top tilde(q), tilde(H)_0(tilde(q), tilde(p); a)) + underbrace(U_(op("fp64"))(a + s dot.o tilde(q)) - 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) - tilde(g)_(parallel)^top tilde(q), tilde(R)(tilde(q); a)). $ <eq:km-split>
Each Krylov-Magnus step of size $h_(op("stiff"))$ applies symmetric Strang splitting @strang1968construction @hairer2006geometric: a residual half-kick on $tilde(p)$ using $-nabla_(tilde(q)) tilde(R)(tilde(q); a)$, an exact analytical exponential flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ via closed-form $cos(omega_j h_(op("stiff")))$ and $sin(omega_j h_(op("stiff")))$ rotations on $(c_(q,j) + d_j, c_(p,j))$ plus free drift $tilde(q)_perp arrow.l tilde(q)_perp + h_(op("stiff")) tilde(p)_perp$ on the orthogonal complement, and a second residual half-kick.
Repeating for $n_(op("stiff"))$ steps and mapping back via $(q, p) = (a + s dot.o tilde(q), s^(-1) dot.o tilde(p))$ defines the macro-map $Phi_(op("KM"))(dot ; a)$.

#theorem(title: "Exact Detailed Balance and Zero Lanczos Truncation Bias")[
  For any frozen anchor $a in RR^d$, the Shifted Krylov-Magnus integrator $Phi_(op("KM"))(dot ; a)$ has zero Lanczos truncation bias, satisfies $|det nabla_z Phi_(op("KM"))(z; a)| equiv 1$ and $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$, and the unified Spatial-JIT transition with acceptance probability
  $ alpha_(op("stiff"))(z -> z'; a) = ind[w in cal(S)] dot min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z') + log r(a | w) - log r(a | z))), $ <eq:stiff-mh>
  where $z' = Phi_(op("KM"))(z; a)$ and $w = F(z')$, satisfies exact detailed balance with respect to $pi(z) prop exp(-H_(op("fp64"))(z))$.
  Following each involutive accept/reject bounce with Ornstein-Uhlenbeck (OU) partial momentum refreshment $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ ($xi ~ Normal(0, I_d)$) preserves $pi(z)$ identically.
] <thm:km-exact>

#proof[
  *Zero Lanczos truncation bias.*
  In @eq:km-split, the exact same rank-$m$ operator $tilde(A)_m^+(a)$ and linear shift $tilde(g)_(parallel)$ are added to $tilde(H)_0$ and subtracted from $tilde(R)$, so $tilde(H)_0 + tilde(R) equiv tilde(H)$ holds identically for every $m >= 1$ and regardless of whether Lanczos converges or encounters lucky breakdown.
  Uncaptured low-curvature modes remain inside $tilde(R)$ and are integrated by the outer kicks; any splitting error is corrected exactly by the `fp64` endpoint MH ratio.

  *Unit Jacobian and $F$-reversibility at fixed $a$.*
  Because $a$ is frozen across all $n_(op("stiff"))$ substeps, $W_m$, $Omega$, and $hat(g)$ are constants.
  The residual kick shifts $tilde(p)$ by a function of $tilde(q)$ alone (symplectic, unit Jacobian, $F$-reversible).
  The exact Hamiltonian flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ consists of $2 times 2$ symplectic rotations with determinant $cos^2(omega_j h) + sin^2(omega_j h) = 1$ on each mode $j$ and a unit-Jacobian shear on the orthogonal complement; reversing $tilde(p)$ reverses the flow identically.
  Since the whitened change of variables is canonical ($det(s^(-1)) det(s) = 1$), the palindromic Strang composition satisfies $|det nabla_z Phi_(op("KM"))(z; a)| equiv 1$ and $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.

  *Extended-space detailed balance.*
  The phase space partitions disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$.
  On $cal(F)_1$, Theorem 1 guarantees $w = F(Phi_1(z)) in cal(F)_1$ whenever $z in cal(F)_1$, so Tier 1 maps $cal(F)_1$ bijectively onto $cal(F)_1$ with symmetric transition density $ind[z in cal(F)_1] ind[w in cal(F)_1] min(pi(z), pi(w))$.
  On $cal(F)_2$, Theorem 1 guarantees $A_2(w, Phi_2(w)) = 1$ for $w = F(Phi_2(z))$, so multiplying the `fp64` MH ratio by $ind[w in.not cal(F)_1]$ yields the exact symmetric density $ind[z in cal(F)_2] ind[w in cal(F)_2] min(pi(z), pi(w))$.
  On $cal(S) = (cal(F)_1 union cal(F)_2)^c$, augment $z$ with $a ~ r(a | z)$ and define the deterministic involution $Psi(z, a) = (F(Phi_(op("KM"))(z; a)), a) = (w, a)$.
  Because $Phi_(op("KM"))(dot ; a)$ is volume-preserving and $F$-reversible at fixed $a$, $Psi compose Psi = op("id")$ and $|det nabla_(z, a) Psi| = 1$.
  Under acceptance probability @eq:stiff-mh with $ind[w in cal(S)] = ind[w in.not cal(F)_1 and w in.not cal(F)_2]$, the joint transition measure from $(z, a)$ to $(w, a)$ is
  $ pi(z) r(a | z) alpha_(op("stiff"))(z -> z'; a) = ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)), $
  which is symmetric in $(z, w)$ for every $a$.
  Integrating over $a in RR^d$ yields a symmetric marginal transition kernel on $cal(S)$ with zero probability mass crossing between $cal(F)_1$, $cal(F)_2$, and $cal(S)$ without satisfying matching membership indicators.
  Therefore the unified 3-tier kernel leaves $pi(z)$ invariant under momentum flip $F$.
  Finally, on accept we retain $(q', p')$ and on reject we flip $(q, -p)$ (exact involutive bounce @horowitz1991generalized); composing with the exact OU transition for $Normal(0, M)$ preserves $pi(q) Normal(p | 0, M)$ identically.
]

*Curvature short-circuiting.*
Both forward evaluations and reverse membership checks short-circuit before integrating: if $sigma_(op("curv"))(q) > tau_1$, Tier 1 is skipped with zero `bf16` steps; if $sigma_(op("curv"))(q) > tau_2$, Tier 2 is also skipped with zero `fp64` leapfrog steps, routing extreme-stiffness states directly to Tier-3 Krylov-Magnus.
Symmetrically, a reverse endpoint $q'$ with $sigma_(op("curv"))(q') > tau_k$ certifies $w in.not cal(F)_k$ with zero reverse integrations.

#algorithm(title: "Single Step of 3-Tier Spatial-JIT Krylov-Magnus Mixed-Precision HMC")[
  *Input:* Current `fp64` state $(q, p)$, frozen Phase-1 plan $(s, h_(op("fast")), n_(op("fast")), h_(op("mid")), n_(op("mid")), h_(op("stiff")), n_(op("stiff")), m, tau_1, tau_2, Delta H_1, Delta H_2, c_a, R, sigma_a, rho)$.
  1. Compute $H_0 = H_(op("fp64"))(q, p)$ and $sigma_0 = sigma_(op("curv"))(q)$ via the 1-HVP `bf16` Rayleigh quotient @eq:curv-proxy.
  2. *Tier 1 (`bf16` Fast Leapfrog, $cal(F)_1$):* If $sigma_0 <= tau_1$, run $(q_1, p_1) = Phi_1(q, p)$ in `fp64` with `bf16` forces. If finite, $sigma_(op("curv"))(q_1) <= tau_1$, and $|H_1 - H_0| <= Delta H_1$, accept proposal $(q_1, p_1)$ with $log alpha = min(0, H_0 - H_1)$ (zero reverse check by Theorem 1).
  3. *Tier 2 (`fp64` Mid Leapfrog, $cal(F)_2 subset.eq cal(F)_1^c$):* Else if $sigma_0 <= tau_2$, run $(q_2, p_2) = Phi_2(q, p)$ in `fp64`. If finite, $sigma_(op("curv"))(q_2) <= tau_2$, and $|H_2 - H_0| <= Delta H_2$, check only $w_2 = (q_2, -p_2) in.not cal(F)_1$ (short-circuited if $sigma_(op("curv"))(q_2) > tau_1$) and set $log alpha = min(0, H_0 - H_2)$ if $w_2 in.not cal(F)_1$, else $-infinity$.
  4. *Tier 3 (`fp64` Shifted Krylov-Magnus, $cal(S) = (cal(F)_1 union cal(F)_2)^c$):* Else:
     a. Sample midpoint anchor $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$ via @eq:anchor-mean and build rank-$m$ operator $(W_m, Omega, hat(g))$ via $m$ MGS-Lanczos HVPs at $a$.
     b. Integrate $(q_s, p_s) = Phi_(op("KM"))(q, p; a)$ in `fp64` via Shifted-Oscillator Strang splitting; compute $H_s = H_(op("fp64"))(q_s, p_s)$.
     c. *Reverse membership check:* Verify $w_s = (q_s, -p_s) in.not cal(F)_1$ and $w_s in.not cal(F)_2$ (short-circuited when $sigma_(op("curv"))(q_s) > tau_1$ or $tau_2$).
     d. Set $(q', p') = (q_s, p_s)$ and $log alpha = min(0, H_0 - H_s + log r(a | w_s) - log r(a | z))$ if $w_s in cal(S)$ and finite, else $-infinity$.
  5. *Involutive MH + OU refreshment:* Accept $(q', p')$ with probability $exp(log alpha)$, else bounce to $(q, -p)$; refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

= Experimental Evaluation

We implement Algorithm 1 in `fp64`-enabled JAX, strictly separating Phase-1 calibration from frozen Phase-2 execution.
All experiments run on CPU JAX across 3 random seeds, 4 parallel chains, and 400 post-warmup macro-steps per seed.

== Benchmark Targets and Baselines

We evaluate six targets spanning localized funnel stiffness, rotating curved ridges, hierarchical shrinkage, uniform global ill-conditioning, and extreme-stiffness multiscale oscillation:
- *Neal's Funnel (10D)* @neal2003slice: $v ~ Normal(0, 9)$, $x_j | v ~ Normal(0, e^v)$, with exponential curvature growth in the neck $v < 0$.
- *Stiff Quartic Funnel (12D)*: $v ~ Normal(0, 4)$, anisotropic $z_j | v ~ Normal(0, s_j^2 e^v)$ with $s_j in [0.025, 1.0]$ (condition number $1600$ at $v = 0$) composed with a volume-preserving shear $x_1 = z_1 + 0.35 z_2^2$ so the stiff subspace rotates continuously. Exact analytical sampling is available via the inverse shear.
- *Rosenbrock (10D)* @pagani2022ndim: five coupled curved banana pairs with stiffness $b = 25$.
- *Eight Schools (10D)* @rubin1981estimation: non-centered hierarchical normal model evaluated against a long `fp64` HMC reference.
- *Ill-Conditioned Gaussian (100D)*: dense random orthogonal rotation with eigenvalues spaced geometrically from $10^(-2)$ to $10^2$ ($kappa = 10^4$ globally everywhere).
- *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*: three coupled stiff modes with standard deviations $(10^(-3), 2 times 10^(-3), 5 times 10^(-3))$ ($omega^2$ up to $10^6$) and nine smooth $O(1)$ modes with a volume-preserving quadratic shear, mixed by a dense deterministic orthogonal matrix $R in O(12)$. Every coordinate has $O(1)$ marginal variance ($approx 0.75$), so diagonal preconditioning cannot remove the $kappa = 10^6$ stiffness and explicit leapfrog hits the CFL barrier $h < 2 / omega_(max) = 2 times 10^(-3)$. Exact analytical sampling is available via the inverse shear and $R^top$.

We compare four samplers sharing the same Phase-1 diagonal preconditioner $s$, OU momentum persistence $rho = 0.75$, and macro-step structure:
1. *Spatial-JIT 3-Tier KM-MP (Ours)*: recursive 3-tier cascade (`bf16` fast leapfrog $arrow.r$ `fp64` mid leapfrog with $n_(op("mid")) = 3, h_(op("mid")) = 0.55 h_(op("fast")), tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ $arrow.r$ `fp64` Shifted Krylov-Magnus) using the 1-HVP Rayleigh-quotient curvature proxy @eq:curv-proxy, Phase-1 pilot-calibrated $sigma_a$, speculative fast step $1.25 h_(op("bulk"))$, and Krylov rank $m = 6$ for $d <= 20$ ($m = 10$ for $d = 100$). On the $kappa = 10^6$ oscillator, where Shifted Krylov-Magnus integrates the stiff modes analytically, we set its macro-step to $h_(op("stiff")) = 0.20$ while explicit leapfrog baselines run at their CFL-safe step $h = 0.0015$.
2. *Standard `fp64` HMC*: fixed-step `fp64` velocity Verlet at $h_(op("bulk"))$.
3. *DR / Adaptive Leapfrog*: WALNUTS / DR-HMC-style reversible `fp64` leapfrog baseline that attempts coarse step $1.25 h_(op("bulk"))$ (or $4 h_(op("CFL"))$ on the $kappa = 10^6$ oscillator) and falls back to $4 times$ finer `fp64` sub-steps with reverse coarse verification upon energy-guard violation.
4. *Pure `bf16`-Force HMC*: mixed-precision ablation using `bf16` inner gradients with `fp64` state and MH endpoints, without Spatial-JIT deoptimization or Krylov-Magnus.

We report both hardware-agnostic `fp64`-equivalent gradient cost (weighting `bf16` gradients and `bf16` 1-HVP curvature probes at $0.25 times$ `fp64`, and charging full `fp64` cost for every Tier-2 leapfrog gradient, Krylov HVP, and residual gradient) and warm post-JIT CPU wall-clock time.
For heavy-tailed funnels, Sliced Wasserstein Distance (SWD) and energy distance are evaluated in smooth bijective $arcsinh$ coordinates so extreme-tail outliers do not mask finite-sample bias.

== Main Benchmark Results and Extreme-Stiffness Stress Test

#figure(
  image("../results/figures/fig1_efficiency.svg", width: 98%),
  caption: [Minimum split-ESS per 1,000 `fp64`-equivalent gradient evaluations across all six targets (mean $plus.minus$ SE across 3 seeds, log scale). Spatial-JIT 3-Tier KM-MP outperforms DR / Adaptive Leapfrog across every target ($2.5 times$ to $123 times$) and surpasses Standard `fp64` HMC on five of six targets, including a $24.6 times$ gain on the extreme-stiffness ($kappa = 10^6$) oscillator.],
) <fig:efficiency>

#figure(
  text(size: 7.3pt)[#include "../results/tables/table1_main_bench.typ"],
  caption: [Multi-seed benchmark results across all six targets (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps; Extreme-Stiff Osc. has $kappa = 10^6$). `Fast/Mid` shows the fraction of steps admitted to Tier 1 (`bf16` fast leapfrog) and Tier 2 (`fp64` mid leapfrog); the remainder enters Tier 3 (`fp64` Shifted Krylov-Magnus). `Bounce` is the fraction rejected by reverse tier guards; `Wall (ms)` is post-JIT CPU execution time.],
) <tab:main-bench>

@fig:efficiency and @tab:main-bench show three main results:

1. *The 3-tier cascade beats reversible adaptive leapfrog across all five standard targets and beats Standard `fp64` HMC on four of five.*
   On *Neal's Funnel (10D)*, Spatial-JIT 3-Tier KM-MP routes $86\%$ of steps to `bf16` fast leapfrog, $13\%$ to `fp64` mid leapfrog, and $1\%$ to Krylov-Magnus, lifting acceptance to $0.88$ and reaching $2.25$ ESS/1kG ($1.39 times$ Standard `fp64` HMC at $1.62$, and $3.95 times$ DR / Adaptive Leapfrog at $0.57$).
   On *Stiff Quartic Funnel (12D)*, it gets the lowest SWD of all four samplers ($0.127$) and $2.06$ ESS/1kG ($2.99 times$ DR / Adaptive Leapfrog).
   On *Rosenbrock (10D)*, it reaches $1.24$ ESS/1kG ($1.57 times$ Standard `fp64` HMC, $2.76 times$ DR / Adaptive Leapfrog) with lower SWD ($0.964$ vs. $0.991$).
   On *Eight Schools (10D)*, the 3-tier cascade reaches $192.92$ ESS/1kG and the lowest SWD ($0.204$), beating Standard `fp64` HMC by $2.26 times$ ($85.49$) and DR / Adaptive Leapfrog by $3.36 times$ ($57.46$).
   On *Ill-Conditioned Gaussian (100D)* ($kappa = 10^4$), routing the $14\%$ of precision-limited steps to Tier-2 `fp64` leapfrog avoids all $m = 10$ Lanczos HVPs and lifts ESS/1kG to $1.16$, more than double Standard `fp64` HMC ($0.57$, $2.04 times$) and $2.52 times$ DR / Adaptive Leapfrog ($0.46$).
2. *In the extreme-stiffness regime ($kappa = 10^6$), explicit leapfrog stalls while Shifted Krylov-Magnus integrates the stiff modes analytically.*
   On *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*, all explicit leapfrog samplers stall behind the CFL barrier $h < 2 / omega_(max) = 2 times 10^(-3)$: Standard `fp64` HMC gets only $4.0$ Min-ESS ($0.50$ ESS/1kG, SWD $0.699$), DR / Adaptive Leapfrog gets $4.2$ Min-ESS ($0.10$ ESS/1kG, SWD $0.587$), and Pure `bf16`-Force HMC collapses to $0.19$ acceptance due to `bf16` cancellation on the $10^(-3)$-scale rotated modes (SWD $0.727$).
   In contrast, Spatial-JIT 3-Tier KM-MP detects $sigma_(op("curv"))(q) tilde 10^5$ to $10^6 >> tau_2$, short-circuits both leapfrog tiers with zero wasted steps, captures all three stiff modes with $m = 6$ Lanczos HVPs, and integrates them analytically at $h_(op("stiff")) = 0.20$. It reaches $245.8$ Min-ESS ($61 times$ higher), $12.29$ ESS/1kG ($24.6 times$ Standard `fp64` HMC, $123 times$ DR / Adaptive Leapfrog, $6.1 times$ Pure `bf16`-Force HMC), and $8 times$ lower SWD ($0.087$).
3. *CPU wall-clock vs. accelerator cost.*
   Because our test machine runs CPU JAX without Tensor Cores, `jax.vmap` over `jax.lax.cond` executes all branches whenever any chain in a 4-chain batch deoptimizes, and `bf16` arithmetic is software-emulated.
   Post-JIT CPU wall-clock time is $24.7$ to $37.2$ ms on 10D to 12D targets ($267.0$ ms on 100D) for Spatial-JIT 3-Tier KM-MP versus $2.4$ to $59.1$ ms for fixed-step HMC.
   On GPU/TPU fleets with $C >= 256$ chains, bucketing chains by $sigma_(op("curv"))(q)$ into dense Tier-1, Tier-2, and Tier-3 batches (or using finite-state-machine scheduling @dance2025efficiently) removes warp divergence without changing the transition kernel.

== Methodological Ablation: 3-Tier Cascade vs. 2-Tier Variants

To isolate each component, we compare three variants across all five standard targets using identical random seeds and initializations:
(i) *2-Tier Grad-Norm + Fixed* (gradient-norm proxy $sigma_(op("grad"))$ with fixed $sigma_a$ and no Tier 2),
(ii) *2-Tier Curvature + Calibrated* (1-HVP Rayleigh curvature proxy $sigma_(op("curv"))$ + Phase-1 calibrated $sigma_a$, no Tier 2), and
(iii) *3-Tier Cascade (Ours)* (adding Tier-2 `fp64` mid leapfrog governed by Theorem 1).

#figure(
  image("../results/figures/fig4_proxy_ablation.svg", width: 98%),
  caption: [Three-way methodological ablation across all five standard targets (3-seed mean). Left: fraction of steps dispatched to Tier-3 Krylov-Magnus drops sharply under the 3-tier cascade, avoiding unnecessary $O(m d)$ HVPs. Right: relative ESS per 1k `fp64`-equivalent gradients versus the 2-Tier Curvature + Calibrated ablation rises $1.68 times$ to $2.24 times$ on funnels, Eight Schools, and 100D Gaussian.],
) <fig:ablation>

#figure(
  text(size: 7.6pt)[#include "../results/tables/table3_proxy_ablation.typ"],
  caption: [Three-way ablation comparing 2-Tier Grad-Norm, 2-Tier Curvature + Calibrated Anchor, and 3-Tier Cascade (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps).],
) <tab:ablation>

@fig:ablation and @tab:ablation quantify the progression from the 2-tier baseline to the 3-tier cascade:
- *1-HVP curvature proxy + anchor calibration (2-Tier)* cuts boundary bounces relative to Grad-Norm across four of five targets (e.g., $7.9% -> 1.9%$ on Neal's Funnel, $10.3% -> 4.1%$ on Eight Schools, $13.3% -> 7.6%$ on 100D Gaussian) and lifts ESS/1kG by $1.81 times$ on Eight Schools and $2.30 times$ on 100D Gaussian.
- *Recursive 3-Tier Cascade* adds a second gain over 2-Tier Curvature + Calibrated: routing moderate-curvature and `bf16`-rounding states ($9\%$ to $21\%$ of steps) to cheap 3-step `fp64` leapfrog instead of paying $m$ Lanczos HVPs and anchor variance lifts ESS/1kG by $1.99 times$ on Neal's Funnel ($1.13 -> 2.25$, acceptance $0.76 -> 0.88$), $1.78 times$ on Stiff Quartic Funnel ($1.16 -> 2.06$, SWD $0.162 -> 0.127$), $2.24 times$ on Eight Schools ($85.97 -> 192.92$), and $1.68 times$ on 100D Ill-Conditioned Gaussian ($0.69 -> 1.16$), while improving SWD on Rosenbrock ($1.074 -> 0.964$).

== Exact-Start Invariance Boundary Stress Test

To verify that the 3-tier nested cascade preserves exact `fp64` detailed balance under worst-case multi-boundary crossings, we initialize $128$ parallel chains from exact analytical draws of each exact-sampleable multiscale target and run $40$ macro-steps with nested thresholds deliberately set to $tau_1 = q_(0.50)(sigma_(op("curv")))$ and $tau_2 = q_(0.80)(sigma_(op("curv")))$.
This forces heavy traffic across all three tiers ($14\%$ to $30\%$ Tier 1, $41\%$ to $46\%$ Tier 2, $24\%$ to $45\%$ Tier 3) and both boundaries ($cal(F)_1 arrow.l.r cal(F)_2$ and $cal(F)_2 arrow.l.r cal(S)$).
We compare terminal draws against fresh exact draws using an exact-start invariance test and a 199-replicate unbiased energy-distance permutation test, contrasted against a broken-guard negative control with reverse membership checks disabled.
We also run the exact-start invariance test on the $kappa = 10^6$ Extreme-Stiffness Oscillator.

#figure(
  image("../results/figures/fig2_boundary_stress.svg", width: 96%),
  caption: [Exact-start invariance stress test for the 3-tier cascade at nested thresholds $(tau_1, tau_2) = (q_(0.50), q_(0.80))$ plus the $kappa = 10^6$ oscillator. The exact reversible guard passes all four targets with permutation $p in [0.260, 1.000]$, whereas disabling the reverse checks inflates energy distance $33 times$ on Neal's Funnel and fails on Stiff Quartic Funnel ($p = 0.005$).],
) <fig:stress>

#figure(
  text(size: 7.5pt)[#include "../results/tables/table2_stress_test.typ"],
  caption: [Exact-start invariance stress test metrics ($128$ exact-start chains, $40$ macro-steps).],
) <tab:stress>

As @fig:stress and @tab:stress show, the exact reversible 3-tier cascade passes the exact-start invariance test on all four exact-sampleable targets with permutation p-values of $0.345$ (Neal's Funnel), $1.000$ (Rosenbrock), $1.000$ (Stiff Quartic Funnel), and $0.260$ (Extreme-Stiffness Oscillator, $kappa = 10^6$).
Disabling the reverse tier checks immediately breaks detailed balance: on Neal's Funnel, energy distance jumps $33 times$ (from $0.0012$ to $0.0398$); on Stiff Quartic Funnel, energy distance jumps from $0.0000$ ($p = 1.000$) to $0.1345$ and fails both the permutation test ($p = 0.005$) and the exact-start invariance test (`SWD = 0.291`).

== Hyperparameter Sensitivity Plateau

We also examine sensitivity to the Tier-1 curvature threshold $tau_1$ and the auxiliary anchor width $sigma_a$ by sweeping $tau_1$ across four pilot curvature quantiles (`p20`, `p50`, `p80`, `p95`) and scaling $sigma_a$ by $0.5 times$, $1.0 times$, and $2.0 times$ on Neal's Funnel (10D) under the 3-tier cascade.

#figure(
  image("../results/figures/fig3_sensitivity_plateau.svg", width: 92%),
  caption: [Sensitivity of Min-ESS per 1k `fp64`-equivalent gradients to pilot curvature quantile $tau_1$ and anchor width $sigma_a$ on Neal's Funnel (10D) under the 3-tier cascade. Point size indicates Tier-1 fast-path fraction.],
) <fig:sensitivity>

@fig:sensitivity confirms that exact MH detailed balance protects posterior accuracy across the entire grid, while efficiency rises smoothly into a broad high-quantile plateau where the Verlet curvature floors $(tau_1, tau_2)$ and Phase-1 anchor calibration land reliably without per-problem hand-tuning.

== Reference Comparison Against Window-Adapted NUTS and `posteriordb`

To place our fixed-trajectory 3-tier sampler next to a tuned production baseline, we compare Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS @cabezas2024blackjax @hoffman2014nouturn (400 warmup steps, 480 post-warmup draws, 4 chains, `fp64`) on three multiscale targets from above and two hierarchical models from `posteriordb` @magnusson2025posteriordb: centered and non-centered Eight Schools @rubin1981estimation.
Both samplers are evaluated with the same split-chain ESS and $hat(R)$ diagnostics.
For the two `posteriordb` models, constrained draws are scored against the reference posterior means and standard deviations using maximum and root-mean-square standardized mean error (`Max z`, `RMS z`) and maximum relative standard-deviation error (`Max SD Err`).

#figure(
  text(size: 7.4pt)[#include "../results/tables/table4_sota_posteriordb.typ"],
  caption: [Reference comparison of Spatial-JIT 3-Tier KM-MP against BlackJAX window-adapted NUTS (4 chains, 480 draws after warmup). Synthetic targets report `SWD` against exact draws; `posteriordb` models (`pdb`) report standardized mean errors (`Max z`, `RMS z`) and relative SD error (`Max SD Err`) against reference moments. `Div.` counts post-warmup leapfrog divergences (zero for KM-MP by construction); `ESS/1kG` uses `fp64`-equivalent gradients for KM-MP and exact `fp64` leapfrog gradients for NUTS.],
) <tab:sota-pdb>

@tab:sota-pdb separates two regimes cleanly:
- *Where window-adapted NUTS excels.* On moderately conditioned targets, NUTS uses dynamic U-turn trajectories to earn higher raw `Min-ESS` per draw on Neal's Funnel ($61.3$ vs. $28.9$, with lower SWD $0.279$ vs. $0.354$) and non-centered Eight Schools ($895.8$ vs. $607.8$). On non-centered Eight Schools, both samplers match `posteriordb` reference means to within $0.035$ posterior SD (`RMS z` $0.020$ vs. $0.019$, zero divergences), while KM-MP reaches $1.88 times$ higher gradient efficiency ($105.12$ vs. $55.77$ ESS/1kG). On centered Eight Schools, NUTS also achieves tighter moment errors (`Max z` $0.075$ vs. $0.164$, `Max SD Err` $0.041$ vs. $0.177$) by building longer trajectories, at the cost of $62$ post-warmup divergences ($3.2%$ of draws).
- *Where Spatial-JIT 3-Tier KM-MP avoids CFL collapse and divergences.* On the $kappa = 10^6$ Extreme-Stiffness Oscillator, NUTS avoids divergences only by shrinking its step size to the CFL limit and saturating tree depth, burning $1.95 times 10^6$ gradients for $120.0$ Min-ESS ($0.06$ ESS/1kG, SWD $0.107$). Spatial-JIT 3-Tier KM-MP integrates the stiff modes analytically in $2.4 times 10^4$ gradients, reaching $356.6$ Min-ESS, $14.86$ ESS/1kG ($248 times$ higher), and lower SWD ($0.080$). On Stiff Quartic Funnel, NUTS drops to $13.1$ Min-ESS ($hat(R) = 1.131$, $0.25$ ESS/1kG, $1$ divergence), whereas KM-MP reaches $48.3$ Min-ESS ($hat(R) = 1.031$, $6.37$ ESS/1kG, $25.5 times$ higher) with zero divergences. On centered Eight Schools, KM-MP avoids all divergences while delivering $4.0 times$ higher gradient efficiency ($5.68$ vs. $1.41$ ESS/1kG).

Because Spatial-JIT 3-Tier KM-MP uses fixed macro-segment lengths rather than dynamic U-turn trees, combining its 3-tier integrator with dynamic trajectory-length adaptation remains an open direction for moderate-stiffness models.

= Discussion and Limitations

*When heterogeneous 3-tier switching helps.*
Across multiscale targets, the Recursive Nested Closure Theorem separates three physical regimes while preserving exact `fp64` detailed balance. Smooth regions run cheaply in `bf16`-force / `fp64`-state leapfrog with zero reverse checks, and moderate-curvature or `bf16`-rounding regions fall back to cheap `fp64` leapfrog without paying $O(m d)$ Lanczos HVPs or anchor variance. Genuinely stiff regimes ($kappa tilde 10^5$ to $10^6$) short-circuit both leapfrog tiers and integrate stiff modes analytically in $O(m d)$ time via Shifted Krylov-Magnus, avoiding the $O(kappa^(1/2))$ CFL barrier of Standard HMC and WALNUTS/DR-HMC as well as the $O(d^3)$ dense metric cost of RMHMC @girolami2011riemann @betancourt2013general.

*Limitations.*
First, on globally well-conditioned or moderately conditioned smooth posteriors (such as non-centered Eight Schools or a $kappa = 10^4$ Gaussian), pure `bf16`-force / `fp64`-state HMC stays faster in `fp64`-equivalent gradient count because it pays zero guard overhead. Once coupled extreme stiffness appears ($kappa = 10^6$), however, pure `bf16` HMC collapses to $0.19$ acceptance while our 3-tier cascade stays exact and efficient.
Second, `jax.vmap` over `lax.cond` incurs branch divergence on small CPU batches; realizing wall-clock speedups over `fp64` HMC on modern GPUs requires chain-bucketing dispatch or finite-state-machine scheduling @dance2025efficiently and native Tensor Core `bfloat16` log-density kernels.
Third, Spatial-JIT KM-MP is a local geometric sampler; separated multimodal posteriors still require multi-chain initialization or tempering.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
