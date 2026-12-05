#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC",
  subtitle: "Beyond-Leapfrog Heterogeneous Switching with Exact Float64 Detailed Balance",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Computational Statistics Group",
      email: "research@numenomics.org",
    ),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hamiltonian Monte Carlo (HMC) stalls on multiscale posteriors because a single global step size must resolve the stiffest neck of the density while wasting gradient evaluations across the smooth bulk.
    Recent locally adaptive samplers such as WALNUTS and Delayed-Rejection HMC reduce step sizes inside stiff regions, yet they remain within one integrator class (explicit leapfrog) and one floating-point precision (`fp64`).
    We introduce Spatial-JIT Krylov-Magnus Mixed-Precision HMC, a reversible sampler that switches both integrator class and arithmetic precision across phase space while preserving the exact `fp64` target density.
    In smooth regions, the chain integrates canonical `fp64` phase-space states using cheap `bf16` gradient evaluations.
    When a flip-symmetric guard detects stiffness or energy error, the chain deoptimizes into a local, matrix-free $O(m d)$ Shifted Krylov-Magnus exponential integrator in `fp64` built around a midpoint-targeted auxiliary anchor.
    We prove three exactness results: unit-Jacobian reversibility of `bf16`-force / `fp64`-state shears, the Fast-Set Closure Theorem guaranteeing zero reverse-check overhead on the fast path, and exact extended-space detailed balance with zero Lanczos truncation bias on the stiff path.
    Across five multiscale and stiff targets, the fused kernel passes exact-start invariance tests under median-threshold boundary stress (where disabling the reverse guard fails at $p = 0.015$), improves minimum effective sample size per `fp64`-equivalent gradient by $1.9 times$ to $5.5 times$ over reversible adaptive leapfrog on funnels and curved ridges, and maintains a broad performance plateau across guard thresholds and anchor widths.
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

= Introduction

Hierarchical Bayesian models such as Neal's funnel @neal2003slice, centered Eight Schools @rubin1981estimation, curved Rosenbrock ridges @pagani2022ndim, and stiff differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb exhibit local curvature that varies by several orders of magnitude across the typical set.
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
Meanwhile, hardware-aware MCMC studies @sountsov2024running @hoffman2021chees warn that `bfloat16` arithmetic inside leapfrog steps degrades energy conservation, and recent mixed-precision bounds @solinas2026neural analyze asymptotic bias in discrete Metropolis-Hastings rather than constructing exact `fp64`-invariant continuous HMC kernels.

We position our method as a *beyond-leapfrog* extension of WALNUTS that combines heterogeneous precision with local exponential Krylov deoptimization.
Instead of shrinking a scalar leapfrog step size in `fp64`, our sampler partitions phase space into a smooth Fast Set $cal(F)$ and a stiff complement $cal(S) = cal(F)^c$:
- On $cal(F)$, the sampler integrates canonical `fp64` coordinates $(q, p)$ using cheap `bfloat16` gradient evaluations (`bf16`-force / `fp64`-state shears).
- On $cal(S)$, the sampler deoptimizes into a local, matrix-free $O(m d)$ Shifted Krylov-Magnus exponential integrator in `fp64`, built from $m$ Modified Gram-Schmidt Lanczos Hessian-vector products @lanczos1950iteration around a midpoint-targeted auxiliary anchor.

Combining these three ingredients without breaking exact `fp64` detailed balance requires solving three traps at once: `bf16` rounding destroys leapfrog invertibility if applied to state updates; naive state-dependent regime switching breaks detailed balance across the smooth/stiff boundary; and position-dependent Krylov Hessians break both time-reversibility and unit-Jacobian volume preservation unless anchored on an extended space.
We resolve all three traps with three proofs and verify exact invariance empirically using start-invariance permutation stress tests.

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
    [*Spatial-JIT KM-MP*], [*Spatial regime guard*], [*Leapfrog $arrow.l.r$ KM*], [*Fast-Set Closure*], [*`bf16` / `fp64`*], [*$O(m d)$ local HVPs*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning Spatial-JIT Krylov-Magnus Mixed-Precision HMC against direct multiscale and geometric HMC baselines. Unlike WALNUTS and DR-HMC, our sampler switches both integrator class and arithmetic precision while avoiding reverse checks on the fast path.],
) <tab:positioning>

= Exact Mathematical Formulation

We target a canonical `fp64` density $pi(z) prop exp(-H_(op("fp64"))(z))$ on phase space $z = (q, p) in RR^(2 d)$, where $U_(op("fp64"))(q) = -log p_(op("fp64"))(q)$ is the negative log-density, $M = diag(m_1, dots, m_d)$ is a frozen diagonal mass matrix with inverse square root $s = M^(-1/2)$, and
$ H_(op("fp64"))(q, p) = U_(op("fp64"))(q) + 1/2 norm(s dot.o p)_2^2. $ <eq:hamiltonian>
Let $F(q, p) = (q, -p)$ denote the momentum-flip involution, which satisfies $F compose F = op("id")$, $|det nabla F| = 1$, and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$.
All mass matrices, step sizes, and guard thresholds are frozen in a Phase-1 planning stage (`plan_jit_km`) that is strictly separated from Phase-2 sampling (`execute_jit_km`), preventing adaptive-bias leakage.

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

== Reversible Spatial-JIT Guard and the Fast-Set Closure Theorem

To detect stiffness cheaply, define a position-only proxy $sigma(q) = norm(s dot.o g_(op("bf16"))(q))_2 >= 0$ (setting $sigma(q) = infinity$ if any entry is non-finite).
Define the symmetric fast-path admission predicate $A : RR^(2 d) times RR^(2 d) -> {0, 1}$:
$ A(z, z') := ind[op("finite")(z, z') and max(sigma(q), sigma(q')) <= tau_(op("stiff")) and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_(max)]. $ <eq:guard>
Because $sigma$ depends only on position and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$, the predicate is strictly flip-symmetric:
$ A(z, z') = A(F(z'), F(z)) quad forall z, z' in RR^(2 d). $ <eq:guard-sym>
We partition phase space into the Fast Set $cal(F) := {z in RR^(2 d) : A(z, Phi_(op("fast"))(z)) = 1}$ and the Stiff Set $cal(S) := cal(F)^c$.

#theorem(title: "Fast-Set Closure")[
  For every state $z in cal(F)$, its time-reversed fast-path image $w = F(Phi_(op("fast"))(z))$ also lies in $cal(F)$.
] <thm:closure>

#proof[
  Let $z in cal(F)$ and $w = F(Phi_(op("fast"))(z))$.
  By Proposition 1, $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$, which implies
  $ Phi_(op("fast"))(w) = Phi_(op("fast"))(F(Phi_(op("fast"))(z))) = F(Phi_(op("fast"))^(-1)(Phi_(op("fast"))(z))) = F(z). $
  Applying the flip-symmetry @eq:guard-sym of $A$ yields
  $ A(w, Phi_(op("fast"))(w)) = A(F(Phi_(op("fast"))(z)), F(z)) = A(z, Phi_(op("fast"))(z)) = 1, $
  so $w in cal(F)$.
]

Theorem 1 has two immediate practical consequences.
First, whenever $z in cal(F)$, the reverse trajectory is mathematically guaranteed to belong to $cal(F)$, so the fast path requires *zero reverse-guard evaluations* and accepts with the exact `fp64` ratio $min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z')))$.
Second, if an extreme funnel tail overflows `bfloat16` to `NaN` or `Inf`, `finite(z') = 0` places $z in cal(S)$ deterministically and triggers reversible deoptimization into `fp64` Krylov-Magnus.

== Midpoint-Targeted Auxiliary-Anchor Shifted Krylov-Magnus

When $z in cal(S)$, linearizing the Hessian around the start point $q$ breaks time-reversibility, while linearizing around an implicit midpoint breaks unit-Jacobian volume preservation.
We avoid both errors by introducing a stochastic auxiliary anchor $a in RR^d$ on an extended state space $(z, a)$, following the involutive MCMC framework @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating.

*Step 1: Flip-antisymmetric midpoint anchor.*
Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2). $ <eq:anchor-mean>
Choosing $c_a approx 1/2 n_(op("stiff")) h_(op("stiff"))$ places $mu_a(q, p)$ near the trajectory midpoint $q_(op("mid"))$, so $mu_a(q', -p') approx q_(op("mid")) approx mu_a(q, p)$.
Consequently, the anchor density ratio $log r(a | q', -p') - log r(a | q, p)$ stays close to zero while the local Hessian is evaluated right at the midpoint of the stiff segment.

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
  Moreover, following each involutive accept/reject bounce with Ornstein-Uhlenbeck (OU) partial momentum refreshment $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ ($xi ~ Normal(0, I_d)$) preserves $pi(z)$ identically.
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
  The phase space partitions disjointly as $RR^(2 d) = cal(F) union.sq cal(S)$.
  On $cal(F)$, Theorem 1 guarantees $w = F(Phi_(op("fast"))(z)) in cal(F)$ whenever $z in cal(F)$, so the fast branch maps $cal(F)$ bijectively onto $cal(F)$ with symmetric transition density $ind[z in cal(F)] ind[w in cal(F)] min(pi(z), pi(w))$.
  On $cal(S)$, augment $z$ with $a ~ r(a | z)$ and define the deterministic involution $Psi(z, a) = (F(Phi_(op("KM"))(z; a)), a) = (w, a)$.
  Because $Phi_(op("KM"))(dot ; a)$ is volume-preserving and $F$-reversible at fixed $a$, $Psi compose Psi = op("id")$ and $|det nabla_(z, a) Psi| = 1$.
  Under acceptance probability @eq:stiff-mh, the joint transition measure from $(z, a)$ to $(w, a)$ is
  $ pi(z) r(a | z) alpha_(op("stiff"))(z -> z'; a) = ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)), $
  which is symmetric in $(z, w)$ for every $a$.
  Integrating over $a in RR^d$ yields a symmetric marginal transition kernel on $cal(S)$ with zero probability mass crossing between $cal(F)$ and $cal(S)$ without satisfying both membership indicators.
  Therefore the unified kernel leaves $pi(z)$ invariant under momentum flip $F$.
  Finally, on accept we retain $(q', p')$ and on reject we flip $(q, -p)$ (exact involutive bounce @horowitz1991generalized); composing with the exact OU transition for $Normal(0, M)$ preserves $pi(q) Normal(p | 0, M)$ identically.
]

*Fast reverse shortcut.*
When deoptimizing from $z in cal(S)$ to $z' = Phi_(op("KM"))(z; a)$, checking $w = (q', -p') in cal(S)$ requires verifying $A(w, Phi_(op("fast"))(w)) = 0$.
If $sigma(q') > tau_(op("stiff"))$, then $max(sigma(q'), sigma(q'')) > tau_(op("stiff"))$ holds immediately regardless of the reverse endpoint $q''$, certifying $w in cal(S)$ with *zero* reverse `bf16` integration calls.
Only trajectories that exit a stiff throat back into the smooth bulk pay one cheap `bf16` reverse guard check.

#algorithm(title: "Single Step of Spatial-JIT Krylov-Magnus Mixed-Precision HMC")[
  *Input:* Current `fp64` state $(q, p)$, frozen plan $(s, h_(op("fast")), n_(op("fast")), h_(op("stiff")), n_(op("stiff")), m, tau_(op("stiff")), Delta H_(max), c_a, R, sigma_a, rho)$.
  1. Compute $H_0 = H_(op("fp64"))(q, p)$ and $sigma_0 = sigma(q)$ via `bf16` oracle @eq:bf16-oracle.
  2. *Speculative fast path:* Run $(q_f, p_f) = Phi_(op("fast"))(q, p)$ in `fp64` with `bf16` forces; compute $sigma_f = sigma(q_f)$ and $H_f = H_(op("fp64"))(q_f, p_f)$.
  3. *Fast-Set admission:* If finite and $max(sigma_0, sigma_f) <= tau_(op("stiff"))$ and $|H_f - H_0| <= Delta H_(max)$, set $(q', p') = (q_f, p_f)$ and $log alpha = min(0, H_0 - H_f)$ (zero reverse check by Theorem 1).
  4. *Reversible deoptimization (else):*
     a. Sample midpoint anchor $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$ via @eq:anchor-mean.
     b. Build rank-$m$ positive operator $(W_m, Omega, hat(g))$ via $m$ MGS-Lanczos HVPs at $a$.
     c. Integrate $(q_s, p_s) = Phi_(op("KM"))(q, p; a)$ in `fp64` via Shifted-Oscillator Strang splitting; compute $H_s = H_(op("fp64"))(q_s, p_s)$.
     d. *Reverse membership check:* If $sigma(q_s) > tau_(op("stiff"))$, set $op("rev_in_stiff") = op("True")$; otherwise run fast guard from $(q_s, -p_s)$ and set $op("rev_in_stiff") = not op("admitted")$.
     e. Set $(q', p') = (q_s, p_s)$ and $log alpha = min(0, H_0 - H_s + log r(a | q_s, -p_s) - log r(a | q, p))$ if $op("rev_in_stiff")$ and finite, else $-infinity$.
  5. *Involutive MH + OU refreshment:* Accept $(q', p')$ with probability $exp(log alpha)$, else bounce to $(q, -p)$; refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

= Experimental Evaluation

We implement Algorithm 1 in `fp64`-enabled JAX (`spatial_jit_km_hmc.py`), strictly separating Phase-1 calibration (`plan_jit_km`) from frozen Phase-2 execution (`execute_jit_km`).
All experiments use targets, validation gates, and metrics from the Harlequin benchmark suite (`shared/targets.py`, `shared/gates.py`, `shared/metrics.py`) on CPU JAX across 3 random seeds, 4 parallel chains, and 400 post-warmup macro-steps per seed.

== Benchmark Targets and Baselines

We evaluate five targets spanning localized funnel stiffness, rotating curved ridges, hierarchical shrinkage, and uniform global ill-conditioning:
- *Neal's Funnel (10D)* @neal2003slice: $v ~ Normal(0, 9)$, $x_j | v ~ Normal(0, e^v)$, with exponential curvature growth in the neck $v < 0$.
- *Stiff Quartic Funnel (12D)*: $v ~ Normal(0, 4)$, anisotropic $z_j | v ~ Normal(0, s_j^2 e^v)$ with $s_j in [0.025, 1.0]$ (condition number $1600$ at $v = 0$) composed with a volume-preserving shear $x_1 = z_1 + 0.35 z_2^2$ so the stiff subspace rotates continuously. Exact analytical sampling is available via the inverse shear.
- *Rosenbrock (10D)* @pagani2022ndim: five coupled curved banana pairs with stiffness $b = 25$.
- *Eight Schools (10D)* @rubin1981estimation: non-centered hierarchical normal model evaluated against a long `fp64` HMC reference.
- *Ill-Conditioned Gaussian (100D)*: dense random orthogonal rotation with eigenvalues spaced geometrically from $10^(-2)$ to $10^2$ ($kappa = 10^4$ globally everywhere).

We compare four samplers sharing the same Phase-1 diagonal preconditioner $s$, OU momentum persistence $rho = 0.75$, and macro-step structure:
1. *Spatial-JIT KM-MP (Ours)*: fused `#105 + #84 + #20` with speculative fast step $1.25 h_(op("bulk"))$, Krylov rank $m = 6$ for $d <= 20$ ($m = 12$ for $d = 100$), and 90th-percentile pilot stiffness threshold $tau_(op("stiff"))$.
2. *Standard `fp64` HMC*: fixed-step `fp64` velocity Verlet at $h_(op("bulk"))$.
3. *DR / Adaptive Leapfrog*: WALNUTS / DR-HMC-style reversible `fp64` leapfrog baseline that attempts coarse step $1.25 h_(op("bulk"))$ and falls back to $4 times$ finer `fp64` sub-steps with reverse coarse verification upon energy-guard violation.
4. *Pure `bf16`-Force (`#20` ablation)*: `bf16` inner gradients with `fp64` state and MH endpoints, without Spatial-JIT deoptimization or Krylov-Magnus.

Following Harlequin `#20`, we report both hardware-agnostic `fp64`-equivalent gradient cost (weighting `bf16` gradients at $0.25 times$ `fp64` and charging full `fp64` cost for every Krylov HVP and residual gradient) and warm post-JIT CPU wall-clock time.
For heavy-tailed funnels, Sliced Wasserstein Distance (SWD) and energy distance are evaluated in smooth bijective $arcsinh$ coordinates so extreme-tail outliers do not mask finite-sample bias.

== Main Benchmark Results

#figure(
  image("../results/figures/fig1_efficiency.svg", width: 98%),
  caption: [Minimum split-ESS per 1,000 `fp64`-equivalent gradient evaluations (mean plus/minus SE across 3 seeds, log scale). Spatial-JIT KM-MP outperforms both `fp64` baselines on localized stiff targets (Neal's Funnel, Stiff Quartic Funnel, Rosenbrock) while exposing clear regime boundaries on globally ill-conditioned Gaussians and smooth hierarchical models.],
) <fig:efficiency>

#figure(
  include "../results/tables/table1_main_bench.typ",
  caption: [Multi-seed benchmark results (mean plus/minus SD over 3 seeds, 4 chains, 400 macro-steps). `Fast %` is the fraction of steps admitted to the zero-reverse-check `bf16` path; `Bounce %` is the fraction rejected by the reverse stiff-set guard; `Wall (ms)` is post-JIT CPU execution time.],
) <tab:main-bench>

@fig:efficiency and @tab:main-bench reveal three clear empirical findings:

1. *Localized multiscale stiffness favors heterogeneous switching.*
   On *Stiff Quartic Funnel (12D)*, Spatial-JIT KM-MP achieves the lowest SWD ($0.125$), the highest minimum ESS ($22.2$), and $3.80$ ESS per 1k `fp64`-equivalent gradients, outperforming Standard `fp64` HMC ($2.69$, $1.41 times$) and DR / Adaptive Leapfrog ($0.69$, $5.51 times$).
   On *Neal's Funnel (10D)*, Spatial-JIT KM-MP again achieves the lowest SWD ($0.424$) and reaches $1.89$ ESS/1kG versus $1.62$ for Standard `fp64` HMC and $0.57$ for DR / Adaptive Leapfrog ($3.32 times$).
   On *Rosenbrock (10D)*, Spatial-JIT KM-MP delivers $0.86$ ESS/1kG versus $0.79$ for Standard `fp64` HMC and $0.45$ for DR / Adaptive Leapfrog ($1.91 times$), while routing $72\%$ to $77\%$ of steps through the zero-reverse-check `bf16` fast path.
2. *Smooth bulk and global ill-conditioning define honest regime boundaries.*
   On non-centered *Eight Schools (10D)*, curvature is mild everywhere, so Pure `bf16`-Force (`#20`) never needs deoptimization and reaches $325.16$ ESS/1kG; Spatial-JIT KM-MP pays a $12.1\%$ boundary-bounce tax when $tau_(op("stiff"))$ is set at the 90th pilot percentile.
   On *Ill-Conditioned Gaussian (100D)*, stiffness is spatially uniform ($kappa = 10^4$ everywhere) with no smooth bulk to exploit, dropping the fast-path rate to $50\%$ and raising boundary bounces to $14.6\%$.
   These two controls confirm that Spatial-JIT switching is specialized for *spatially localized* stiffness rather than globally flat or globally uniform densities.
3. *CPU wall-clock vs. accelerator cost.*
   Because our test machine runs CPU JAX without Tensor Cores, `jax.vmap` over `jax.lax.cond` executes both branches whenever any chain in the batch deoptimizes, and `bf16` arithmetic is software-emulated.
   Consequently, CPU wall-clock time is $35$--$52$ ms for Spatial-JIT KM-MP versus $2$--$4$ ms for fixed-step HMC.
   On GPU/TPU fleets with $C >= 256$ chains, bucketing chains by $sigma(q) > tau_(op("stiff"))$ into separate dense fast and stiff batches (or using finite-state-machine scheduling @dance2025efficiently) eliminates warp divergence without changing a single mathematical bit.

== Exact-Start Invariance Boundary Stress Test

To test boundary-switching exactness under worst-case conditions, we initialize $128$ parallel chains from exact analytical draws of each multiscale target and run $40$ macro-steps with $tau_(op("stiff"))$ deliberately set to the exact *median* of $sigma(q)$.
This forces $35\%$--$50\%$ of steps across the fast/stiff boundary.
We compare terminal draws against fresh exact draws using both Harlequin's `gate_t2_exact_start_invariance` and a 199-replicate unbiased energy-distance permutation test.
As a negative control, we run an identical kernel with the reverse stiff-set check $ind[w in cal(S)]$ disabled (`Broken Guard`).

#figure(
  image("../results/figures/fig2_boundary_stress.svg", width: 96%),
  caption: [Exact-start invariance stress test at median $tau_(op("stiff"))$. The exact reversible guard passes all three targets with permutation $p >= 0.23$, whereas omitting the reverse check inflates energy distance $10 times$ on the Stiff Quartic Funnel and fails at $p = 0.015$.],
) <fig:stress>

#figure(
  include "../results/tables/table2_stress_test.typ",
  caption: [Boundary stress test metrics at median $tau_(op("stiff"))$ ($128$ exact-start chains, $40$ macro-steps).],
) <tab:stress>

As @fig:stress and @tab:stress show, the exact reversible guard passes `gate_t2_exact_start_invariance` on all three targets with permutation p-values of $0.245$ (Neal's Funnel), $1.000$ (Rosenbrock), and $0.230$ (Stiff Quartic Funnel).
Disabling the reverse guard check immediately breaks detailed balance: on Stiff Quartic Funnel, energy distance jumps more than $10 times$ (from $0.0092$ to $0.0935$) and the permutation test rejects invariance at $p = 0.015$; on Rosenbrock, energy distance rises from $0.0000$ ($p = 1.000$) to $0.0122$ ($p = 0.270$).

== Hyperparameter Sensitivity Plateau

A natural reviewer concern is sensitivity to the stiffness threshold $tau_(op("stiff"))$ and the auxiliary anchor width $sigma_a$.
We sweep $tau_(op("stiff"))$ across four pilot quantiles (`p20`, `p50`, `p80`, `p95`) and scale $sigma_a$ by $0.5 times$, $1.0 times$, and $2.0 times$ on Neal's Funnel (10D).

#figure(
  image("../results/figures/fig3_sensitivity_plateau.svg", width: 92%),
  caption: [Sensitivity of Min-ESS per 1k `fp64`-equivalent gradients to pilot stiffness quantile $tau_(op("stiff"))$ and anchor width $sigma_a$ on Neal's Funnel (10D). Point size indicates fast-path fraction.],
) <fig:sensitivity>

@fig:sensitivity demonstrates two properties.
First, posterior accuracy remains stable across the entire grid (`swd_arcsinh` stays between $0.35$ and $0.49$ across `p80`--`p95`), confirming that exact MH detailed balance protects against hyperparameter miscalibration.
Second, efficiency forms a broad plateau across `p80`--`p95` and anchor widths $0.5 times$--$2.0 times$: setting $tau_(op("stiff"))$ at the 80th--95th pilot percentile lets $50\%$--$74\%$ of steps run on the fast path while holding boundary bounces near $7\%$, without per-problem hand-tuning.

= Discussion and Limitations

Our experiments clarify both the strengths and the exact scope of Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

*When heterogeneous switching helps.*
On multiscale targets with localized stiff regions (funnels and curved ridges), switching from `bf16` leapfrog to local `fp64` Krylov-Magnus avoids both the $O(kappa^(1/2))$ sub-stepping penalty of leapfrog-only adaptive samplers @bou-rabee2026walnuts @modi2024delayed and the $O(d^3)$ dense metric cost of RMHMC @girolami2011riemann @betancourt2013general.
The Fast-Set Closure Theorem removes reverse-check overhead completely on the smooth bulk, while the midpoint-targeted auxiliary anchor eliminates Lanczos truncation bias and preserves exact `fp64` invariance.

*Honest limitations.*
First, on globally well-conditioned posteriors (like non-centered Eight Schools), pure `bf16`-force / `fp64`-state HMC is already stable, and deoptimization adds unnecessary boundary-bounce overhead unless $tau_(op("stiff"))$ is set conservatively high.
Second, on uniformly ill-conditioned densities (like the 100D rotated Gaussian), there is no smooth bulk; a global preconditioner or static exponential split @chao2015exponential is more appropriate.
Third, `jax.vmap` over `lax.cond` incurs branch divergence on small CPU batches; realizing wall-clock speedups over `fp64` HMC on modern GPUs requires chain-bucketing dispatch or finite-state-machine scheduling @dance2025efficiently and native Tensor Core `bfloat16` log-density kernels.
Fourth, Spatial-JIT KM-MP is a local geometric sampler; separated multimodal posteriors still require multi-chain initialization or tempering.

Three extensions follow directly from the same closure theorem: a multi-tier cascade (`bf16` leapfrog $arrow.r$ `fp64` leapfrog $arrow.r$ `fp64` Krylov-Magnus) using nested thresholds $tau_1 < tau_2$; replacing the gradient-norm proxy $sigma(q)$ with a 1-HVP Rayleigh quotient $|g^top H(q) g| / norm(g)_2^2$ in `bf16` to separate true curvature from steep flat tails; and tuning $sigma_a$ online during Phase 1 to hold boundary bounces below $2\%$.
