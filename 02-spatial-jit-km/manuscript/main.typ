#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
  subtitle: "Exact-Arithmetic Target Invariance, IEEE-754 Hardening, and an Empirical Ablation of 3-Tier Spatial Switching",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hamiltonian Monte Carlo (HMC) faces two distinct bottlenecks: homogeneous `fp64` force evaluations waste precision across smooth bulk regions, while explicit leapfrog stalls behind the $h < 2 / sqrt(lambda_(max))$ stability ceiling on stiff multiscale targets. We establish two exact-arithmetic geometric HMC primitives that preserve the `fp64` target invariant law without truncation or quantization bias: (i) *`bf16`-force / `fp64`-state canonical shears* (Proposition 1), which keep $(q, p)$ and endpoint Metropolis-Hastings (MH) evaluations in `fp64` while restricting `bfloat16` arithmetic to a position-only force oracle; and (ii) *Anchored Matrix-Free Shifted Krylov-Magnus HMC* (Theorem 1), which integrates stiff modes analytically via $m$ CGS-reorthogonalized Lanczos Hessian-vector products (HVPs) around a flip-antisymmetric auxiliary midpoint anchor with zero Lanczos truncation bias. We also document three IEEE-754 hardening fixes backported from our Rust implementation (near-mode `e_0` curvature-proxy fallback, strict Tier-1/Tier-2 reverse-tier checks closing `bf16`-cell boundary leaks, and single-rounded bit-level `f64 -> bf16` conversion). Across a converged CPU comparison ($hat(R) <= 1.018$, 1,500 steps), `Pure bf16-Force HMC` retains $85\%$ to $94\%$ of `fp64` HMC's uniform-weight efficiency (`98.00` vs. `115.02` on non-centered Eight Schools; `90.70` vs. `96.28` on 10D Student-$t$) while reaching $3.41 times$ to $3.77 times$ modeled `ESS/1kG`. Validating Proposition 1 on native Tensor Core hardware (Google Colab *NVIDIA L4*, dense Bayesian logistic regression $N = 65,536, d = 256, B = 64$ chains, 3 seeds), native `bf16` forces run $24.76 times$ faster than `fp64` ($1.70 times$ faster than `fp32`), yielding a *$9.29 times$ end-to-end wall-clock speedup* (`5.18 s` vs. `48.10 s`, `4,943` vs. `532` `ESS/s`, `1.32x` faster than `fp32`-force) at matched accuracy (`acc = 0.903` vs. `0.908`, max $|z| = 0.0118$, $hat(R) <= 0.9996$). Meanwhile, `Always-KM` resolves a 12D $kappa = 10^6$ rotated oscillator at `15.48` uniform (`25.27` modeled) `ESS/1kG` ($108 times$ / $177 times$ 4-step `fp64` HMC; $28.05 times$ trajectory-matched `fp64` HMC). Evaluating a hard-partition *3-Tier Spatial-JIT* cascade (`bf16` LF $arrow.r$ `fp64` LF $arrow.r$ KM, Lemma 1) as an ablation reveals that `Pure bf16-Force HMC` outperforms the 3-tier cascade on every standard target (`1.74x` to `4.56x` modeled, `1.74x` to `1.79x` uniform on converged runs) while `Always-KM` matches it identically on stiff oscillators without guard overhead; we therefore recommend deploying the two primitives individually or coupling them via soft stochastic GIST selection rather than hard bounce partitions.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "exponential integrators",
    "Krylov-Magnus",
    "mixed-precision MCMC",
    "canonical shears",
    "IEEE-754 hardening",
  ),
  bib-path: "/02-spatial-jit-km/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.0pt)

= Introduction

Hierarchical Bayesian models such as Neal's funnel @neal2003slice, hierarchical Eight Schools @rubin1981estimation (both centered and non-centered parameterizations), curved Rosenbrock ridges @pagani2022ndim, and stiff differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb have local curvature that varies by several orders of magnitude across the typical set.
Standard Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc and the No-U-Turn Sampler (NUTS) @hoffman2014nouturn rely on a single global step size $h$.
In a locally harmonic region where the mass-whitened Hessian has largest eigenvalue $lambda_(max)$, explicit velocity Verlet faces the linear stability limit $h < 2 / sqrt(lambda_(max))$; on multiscale targets, a single global $h$ small enough for the stiffest region spends most of its gradient budget crawling through well-conditioned regions.

Recent work has addressed multiscale geometry by adapting the leapfrog step size locally along each trajectory.
Within-Orbit Adaptive Leapfrog NUTS (WALNUTS) @bou-rabee2026walnuts and locally adaptive HMC @tran2026locally shrink the step size dyadically inside macro-intervals and enforce reversibility through forward-backward step-size checks or Gibbs Self-Tuning (GIST) weights @bou-rabee2026gist @bou-rabee2024localgist.
Delayed-Rejection HMC (DR-HMC) @modi2024delayed and DR-G-HMC @turok2024sampling fall back to finer leapfrog step sizes after a proposal is rejected.
In their standard formulations and tested implementations, these methods have two limitations.
First, they stay inside one integrator class (explicit leapfrog), so crossing a stiff region still demands $O(sqrt(lambda_(max)))$ sub-steps.
Second, their reference implementations run every force evaluation in homogeneous full precision (`fp64` or `fp32`), even across flat regions where reduced-precision forces suffice.

A parallel line of research attacks linear stiffness with exponential integrators @hochbruck2010exponential @blanes2009magnus, split HMC (analytic Gaussian flow plus residual kicks), mollified-impulse integrators, or position-dependent Riemannian metrics @girolami2011riemann @betancourt2013general.
Exponential HMC @chao2015exponential splits the potential using a single global Gaussian approximation, which works when stiff modes are globally fixed but degrades when stiff directions rotate or change scale locally.
Riemannian Manifold HMC (RMHMC) @girolami2011riemann and SoftAbs @betancourt2013general adapt the metric continuously, at an $O(d^3)$ dense factorization cost per step.
Hardware-aware MCMC studies @sountsov2024running @hoffman2021chees warn that `bfloat16` arithmetic inside leapfrog steps degrades energy conservation. Recent mixed-precision bounds @solinas2026neural analyze asymptotic bias in discrete Metropolis-Hastings; they do not construct invariant continuous HMC kernels.

In this paper, we formulate and analyze two standalone, exact-arithmetic geometric HMC primitives and evaluate a hard-partition 3-tier switching cascade (`3-Tier KM-MP`) that combines them as an empirical ablation:
1. *`bf16`-Force / `fp64`-State Canonical Shears (Proposition 1):* Keeping canonical state $(q, p)$ and endpoint Metropolis-Hastings (MH) evaluations in `fp64` while restricting `bfloat16` arithmetic to a deterministic position-only force oracle preserves Lebesgue measure and exact $F$-reversibility without requiring differentiability of the quantized force.
2. *Anchored Matrix-Free Shifted Krylov-Magnus HMC (Theorem 1):* Linearizing local curvature around a flip-antisymmetric auxiliary midpoint anchor $a ~ r(a | q, p)$ via $m$ CGS-reorthogonalized Lanczos Hessian-vector products (HVPs) @lanczos1950iteration ($O(m^2 d + m^3)$ basis assembly, $O(m d)$ per modal application) and integrating the shifted harmonic core analytically inside symmetric Strang splitting eliminates the explicit leapfrog stability ceiling on fixed-subspace stiff modes with zero Lanczos truncation bias at the invariant-law level.
3. *Empirical Ablation of Hard-Partition 3-Tier Spatial-JIT Switching (Lemma 1):* We also test combining both primitives with an intermediate `fp64` leapfrog tier via disjoint flip-symmetric phase-space guards ($cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$). Across both converged ($hat(R) <= 1.018$) and standard benchmarks, however, `Pure bf16-Force HMC` strictly dominates the 3-tier cascade on all non-stiff targets, while `Always-KM` matches the 3-tier cascade identically on stiff oscillators without guard overhead. We also backport three IEEE-754 hardening improvements from our Rust engine (`numenomics-gpu`) that close finite-precision `bf16`-boundary and near-mode curvature-proxy defects, and discuss why soft stochastic GIST tier selection @bou-rabee2026gist or single-tier variational exponential-force integrators are preferable to hard bounce partitions.

#figure(
  table(
    columns: 6,
    align: (left, left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Method*], [*Adaptation*], [*Integrator*], [*Reversibility*], [*Ref. Precision*], [*Stiffness Cost*]),
    table.hline(stroke: 0.6pt),
    [WALNUTS @bou-rabee2026walnuts], [Dyadic micro-step $epsilon_i$], [Leapfrog only], [Backward micro-step check], [Homog. `fp64`], [$O(sqrt(lambda_(max)))$ sub-steps],
    [DR-HMC @modi2024delayed], [Rejection fallback], [Leapfrog only], [Delayed-rejection MH], [Homog. `fp64`], [Coarse + fine leapfrog],
    [Exp-HMC @chao2015exponential], [Static global split], [Global exponential], [Symmetric splitting], [Homog. `fp64`], [$O(d^3)$ one-time cov.],
    [RMHMC @girolami2011riemann], [Local metric $G(q)$], [Implicit leapfrog], [Fixed-point solves], [Homog. `fp64`], [$O(d^3)$ per step],
    [*3-Tier KM-MP (Ours)*], [*Nested 3-tier guards*], [*`bf16` LF $arrow.r$ `fp64` LF $arrow.r$ KM*], [*Nested Closure*], [*`bf16` / `fp64`*], [*$m$ HVPs + $n_(op("stiff")) + 1$ res. grads*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning Spatial-JIT Krylov-Magnus Mixed-Precision HMC against multiscale and geometric HMC methods. Ref. Precision lists the precision used in standard reference implementations, not an algorithmic restriction; Section 3 compares against a custom 2-level reversible leapfrog baseline and BlackJAX NUTS, not full WALNUTS or DR-HMC.],
) <tab:positioning>

= Mathematical Formulation

We target a continuous-space potential $U : RR^d -> RR$ with canonical density $pi(z) prop exp(-H(z))$ on phase space $z = (q, p) in RR^(2 d)$, where $M = diag(m_1, dots, m_d)$ is a frozen diagonal mass matrix with inverse square root $s = M^(-1/2)$, and
$ H(q, p) = U(q) + 1/2 norm(s dot.o p)_2^2. $ <eq:hamiltonian>
In implementation, endpoint evaluations use IEEE-754 `fp64` ($H_(op("fp64"))$).
Let $F(q, p) = (q, -p)$ denote the momentum-flip involution, which satisfies $F compose F = op("id")$, $|det nabla F| = 1$, and $H(F(z)) = H(z)$.
All mass matrices, step sizes, and guard thresholds are frozen in a Phase-1 planning stage separated from Phase-2 sampling, so no ongoing adaptation occurs during Phase 2.

== Mixed-Precision Fast Path: `bf16` Forces with `fp64` Canonical Shears

Updating $(q, p)$ directly in `bfloat16` (which has an 8-bit significand, spacing $2^(-7)$, and rounding error at most $2^(-8)$) breaks bijective invertibility.
We keep $(q, p)$ in `fp64` and restrict `bfloat16` arithmetic to a deterministic force oracle:
$ g_(op("bf16"))(q) := op("cast")_(op("fp64"))(op("cast")_(op("bf16"))(nabla U_(op("bf16"))(op("cast")_(op("bf16"))(q)))). $ <eq:bf16-oracle>
Each substep of the fast macro-integrator $Phi_(op("fast"))$ applies $n_(op("fast"))$ velocity Verlet steps of size $h_(op("fast"))$ in `fp64`:
$ p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q), quad q arrow.l q + h_(op("fast")) (s^2 dot.o p), quad p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q). $ <eq:fast-verlet>

#proposition(title: "Lebesgue Measure Preservation and Reversibility of Quantized-Force Shears")[
  Let $g : RR^d -> RR^d$ be any finite measurable map depending solely on position $q$.
  In exact real arithmetic, the velocity Verlet composition $Phi_(op("fast"))$ in @eq:fast-verlet is Lebesgue measure-preserving and strictly $F$-reversible:
  $ F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1). $
  Moreover, for the piecewise-constant quantized-input oracle $g_(op("bf16"))$ in @eq:bf16-oracle, $nabla Phi_(op("fast"))(z)$ exists and satisfies $det nabla Phi_(op("fast"))(z) = 1$ Lebesgue-almost everywhere (away from the measure-zero union of quantization cell boundaries and their preimages under measure-preserving substeps).
] <prop:mp-shear>

#proof[
  Write one substep as $Phi_h = K_(h/2) compose D_h compose K_(h/2)$, where the kick map is $K_t(q, p) = (q, p - t g(q))$ and the drift map is $D_h(q, p) = (q + h s^2 dot.o p, p)$.
  In exact real arithmetic, each kick translates $p$ by a function of $q$ alone, so $(K_t)^(-1) = K_(-t)$ holds identically and $K_t$ preserves Lebesgue measure by Fubini's theorem without requiring differentiability of $g$.
  Similarly, $D_h$ translates $q$ by a function of $p$ alone and preserves Lebesgue measure with $(D_h)^(-1) = D_(-h)$.
  For momentum reversal, $F compose K_t compose F(q, p) = (q, p + t g(q)) = K_(-t)(q, p) = K_t^(-1)(q, p)$ and $F compose D_h compose F(q, p) = (q - h s^2 dot.o p, p) = D_h^(-1)(q, p)$.
  Because $Phi_h$ is palindromic, $F compose Phi_h compose F = K_(-h/2) compose D_(-h) compose K_(-h/2) = Phi_h^(-1)$.
  Induction over $n_(op("fast"))$ substeps gives $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$ and Lebesgue measure preservation.
  For the specific quantized oracle @eq:bf16-oracle, $g_(op("bf16"))$ is locally constant inside open `bf16` rounding cells (classical derivative $0$), and each measure-preserving substep pulls back measure-zero boundary sets to measure-zero sets, yielding $det nabla Phi_(op("fast"))(z) = 1$ Lebesgue-a.e.
]

*Floating-point caveat and boundary check.*
Proposition 1 is an exact real-arithmetic statement. In IEEE-754 binary64 arithmetic, finite-precision addition is not strictly bijective, and a tiny `fp64` drift rounding error across a `bf16` cell boundary can change a whole quantized kick and flip a guard predicate.
We verified this explicitly on CPU for $U(q) = q^2 / 2$, $s = 1$, $h_(op("fast")) = 0.1$, $n_(op("fast")) = 1$, $tau_1 = 100$, and $Delta H_1 = 0.06$: at the targeted near-boundary state $q = 1 + 2^(-8) + 2^(-24), p = -80$, the forward energy change is $+0.048742$ (admitted) while the reverse trial from the flipped endpoint gives $-0.079992$ (excluded), with round-trip errors $2.22 times 10^(-16)$ in $q$ and $3.91 times 10^(-4)$ in $p$.
Across $2,000$ standard-normal test draws on the same setup, $0 / 2,000$ forward/reverse guard disagreements occurred (though this check has negligible power, roughly $10^(-13)$ per evaluation, to hit a boundary cell).
Even in exact arithmetic, `bf16` force quantization still affects trajectory paths, tier routing, acceptance probability, and autocorrelation, while leaving the invariant distribution unchanged because the Metropolis-Hastings (MH) ratio evaluates $H_(op("fp64"))$ at the endpoints @rasmussen2003gaussian.

== Recursive 3-Tier Curvature Guards and Nested Closure

A naive gradient-norm stiffness proxy $sigma_(op("grad"))(q) = norm(s dot.o g_(op("bf16"))(q))_2$ conflates steep linear slopes in smooth tails with high curvature, triggering false deoptimizations and boundary bounces even on well-conditioned densities.
To measure local curvature heuristically without touching momentum $p$, we define a directional Rayleigh-quotient curvature proxy via forward-mode automatic differentiation of the `bf16`-casted gradient oracle $g_(op("bf16"))$:
$ sigma_(op("curv"))(q) := |u(q)^top (s dot.o cal(J)_(g_(op("bf16")))(q)[s dot.o u(q)])|, $ <eq:curv-proxy>
where $tilde(g)(q) = s dot.o g_(op("bf16"))(q)$ is the whitened `bf16`-quantized gradient, $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + epsilon)$ ($epsilon = 10^(-12)$), and $cal(J)_(g_(op("bf16")))(q)[v]$ denotes JAX's forward-mode JVP of `grad_u_bf16` at $q$ along tangent $v = s dot.o u(q)$ (which casts both primal $q$ and tangent $v$ through `bf16` and casts the JVP output to `bf16` before returning `fp64`).
Because tangent and output casts pass through `bf16`, @eq:curv-proxy approximates but is not algebraically identical to the unrounded smooth Hessian applied to $s dot.o u(q)$; it depends on $q$ alone and is therefore $F$-invariant.
If any entry of $g_(op("bf16"))(q)$ or the JVP is non-finite, we set $sigma_(op("curv"))(q) = infinity$.
Normalizing $u(q)$ ($norm(u)_2 <= 1$) mitigates overflow in the JVP tangent, though extreme preconditioner entries in $s$ can still underflow or overflow `bf16`.
As a heuristic routing rule, @eq:curv-proxy has a known blind spot: whenever $nabla U(q)$ is nearly orthogonal to a stiff eigenspace (for example near a mode or saddle), or when opposite-sign eigenvalues cancel on an indefinite Hessian, the single directional quotient can underestimate $lambda_(max)$.
Exact target invariance never requires $sigma_(op("curv"))$ to bound $lambda_(max)$; it relies solely on flip-symmetry of the endpoint guards below.
During Phase-1 planning we set $tau_1 = max(q_(0.90)(sigma_(op("curv"))), 2 / h_(op("fast"))^2)$ and $tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ (using $q_(0.80)$ and capped $h_(op("fast")) = min(1.5 h_(op("bulk")), 0.22)$ on the 100D Gaussian); note that taking the maximum with a pilot quantile can place $tau_1$ above the nominal harmonic stability scale $2 / h_(op("fast"))^2$.

In a 2-tier scheme (`bf16` leapfrog $arrow.r$ `fp64` Krylov-Magnus), every state that leaves the `bf16` fast set (even one failing only due to `bf16` rounding error or moderate curvature) pays $m$ Lanczos HVPs and auxiliary-anchor variance.
To avoid this waste without sacrificing exact invariance, we introduce two flip-symmetric endpoint admission predicates $A_1, A_2 : RR^(2 d) times RR^(2 d) -> {0, 1}$:
$ A_k(z, z') := ind[op("finite")(z, z') and max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) <= tau_k and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_k], quad k in {1, 2}. $ <eq:guard>
Because $sigma_(op("curv"))$ depends strictly on position $q$ (never on $p$) and $H_(op("fp64"))(F(z)) = H_(op("fp64"))(z)$, both predicates are strictly flip-symmetric:
$ A_k(z, z') = A_k(F(z'), F(z)) quad forall z, z' in RR^(2 d), quad k in {1, 2}. $ <eq:guard-sym>
While $sigma_(op("curv"))$ is position-only, $A_k(z, z')$ depends on both $q$ and $p$ through the trial endpoint $z' = Phi_k(z)$ and its energy error.
Let $Phi_1 = Phi_(op("fast"))$ be the Tier-1 `bf16`-force / `fp64`-state leapfrog map ($h_(op("fast")), n_(op("fast"))$) and $Phi_2 = Phi_(op("mid"))$ be the Tier-2 `fp64` leapfrog map ($h_(op("mid")), n_(op("mid"))$).
We partition phase space disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$:
$ cal(F)_1 := {z : A_1(z, Phi_1(z)) = 1}, quad cal(F)_2 := {z in cal(F)_1^c : A_2(z, Phi_2(z)) = 1}, quad cal(S) := (cal(F)_1 union cal(F)_2)^c. $ <eq:partition>

#lemma(title: "Recursive Nested Closure")[
  Let $Phi_1, dots, Phi_(K-1)$ be Lebesgue measure-preserving, $F$-reversible maps on $RR^(2 d)$ with flip-symmetric predicates $A_1, dots, A_(K-1)$ (whose thresholds $(tau_k, Delta H_k)$ may be arbitrary and need not be nested), and define recursively $cal(F)_k := {z in.not union.big_(j < k) cal(F)_j : A_k(z, Phi_k(z)) = 1}$.
  Then in exact arithmetic, for every tier $k in {1, dots, K-1}$ and every state $z in cal(F)_k$, the time-reversed image $w = F(Phi_k(z))$ automatically satisfies $A_k(w, Phi_k(w)) = 1$.
  Consequently:
  1. For Tier 1 ($k = 1$), $cal(F)_1$ is closed under $F compose Phi_1$: $w in cal(F)_1$ holds without reverse checks.
  2. For Tier $k >= 2$, verifying $w in cal(F)_k$ reduces to checking only the lower-tier exclusion $w in.not union.big_(j < k) cal(F)_j$, without reverse evaluations of $Phi_k$.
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

In IEEE-754 `fp64`, finite-precision rounding can flip an indicator $A_k$ near quantization or guard thresholds (as illustrated by our boundary check above). Away from such boundary discrepancies, Lemma 1 has three logical-work consequences for our $K = 3$ cascade:
First, Tier 1 ($cal(F)_1$) requires no reverse checks and accepts with the `fp64` ratio $min(1, exp(H_(op("fp64"))(z) - H_(op("fp64"))(z')))$.
Second, Tier 2 ($cal(F)_2$) handles `bf16` rounding failures and moderate-curvature states using $(n_(op("mid")) + 1)$ `fp64` gradients, no Krylov HVPs, and no anchor variance (in addition to its guard probes and any rejected Tier-1 trial trajectory), checking only $w in.not cal(F)_1$ (which short-circuits without reverse `bf16` integrations whenever $sigma_(op("curv"))(q') > tau_1$).
Third, both Tier 1 and Tier 2 short-circuit before running leapfrog whenever $sigma_(op("curv"))(q) > tau_k$ (since $max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) > tau_k$ guarantees $A_k = 0$), routing extreme-stiffness states straight to Tier-3 Krylov-Magnus with no logical leapfrog evaluations.

== Midpoint-Targeted Auxiliary-Anchor Shifted Krylov-Magnus

When $z in cal(S)$, linearizing the Hessian around the start point $q$ breaks time-reversibility; while the canonical implicit midpoint method is symplectic for a smooth Hamiltonian, linearizing an explicit splitting around an un-anchored heuristic midpoint breaks unit-Jacobian volume preservation.
We avoid both errors by introducing a stochastic auxiliary anchor $a in RR^d$ on an extended state space $(z, a)$, following the involutive MCMC framework @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating.
Freezing a single anchor $a$ over the macro-segment yields a constant-coefficient linear split (a frozen-coefficient quadratic/linear split inspired by single-point Magnus splitting @magnus1954exponential @blanes2009magnus, without claiming time-ordered Magnus accuracy for the stochastic anchor) integrated analytically inside symmetric Strang splitting.

*Step 1: Flip-antisymmetric midpoint anchor with Phase-1 width calibration.*
Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2). $ <eq:anchor-mean>
Here the whitened displacement satisfies $norm(s^(-1) dot.o (mu_a(q, p) - q))_2 <= |c_a| R$ (strictly $< |c_a| R$ for $c_a != 0$, with Euclidean bound $|c_a| R norm(s)_infinity$) and is odd in $p$, with $R = 3 sqrt(d)$. Choosing $c_a = 1/2 n_(op("stiff")) h_(op("stiff"))$ aims $mu_a(q, p)$ and $mu_a(q', -p')$ toward a shared region along the segment; exactness relies only on evaluating $log r(a | q', -p') - log r(a | q, p)$ in the MH ratio.
During Phase-1 planning, we evaluate four candidate widths $sigma_a in {0.75, 1.0, 1.5, 2.25} times max(n_(op("stiff")) h_(op("stiff")), 0.75)$ on 16 pilot states spanning the top quartile of $sigma_(op("curv"))(q)$.
For each candidate, we run one Krylov-Magnus proposal per pilot state (assigning zero acceptance to any non-finite proposal or non-finite anchor log-ratio) and maximize $hat(alpha)_(op("stiff")) - op("bounce_rate") - 0.15 sqrt(op("Var")(op("clip")(log r_(op("ratio")))))$, where the pilot bounce term uses the sufficient reverse-exclusion condition $sigma_(op("curv"))(q') > tau$ (its complement is a conservative bounce proxy). We freeze the winning $sigma_a$ inside the immutable plan before Phase-2 sampling begins; for any fixed frozen plan, the Phase-2 kernel is $pi$-invariant with no ongoing adaptation (reusing the pilot's terminal state as the Phase-2 start does not by itself imply the starting draw has exact law $pi$ conditional on the fitted plan).

*Step 2: Matrix-free positive-curvature Lanczos operator.*
Holding $a$ frozen, shift to canonical whitened coordinates $tilde(q) = s^(-1) dot.o (q - a)$ and $tilde(p) = s dot.o p$ (preserving $d q and d p = d tilde(q) and d tilde(p)$).
Compute $tilde(g)_0$ by zeroing any non-finite component of $s dot.o nabla U_(op("fp64"))(a)$, and seed $v_1(a) = tilde(g)_0 / norm(tilde(g)_0)_2$ when $norm(tilde(g)_0)_2 > 10^(-12)$ is finite (otherwise falling back to $e_0$).
Run $m$ steps of single-pass Classical Gram-Schmidt (CGS) reorthogonalized Lanczos @lanczos1950iteration on the whitened `fp64` Hessian-vector product $tilde(H)(a) v = s dot.o (nabla^2 U_(op("fp64"))(a)(s dot.o v))$ (zeroing non-finite HVP entries), storing basis vectors as *rows* of $Q_m in RR^(m times d)$ (orthogonality loss in floating point from single-pass CGS is not bounded by the exact-arithmetic proof).
If lucky breakdown occurs at step $r <= m$ ($beta_r <= 10^(-10)$), the off-diagonal coupling is zeroed and remaining rows of $Q_m$ are zero-padded so the active Krylov subspace has orthonormal rank $r$.
Building the basis costs $m$ `fp64` HVPs, $O(m^2 d)$ CGS orthogonalization and Ritz-vector assembly work, an $O(m^3)$ symmetric tridiagonal eigensolve $T_m = U_m diag(lambda_1, dots, lambda_m) U_m^top$ (with a deterministic measurable eigenvector selection at degenerate Ritz values), and $O(m d + m^2)$ storage; once built, each modal application costs $O(m d)$.
We cap eigenvalues at $10^8$, set $omega_j = sqrt(max(lambda_j, 0))$, and define the active positive mode set $I_+ := {j : omega_j > omega_(min)}$ with $omega_(min) = 10^(-3)$ (note that $|I_+| <= r <= m$):
$ tilde(A)_m^+(a) := sum_(j in I_+) omega_j^2 w_j w_j^top = W_m^top diag(omega_j^2 ind[j in I_+]) W_m, quad W_m := U_m^top Q_m, $ <eq:lanczos-op>
where rows $w_j^top$ of $W_m in RR^(m times d)$ corresponding to $j in I_+$ are orthonormal.

*Step 3: Exact Shifted-Oscillator Strang splitting.*
Project $tilde(g)_0$ onto the same active set $I_+$: $hat(g)_j = (W_m tilde(g)_0)_j ind[j in I_+]$, with shifts $d_j = hat(g)_j / omega_j^2$ for $j in I_+$ and $d_j = 0$ for $j in.not I_+$ (avoiding $0/0$), and $tilde(g)_(parallel) = W_m^top hat(g)$.
Split the whitened `fp64` Hamiltonian algebraically into a shifted harmonic oscillator and a smooth residual using the identical active operator @eq:lanczos-op:
$ tilde(H)(tilde(q), tilde(p)) = underbrace(1/2 norm(tilde(p))_2^2 + 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) + tilde(g)_(parallel)^top tilde(q), tilde(H)_0(tilde(q), tilde(p); a)) + underbrace(U_(op("fp64"))(a + s dot.o tilde(q)) - 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) - tilde(g)_(parallel)^top tilde(q), tilde(R)(tilde(q); a)). $ <eq:km-split>
Each Krylov-Magnus step of size $h_(op("stiff"))$ applies symmetric Strang splitting @strang1968construction @hairer2006geometric: a residual half-kick on $tilde(p)$ using $-nabla_(tilde(q)) tilde(R)(tilde(q); a)$, an exact analytical exponential flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ via closed-form $cos(omega_j h_(op("stiff")))$ and $sin(omega_j h_(op("stiff")))$ rotations on $(c_(q,j) + d_j, c_(p,j))$ for active modes $j in I_+$ plus free drift on inactive modes ($j in.not I_+$) and on the orthogonal complement, and a second residual half-kick.
Repeating for $n_(op("stiff"))$ steps and mapping back via $(q, p) = (a + s dot.o tilde(q), s^(-1) dot.o tilde(p))$ defines the macro-map $Phi_(op("KM"))(dot ; a)$.
In persistent regression tests against a dense augmented matrix exponential, one step of $Phi_(op("KM"))$ matches to $<= 1.11 times 10^(-16)$ (and flip round-trip $<= 1.11 times 10^(-16)$) across early breakdown, indefinite Hessians, zero-gradient anchors, and the exact cutoff equality $lambda = 10^(-6)$ ($omega = 10^(-3)$), and on a $10^(10)$-eigenvalue capped test matches the dense step to $1.46 times 10^(-11)$ with flip round-trip error $8.97 times 10^(-11)$.

#theorem(title: "Pre-Refresh Skew-Detailed Balance, Target Stationarity, and Zero Lanczos Truncation Bias")[
  Assume $U$ is finite and $C^1$ on all of $RR^d$ (with Hessian-vector product existing at every $a in RR^d$) and has a deterministic measurable anchor-operator map $a |-> (W_m(a), Omega(a), I_+(a), hat(g)(a))$.
  In exact arithmetic, for every frozen anchor $a in RR^d$, the Shifted Krylov-Magnus integrator $Phi_(op("KM"))(dot ; a)$ satisfies $tilde(H)_0 + tilde(R) equiv tilde(H)$ (no Lanczos truncation bias at the invariant-law level), preserves $2 d$-dimensional Lebesgue measure fiberwise at fixed $a$, and satisfies $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.
  Define the unified involutive MH kernel $B$ that proposes $T(z) = F(Phi_k(z))$ on $cal(F)_k$ ($k in {1, 2}$) and $T_a(z) = F(Phi_(op("KM"))(z; a))$ on $cal(S)$ with acceptance probability
  $ alpha_(op("stiff"))(z -> z'; a) = ind[w in cal(S) and op("finite")(z')] dot min(1, exp(H(z) - H(z') + log r(a | w) - log r(a | z))), $ <eq:stiff-mh>
  where $z' = Phi_(op("KM"))(z; a)$ and $w = F(z')$, staying at $z$ on rejection (including non-finite proposals, which are rejected symmetrically).
  Then:
  1. $B$ satisfies *ordinary detailed balance* with respect to $pi(z) prop exp(-H(z))$.
  2. Applying the momentum flip $F$ after $B$ (accepting $Phi(z)$ and bouncing to $F(z)$ on rejection) yields a *skew-reversible* pre-refresh kernel $K_(op("MH")) = F B$ satisfying modified detailed balance $pi(d z) K_(op("MH"))(z, d z') = pi(d z') K_(op("MH"))(F(z'), F(d z))$ and preserving $pi(z)$.
  3. Composing $K_(op("MH"))$ with exact Ornstein-Uhlenbeck (OU) partial momentum refreshment $O$: $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ ($xi ~ Normal(0, I_d)$) yields a *stationary* transition kernel $O K_(op("MH"))$ preserving $pi(z)$ (Algorithm 1).
] <thm:km-exact>

#proof[
  *Zero Lanczos truncation bias.*
  In @eq:km-split, the exact same active operator $tilde(A)_m^+(a)$ (with $omega_j^2$ masked to $0$ for $j in.not I_+$) and linear shift $tilde(g)_(parallel)$ are added to $tilde(H)_0$ and subtracted from $tilde(R)$, so $tilde(H)_0 + tilde(R) equiv tilde(H)$ holds identically for every $m >= 1$ and regardless of whether Lanczos converges or encounters lucky breakdown at reduced active rank $r <= m$.
  Uncaptured low-curvature, non-positive, or inactive modes remain inside $tilde(R)$ and are integrated by the outer kicks; any splitting error is corrected at the invariant-law level by the endpoint MH ratio.

  *Fiberwise volume preservation and $F$-reversibility at fixed $a$.*
  Holding $a$ fixed across all $n_(op("stiff"))$ substeps, $W_m$, $Omega$, $I_+$, and $hat(g)$ are constants.
  Because $U$ is finite and $C^1$ on $RR^d$, each residual kick translates $tilde(p)$ by a function of $tilde(q)$ alone (Lebesgue measure-preserving by Fubini's theorem, $F$-reversible), so $Phi_(op("KM"))(dot ; a)$ is a global bijection on $RR^(2 d)$.
  On the orthonormal active rows $j in I_+$ ($|I_+| <= r <= m$, with zero-padded rows contributing zero projection and passive modal drift canceling with the complementary projection), the exact flow $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ consists of $2 times 2$ symplectic rotations with determinant $cos^2(omega_j h) + sin^2(omega_j h) = 1$ on $j in I_+$ and unit-Jacobian free drift on the complement; reversing $tilde(p)$ reverses the flow identically.
  Since the whitened change of variables is canonical ($det(s^(-1)) det(s) = 1$), the palindromic Strang composition preserves Lebesgue measure on $RR^(2 d)$ at every fixed $a$ and satisfies $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.

  *Ordinary detailed balance of $B$, skew-detailed balance of $F B$, and stationarity of $O F B$.*
  The phase space partitions disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$.
  On $cal(F)_1$, Lemma 1 guarantees $w = T_1(z) = F(Phi_1(z)) in cal(F)_1$ whenever $z in cal(F)_1$, so the accepted flux of $B$ on $cal(F)_1$ has symmetric graph measure $ind[z in cal(F)_1] ind[w in cal(F)_1] min(pi(z), pi(w)) delta_(T_1(z))(d w) d z$.
  On $cal(F)_2$, Lemma 1 guarantees $A_2(w, Phi_2(w)) = 1$ for $w = T_2(z) = F(Phi_2(z))$, so multiplying the MH ratio by $ind[w in.not cal(F)_1]$ yields the symmetric accepted flux $ind[z in cal(F)_2] ind[w in cal(F)_2] min(pi(z), pi(w)) delta_(T_2(z))(d w) d z$.
  On $cal(S) = (cal(F)_1 union cal(F)_2)^c$, augment $z$ with $a ~ r(a | z)$ and define the measurable involution $Psi(z, a) = (T_a(z), a) = (w, a)$.
  Because $T_a$ is a Lebesgue measure-preserving involution on each fiber $RR^(2 d) times {a}$, $Psi$ preserves product Lebesgue measure $d z d a$ by Fubini's theorem.
  Under acceptance probability @eq:stiff-mh with $ind[w in cal(S)] = ind[w in.not cal(F)_1 and w in.not cal(F)_2]$, the accepted flux on the extended space is
  $ ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)) delta_(T_a(z))(d w) d z d a, $
  which is symmetric in $(z, w)$ for every $a$.
  Integrating over $a in RR^d$ yields a symmetric marginal transition kernel $B$ on $RR^(2 d)$ with zero probability mass crossing between $cal(F)_1$, $cal(F)_2$, and $cal(S)$ during $B$, so $B$ satisfies ordinary detailed balance with respect to $pi(z)$.
  Applying the momentum flip $F$ after $B$ (yielding $(q', p')$ on accept and $(q, -p)$ on reject @horowitz1991generalized) produces the skew-reversible pre-refresh kernel $K_(op("MH")) = F B$, which preserves $pi(z)$.
  Finally, the exact OU transition $O$ preserves $pi(q) Normal(p | 0, M)$ identically; composing $K_(op("MH"))$ followed by $O$ therefore preserves $pi(z)$ identically (note that the full chain $O K_(op("MH"))$ is stationary by composition of $pi$-preserving kernels, not in general skew-reversible because $O$ and $K_(op("MH"))^*$ need not commute).
]

*Irreducibility and cross-boundary mixing.*
Accepted moves of the pre-flip kernel $B$ remain within one phase-space tier ($cal(F)_1$, $cal(F)_2$, or $cal(S)$).
However, the final momentum flip $F$ in $F B$ need not preserve phase-space tier membership because reversing $p$ at fixed $q$ changes the forward trial trajectory. Accepted Tier-2 or Tier-3 trajectories can also cross position thresholds $tau_1$ or $tau_2$.
The OU refreshment step $O$ leaves $q$ fixed while perturbing $p$, which changes the trial endpoint $Phi_k(q, p)$ and its energy error on the *next* step and thereby enables tier transitions across boundaries.
Irreducibility is an additional property beyond Theorem 1 that depends on target and proposal assumptions (for example, a full-period exact Gaussian rotation leaves $q$ fixed even with non-degenerate OU refreshment); we do not prove ergodicity here.

*Curvature short-circuiting.*
Both forward evaluations and reverse membership checks short-circuit logically before integrating: if $sigma_(op("curv"))(q) > tau_1$, Tier 1 is skipped with zero `bf16` steps; if $sigma_(op("curv"))(q) > tau_2$, Tier 2 is also skipped with zero `fp64` leapfrog steps, routing extreme-stiffness states directly to Tier-3 Krylov-Magnus.
Symmetrically, a reverse endpoint $q'$ with $sigma_(op("curv"))(q') > tau_k$ certifies $w in.not cal(F)_k$ with zero reverse integrations.

#remark(title: "Implementation and IEEE-754 Hardening (Backported from numenomics Rust)")[
  Translating Proposition 1, Lemma 1, and Theorem 1 from exact real arithmetic to IEEE-754 floating point exposes three subtle defects that we resolved in our Rust engine (`numenomics-gpu`) and backported into `spatial_jit_km_hmc.py` (verified by persistent unit tests in `test_spatial_jit_km.py`):
  1. *Near-mode / saddle `e_0` fallback in $sigma_(op("curv"))(q)$:* When $norm(tilde(g)(q))_2^2 <= 10^(-24)$ (for example at an exact mode or saddle), $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + 10^(-12))$ collapses toward $0$, blinding the Rayleigh quotient @eq:curv-proxy to stiff curvature. Substituting the deterministic position-only unit basis vector $u(q) = e_0$ whenever $norm(tilde(g)(q))_2^2 <= 10^(-24)$ preserves strict $F$-invariance while measuring stiff curvature along $e_0$ (e.g., recovering $sigma_(op("curv"))(0) approx 1000$ on a $1000 q_0^2 + q_1^2$ quadratic mode).
  2. *Strict Tier-1 and full Tier-2 reverse-tier checks:* Although Lemma 1 guarantees $w_1 in cal(F)_1$ and $A_2(w_2, Phi_2(w_2)) = 1$ in exact arithmetic, IEEE-754 rounding across a `bf16` cell boundary can flip a guard predicate (as demonstrated on the $q = 1 + 2^(-8) + 2^(-24), p = -80$ witness in Section 2.1). Enabling an explicit Tier-1 reverse check (`strict_tier1_reverse_check = True`) and verifying *full* Tier-2 reverse membership $w_2 in cal(F)_2$ (both $w_2 in.not cal(F)_1$ and $A_2(w_2, Phi_2(w_2)) = 1$, rather than only $w_2 in.not cal(F)_1$) strictly rejects such finite-precision boundary escalations (verified on the boundary witness with `boundary_bounce = 1.0, accepted = 0.0`).
  3. *Direct bit-level `f64 -> bf16` round-to-nearest-even:* Casting `f64 -> f32 -> bf16` suffers IEEE-754 double rounding on midpoints such as $x = 1 + 2^(-7) + 2^(-8) - 2^(-25)$, where intermediate `f32` rounding lifts $x$ to the exact `bf16` tie $1 + 2^(-7) + 2^(-8)$ and `bf16` round-to-even overshoots to $1 + 2^(-6)$ instead of the true nearest `bf16` value $1 + 2^(-7)$. Operating directly on the 64-bit significand (`round_f64_to_bf16_single_rounded`, mirroring `f64_to_bf16_bits` in `numenomics-gpu/src/device.rs`) guarantees exact single-step round-to-nearest-even across normal, subnormal, infinity, and canonical quiet-NaN ranges.
] <rem:ieee754-hardening>

#algorithm(title: "Single Step of 3-Tier Spatial-JIT Krylov-Magnus Mixed-Precision HMC")[
  *Input:* Current `fp64` state $z = (q, p)$, frozen Phase-1 plan $(s, h_(op("fast")), n_(op("fast")), h_(op("mid")), n_(op("mid")), h_(op("stiff")), n_(op("stiff")), m, tau_1, tau_2, Delta H_1, Delta H_2, c_a, R, sigma_a, rho)$.
  1. Compute $H_0 = H_(op("fp64"))(q, p)$ and $sigma_0 = sigma_(op("curv"))(q)$ via @eq:curv-proxy. Initialize `tier1_admitted = false`, `tier2_admitted = false`.
  2. *Tier 1 (`bf16` Fast Leapfrog, $cal(F)_1$):* If $sigma_0 <= tau_1$, run $z_1 = (q_1, p_1) = Phi_1(z)$ in `fp64` with `bf16` forces. If finite, $sigma_(op("curv"))(q_1) <= tau_1$, and $|H_(op("fp64"))(z_1) - H_0| <= Delta H_1$, set `tier1_admitted = true`, $(q', p') = z_1$, and $log alpha = min(0, H_0 - H_(op("fp64"))(z_1))$ (no reverse check by Lemma 1). Otherwise fall through to Tier 2.
  3. *Tier 2 (`fp64` Mid Leapfrog, $cal(F)_2 subset.eq cal(F)_1^c$):* If not `tier1_admitted` and $sigma_0 <= tau_2$, run $z_2 = (q_2, p_2) = Phi_2(z)$ in `fp64`. If finite, $sigma_(op("curv"))(q_2) <= tau_2$, and $|H_(op("fp64"))(z_2) - H_0| <= Delta H_2$, set `tier2_admitted = true`, $(q', p') = z_2$, check only $w_2 = (q_2, -p_2) in.not cal(F)_1$ (short-circuited if $sigma_(op("curv"))(q_2) > tau_1$), and set $log alpha = min(0, H_0 - H_(op("fp64"))(z_2))$ if $w_2 in.not cal(F)_1$, else $-infinity$ (reverse-membership bounce; do not fall through). Otherwise fall through to Tier 3.
  4. *Tier 3 (`fp64` Shifted Krylov-Magnus, $cal(S) = (cal(F)_1 union cal(F)_2)^c$):* If not `tier1_admitted` and not `tier2_admitted`:
     a. Sample midpoint anchor $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$ via @eq:anchor-mean and build rank-$m$ operator $(W_m, Omega, I_+, hat(g))$ via $m$ CGS-reorthogonalized Lanczos HVPs at $a$.
     b. Integrate $z_s = (q_s, p_s) = Phi_(op("KM"))(z; a)$ in `fp64` via Shifted-Oscillator Strang splitting; compute $H_s = H_(op("fp64"))(z_s)$.
     c. *Reverse membership check:* Verify $w_s = (q_s, -p_s) in.not cal(F)_1$ and $w_s in.not cal(F)_2$ (short-circuited when $sigma_(op("curv"))(q_s) > tau_1$ or $tau_2$).
     d. Set $(q', p') = z_s$ and $log alpha = min(0, H_0 - H_s + log r(a | w_s) - log r(a | z))$ if $w_s in cal(S)$ and finite, else $-infinity$ (reverse-membership bounce).
  5. *Involutive MH + OU refreshment:* Accept $(q', p')$ with probability $exp(log alpha)$, else bounce to $(q, -p)$; refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

== Dynamic Trajectory Adaptation via Halton-Jittered Multi-Segment Composition

Fixed short macro-segments ($n_(op("fast")) = 4$, $n_(op("mid")) = 3$, $n_(op("stiff")) = 4$) suffer from random-walk diffusion along funnels and moderate-stiffness posteriors.
Stretching a single macro-segment ($n_(op("stiff")) >> 4$) degrades Tier-3 Krylov-Magnus because the trajectory moves far from its single auxiliary anchor $a$.
Instead, we exploit the skew-reversibility of the pre-refresh 3-tier kernel $K_(op("MH")) = F B$ established in Theorem 1: because $K_(op("MH"))$ preserves $pi(z) = pi(q) Normal(p | 0, M)$, composing $(K_(op("MH")))^(K_t)$ for any positive integer $K_t in {1, dots, K_(max)}$ drawn independently of $(q, p)$, followed by full momentum refreshment $O$ ($rho = 0$), leaves $pi(z)$ invariant.
Each short segment in $(K_(op("MH")))^(K_t)$ also independently selects Tier 1, Tier 2, or Tier 3 (with a fresh local anchor on $cal(S)$), allowing one trajectory to cross into and out of a funnel neck without single-anchor degradation.

We call this extension *`KM-ChEES-MultiSeg`*:
- *Phase-1 two-stage warmup (ChEES-based tuning heuristic):* Stage 1 ($100$ steps) burns in and freezes the diagonal preconditioner $s = M^(-1/2)$ and initial curvature thresholds. Holding $s$ fixed so tuned step sizes match Phase 2, Stage 2 ($120$ steps) runs a ChEES-based tuning heuristic @hoffman2021chees that updates $h_(op("fast"))$ via dual averaging (targeting $0.90$ per-segment acceptance to suppress mid-trajectory momentum flips, while holding the oscillator step size fixed under the extreme-stiff flag) and updates $K_(max) in {1, dots, 8}$ using the nominal fast-tier time $K_t h_(op("fast")) n_(op("fast"))$ even when a segment takes another tier or bounces, without re-calibrating $sigma_a$. The entire plan is then frozen before Phase 2; our frozen-plan invariance proof depends only on the state-independent Phase-2 production schedule.
- *Phase-2 Halton jittering:* At draw $t$, we set $K_t = op("clip")(ceil(u_t K_(max)), 1, K_(max))$ using a Cranley-Patterson randomized base-2 Halton sequence $u_t in [0.25, 1.0]$, preventing resonant periodicities while maintaining exact marginal invariance.
- *Fused state-carrying pre-refresh scan and single-JIT `jax.lax.map`:* Because $q$ does not move across a rejected segment or across OU momentum refreshment, carrying $(U_(op("fp64"))(q), g_(op("bf16"))(q), sigma_(op("curv"))(q))$ across both the inner segment loop and outer scan eliminates all redundant segment-start evaluations and duplicate segment-end gradients with zero mathematical approximation, cutting Tier-1 work per 4-step segment from $2 -> 1$ `fp64` log-densities ($-50%$), $2 -> 1$ curvature JVPs ($-50%$), and $7 -> 4$ `bf16` gradients ($-43%$). Dispatching all chains inside a single XLA executable via `jax.lax.map` removes Python per-chain dispatch overhead while preserving true CPU runtime branching across `jax.lax.cond` (unlike `jax.vmap`, which lowers branches to predicated `select` instructions), leaving GPU/TPU batching to future chain-bucketing or FSM schedulers @dance2025efficiently.

== Opt-In Tier-3 Mode: Hessian-Aligned Anchor (`HANRA-v2`) and Force-Gradient KM

On state-dependent multiplicative rotated funnels where $U(z, x) = 1/2 z^2 / sigma_z^2 + 1/2 norm(x)_2^2 + 1/2 sum_(j=1)^r tau_j(z) (v_j^top x)^2 - 1/2 sum_(j=1)^r log(1 + tau_j(z))$, the default isotropic anchor $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$ perturbs $V a_x$ by $O(sigma_a sqrt(r)) >> tau(z)^(-1/2)$, triggering an $O(tau'(a_z) sigma_a^2)$ cross-derivative explosion in $nabla U(a)$ and $nabla^2 U(a)$.
For such multiplicative stiffness, we provide an opt-in Tier-3 Hessian-Aligned Newton-Damped Reversible Anchor (`HANRA-v2`, named to distinguish the Newton-damped variant from an isotropic anchor):
1. *Deterministic Lanczos restart:* At $q$ (and symmetrically at $q'$ for the reverse density), run $k$-step CGS-Lanczos with deterministic orthogonal restart on lucky breakdown ($beta_j <= 10^(-10)$, restarting from $e_((j+1) mod d)$ orthogonalized against prior basis rows) to capture degenerate stiff eigenspaces without randomness, yielding $A_k^+(q) = W_k(q)^top diag(omega^2) W_k(q)$.
2. *Closed-form anisotropic Gaussian anchor:* Define $r(a | q, p) = Normal(mu(q, p), s Lambda(q)^(-1) s)$ with whitened precision $Lambda(q) = sigma_a^(-2) I_d + c_H W_k(q)^top diag(omega^2) W_k(q)$ ($c_H = 0.25$), which admits $O(k d)$ sampling and closed-form $log det Lambda(q) = sum_j log(1 + c_H sigma_a^2 omega_j^2) + op("const")$ (assuming orthonormal rows of $W_k(q)$).
3. *Newton centering with quadratic velocity damping:* Center $mu(q, p)$ toward the local harmonic minimum along stiff modes via a bounded Newton step and damp the midpoint velocity push quadratically by $(1 + (c_a omega_j)^2)^(-1)$ along stiff modes (avoiding the $O(omega^(-1))$ phase mismatch of linear damping while preserving skew-detailed balance via $log r(a | q', -p') - log r(a | q, p)$).
4. *Optional 4th-order Force-Gradient Krylov-Magnus (`FG-KM`):* Replacing 2nd-order Strang splitting with a palindromic 2-stage 4th-order Chin/Omelyan force-gradient composition (one residual HVP per step) remains symplectic and $F$-reversible at fixed $a$.

By Theorem 1, `HANRA-v2` preserves skew-detailed balance for any positive measurable $r(a | q, p)$ (since $a$ enters only through the fiberwise involution with its anchor density ratio). Because `HANRA-v2` runs three Lanczos passes per Tier-3 step (at $q$, $a$, and $q'$), it is an opt-in mode for state-dependent multiplicative stiffness, not a replacement for the cheaper isotropic anchor on additive walls or oscillators.
Freezing $A_m^+(a)$ at $a_z$ also leaves residual curvature $delta(z, a_z) = (tau(z) - tau(a_z)) V^top V$ on continuously varying multiplicative funnels, and note that exact-rotation-plus-kick splittings also face resonance instabilities near $omega h approx k pi$ when the residual has curvature along stiff modes (reaching $omega h approx 200$ rad here; mollified-impulse integrators address such resonances). As an informal scaling heuristic, if the anchor-to-state displacement $|z - a_z|$ scales proportionally to $h_(op("KM"))$ (setting aside the independent Gaussian anchor noise width $sigma_a$) and residual curvature is assessed by a Verlet-like criterion $h_(op("KM"))^2 |tau'(z)| |z - a_z| < 4$, one obtains $h_(op("KM")) lt.tilde (4 / |tau'(z)|)^(1/3) = O(kappa^(-1/3))$. This is an untested heuristic, not a necessary stability ceiling for Strang splitting: even for a scalar frozen frequency $omega$ and constant residual curvature $delta$, the Strang half-trace $cos(omega h) - (h delta / (2 omega)) sin(omega h)$ can remain linearly stable with $h^2 |delta| > 4$ (for example, $omega = 10, h = 1, delta = 8$ gives magnitude $approx 0.62$). Still, residual curvature growth limits large step sizes on continuously varying multiplicative funnels compared with additive stiff walls where $tau'(z) = 0$.

= Experimental Evaluation

We implement Algorithm 1 in `fp64`-enabled JAX (v0.12.1, CPU) and separate Phase-1 calibration from frozen Phase-2 execution.
Unless noted otherwise, the main benchmark runs across 3 seeds, 4 parallel chains, and 400 post-warmup macro-steps per seed (pilot calibration uses 50+50 four-step dual-averaging iterations targeting acceptance 0.75 then 0.80, with median step clipped to $[0.03, 0.65]$); the boundary stress test uses 128 exact-start chains for 40 steps; and the BlackJAX NUTS reference comparison uses 3 seeds, 4 chains, matched cold Gaussian starts $Normal(0, 0.5^2 I)$, and 480 post-warmup draws per seed (400 NUTS warmup steps; 60+60 pilot iterations for KM-MP, or 120 KM warmup steps on the oscillator).

== Benchmark Targets, Baselines, Diagnostics, and Cost Accounting

We evaluate six targets spanning localized funnel stiffness, curved ridges, hierarchical shrinkage, global ill-conditioning, and extreme-stiffness oscillation:
- *Neal's Funnel (10D)* @neal2003slice: $v ~ Normal(0, 9)$, $x_j | v ~ Normal(0, e^v)$, with exponential curvature growth in the neck $v < 0$.
- *Stiff Quartic Funnel (12D)*: $v ~ Normal(0, 4)$, anisotropic $z_j | v ~ Normal(0, s_j^2 e^v)$ with $s_j in [0.025, 1.0]$ (conditional latent variance ratio $1600$ at $v = 0$) composed with a volume-preserving shear $x_1 = z_1 + 0.35 z_2^2$ so the stiff subspace rotates with $z_2$. Exact analytical sampling is available via the inverse shear.
- *Rosenbrock (10D)* @pagani2022ndim: five independent curved banana pairs at stiffness $b = 25$.
- *Eight Schools (10D)* @rubin1981estimation: non-centered hierarchical normal model in @tab:main-bench (scored against an independent `fp64` HMC reference using 160 pilot, 200 burn-in, and 1,000 sampling steps across 4 chains; @tab:sota-pdb evaluates both centered and non-centered `posteriordb` models against reference posterior moments).
- *Ill-Conditioned Gaussian (100D)*: dense random orthogonal rotation with eigenvalues spaced geometrically from $10^(-2)$ to $10^2$ ($kappa = 10^4$ globally).
- *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*: three independent Gaussian stiff modes with standard deviations $(10^(-3), 2 times 10^(-3), 5 times 10^(-3))$ ($lambda_(max) = 10^6$) and nine smooth $O(1)$ modes with a volume-preserving quadratic shear acting on the smooth block (indices 3 to 6), mixed by a dense deterministic orthogonal matrix $R in O(12)$ (seed 202612). Every coordinate has $O(1)$ marginal variance ($approx 0.75$), so diagonal preconditioning cannot remove the stiffness and explicit leapfrog faces the unit-mass stiff-block stability limit $h < 2 / sqrt(lambda_(max)) = 2 times 10^(-3)$. Exact analytical sampling is available via the inverse shear and $R^top$. Because the three stiff modes are globally constant-Hessian and decoupled from the smooth-block shear, dense-mass-matrix NUTS or global Exponential HMC @chao2015exponential can also solve this target; we include explicit controls (always-KM, trajectory-matched HMC, and dense-mass NUTS) to isolate the mechanism.

We compare four samplers sharing the same Phase-1 diagonal preconditioner $s$, OU momentum persistence $rho = 0.75$, matched energy guards $Delta H_1 = Delta H_2 = 0.9$, and fixed macro-step structure ($n_(op("fast")) = 4$, $n_(op("mid")) = 3$ on standard targets and $4$ on the oscillator, $n_(op("stiff")) = 4$, $R = 3 sqrt(d)$, $omega_(min) = 10^(-3)$):
1. *3-Tier KM-MP (Ours)*: recursive 3-tier cascade (`bf16` fast leapfrog $arrow.r$ `fp64` mid leapfrog with $h_(op("mid")) = 0.55 h_(op("fast")), tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$ $arrow.r$ `fp64` Shifted Krylov-Magnus with $h_(op("stiff")) = 0.6 h_(op("fast"))$) using the directional Rayleigh-quotient proxy @eq:curv-proxy, Phase-1 pilot-calibrated $sigma_a$, speculative fast step $1.25 h_(op("bulk"))$ (or heuristic $min(1.5 h_(op("bulk")), 0.22)$ with $tau_1$ floor at $q_(0.80)$ on the 100D Gaussian), and Krylov rank $m = 6$ for $d <= 20$ ($m = 10$ for $d = 100$). On the $kappa = 10^6$ oscillator in @tab:main-bench, an extreme-stiff configuration hard-codes $tau_1 = 50, tau_2 = 200, h_(op("stiff")) = 0.20, sigma_a = 1.5$ and a unit preconditioner, disabling dual averaging and bypassing automated Phase-1 calibration (while all samplers in @tab:main-bench on the oscillator start from exact target draws with an oracle preconditioner from 1,200 exact reference draws); explicit leapfrog baselines run at $h = 0.0015$. The automated Phase-1 pipeline is not tested on a stiff target.
2. *Standard `fp64` HMC*: fixed-step `fp64` velocity Verlet at $h_(op("bulk"))$ (billed $n + 1 = 5$ gradients per step without endpoint caching; caching the accepted endpoint reduces steady-state cost to $4$ gradients, lifting baseline ESS/1kG by up to $1.25 times$).
3. *2-Level Reversible Leapfrog*: a custom 2-level reversible `fp64` leapfrog baseline (not full WALNUTS or Modi et al.'s DR-HMC) that attempts a 4-step coarse trajectory at $1.25 h_(op("bulk"))$ (or $4 h_(op("CFL"))$ on the oscillator) with matched energy guard $Delta H = 0.9$ and falls back to 16 fine `fp64` sub-steps ($4 times$ step reduction) with reverse coarse verification upon guard violation.
4. *Pure `bf16`-Force HMC*: mixed-precision ablation using emulated `bf16` inner gradients at $1.25 h_(op("bulk"))$ ($h_(op("CFL"))$ on the oscillator) with `fp64` state and MH endpoints, without state-dependent switching or Krylov-Magnus.

*Diagnostics.*
All samplers across @tab:main-bench, @tab:ablation, and @tab:sota-pdb are evaluated using a single custom rank-normalized split-chain $hat(R)$, bulk-ESS, and tail-ESS implementation based on Vehtari et al. @vehtari2021rank using Geyer's initial positive sequence with an autocorrelation-time floor $tau >= 1$ (capping ESS at the total draw count, unlike ArviZ/BlackJAX's uncapped antithetic estimator, and note that ESS estimators are unreliable at `Min-ESS` $5$ to $40$) and scale-invariant frozen-chain detection: if any chain has zero range or non-finite draws in a coordinate, that coordinate is assigned `ESS = 0`, `tail-ESS = 0`, $hat(R) = infinity$, and flagged as a failure. `R-hat` columns report means over seeds.
Sliced Wasserstein Distance (SWD) is the square root of the mean squared projected quantile discrepancy across 128 random unit projections, evaluated in smooth bijective $arcsinh$ coordinates on the two heavy-tailed funnels.

*Emulated `bf16`, granular logical work, and modeled cost sensitivity.*
Our CPU benchmarks emulate quantized `bf16` inputs and outputs around an `fp64` target evaluation without native Tensor Core kernels. Because only I/O is quantized while internal sums, `exp`, and `log` run in `fp64`, Tier-1 admission rates ($74%$ to $90%$) and acceptance are upper bounds relative to a native `bf16` kernel.
In addition, `jax.vmap` over `jax.lax.cond` compiles state-dependent branches into predicated execution, so a batched accelerator call does not skip the stiff branch when chains diverge.
We therefore separate *scalar logical work* from *wall-clock execution*: on the five standard targets, 3-Tier KM-MP averages $5.14$ to $5.80$ `bf16` forces, $0.40$ to $1.58$ `fp64` forces, $2.16$ to $2.53$ curvature probes (each evaluating 1 `bf16` gradient plus 1 directional JVP), $0.00$ to $0.32$ Krylov HVPs, and $2.16$ to $2.53$ endpoint densities per step; on the $kappa = 10^6$ oscillator (100% Tier 3), each step performs $0$ `bf16` forces, $6.0$ `fp64` forces, $2.0$ probes, $6.0$ Krylov HVPs, and $2.0$ endpoint densities.
The primary table column `ESS/1kG` uses an unmeasured *modeled* cost weight ($0.25 times$ `bf16` force or probe, $1.0 times$ `fp64` force or HVP, excluding endpoint densities). No native `bf16` kernel is measured (the relevant accelerator baseline is `fp32`, bounding realistic discounts near $2 times$), and the curvature probe is billed at $0.25 times$ despite being a forward-mode JVP of a gradient (roughly $2$ to $3$ gradient evaluations).
In @tab:main-bench and @tab:ablation, KM-MP uses the unfused `vmap` executor's counts (which include one start probe/density and $n_(op("fast")) + 1$ `bf16` forces per Tier-1 step); in @tab:sota-pdb, both fixed-length 3-Tier KM-MP and dynamic `KM-ChEES-MultiSeg` run the fused state-carrying executor and are billed under the fused operation-count convention ($n_(op("fast"))$ new `bf16` forces plus one endpoint JVP per Tier-1 evaluation, with no per-step start probe after initialization).
To test sensitivity to these weights, we also evaluate two stricter schemes: a realistic-HVP scheme ($0.25 times$ `bf16` force, $0.75 times$ probe, $2.0 times$ HVP) and a uniform `fp64` CPU-like scheme ($1.0 times$ `bf16` force, $2.0 times$ probe, $2.0 times$ HVP).
On the $kappa = 10^6$ oscillator, KM-MP retains $15.93 times$ ($8.55$ vs. $0.54$) and $14.12 times$ ($7.57$ vs. $0.54$) advantages over Standard `fp64` HMC under both stricter schemes; on standard targets, however, uniform `fp64` weights reverse the gain in favor of Standard `fp64` HMC ($0.69$ vs. $2.30$ on Neal's Funnel; $51.76$ vs. $101.65$ on Eight Schools).

== Converged Comparison: Proposition 1 and Theorem 1 vs. 3-Tier Cascade

Because the 400-step multi-seed suite in @tab:main-bench below has not converged on several standard targets ($hat(R)$ up to $2.5$), we first run a dedicated converged 4-way comparison (`run_converged_comparison.py`, 3 seeds $times$ 4 chains $times$ 1,500 post-warmup steps, $n = 4$) across three representative targets: *Non-Centered Eight Schools (10D)*, *Correlated Student-$t$ (10D, $nu = 2.5$)*, and *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)*. We compare the two standalone primitives—`Pure bf16-Force HMC` (Proposition 1) and `Always-KM` (Theorem 1, setting $tau_1 = tau_2 = -1$ with no Tier-2 guard)—against `Standard fp64 HMC` and the `3-Tier Spatial-JIT KM` cascade, reporting *both* uniform-weight (`1.0x` force, `2.0x` probe, `2.0x` HVP) and hardware-modeled (`0.25x` `bf16`/probe, `1.0x` `fp64`/HVP) `ESS/1kG` honestly.

#figure(
  text(size: 7.2pt)[
    #table(
      columns: 7,
      align: (left, left, right, right, right, right, right),
      stroke: none,
      inset: (x: 4.5pt, y: 4pt),
      table.hline(stroke: 1.0pt),
      table.header([*Target*], [*Method*], [*Max $hat(R)$*], [*Min-ESS*], [*Acc.*], [*Unif. ESS/1kG*], [*Mod. ESS/1kG*]),
      table.hline(stroke: 0.6pt),
      [Eight Schools (10D)], [Standard `fp64` HMC], [1.003], [3450.5 $plus.minus$ 356.9], [0.92], [*115.02* $plus.minus$ 11.90], [115.02 $plus.minus$ 11.90],
      [], [*Pure `bf16`-Force HMC (Prop 1)*], [1.004], [2940.1 $plus.minus$ 439.6], [0.85], [98.00 $plus.minus$ 14.65], [*392.02* $plus.minus$ 58.61],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.003], [2567.3 $plus.minus$ 456.5], [0.85], [56.20 $plus.minus$ 12.00], [199.24 $plus.minus$ 51.46],
      [], [Always-KM (Thm 1)], [1.006], [1126.7 $plus.minus$ 62.7], [0.62], [9.39 $plus.minus$ 0.52], [15.33 $plus.minus$ 0.85],
      table.hline(stroke: 0.4pt),
      [Student-$t$ (10D)], [Standard `fp64` HMC], [1.007], [2888.5 $plus.minus$ 361.8], [0.83], [*96.28* $plus.minus$ 12.06], [96.28 $plus.minus$ 12.06],
      [], [*Pure `bf16`-Force HMC (Prop 1)*], [1.015], [2721.1 $plus.minus$ 583.6], [0.72], [90.70 $plus.minus$ 19.45], [*362.81* $plus.minus$ 77.81],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.008], [3005.5 $plus.minus$ 437.9], [0.73], [50.58 $plus.minus$ 2.34], [157.00 $plus.minus$ 17.04],
      [], [Always-KM (Thm 1)], [1.018], [710.1 $plus.minus$ 194.2], [0.64], [5.92 $plus.minus$ 1.62], [9.66 $plus.minus$ 2.64],
      table.hline(stroke: 0.4pt),
      [Oscillator (12D, $kappa=10^6$)], [Standard `fp64` HMC ($h=0.0015$)], [3.867], [4.3 $plus.minus$ 0.0], [0.87], [0.14 $plus.minus$ 0.00], [0.14 $plus.minus$ 0.00],
      [], [Pure `bf16`-Force HMC], [3.875], [4.3 $plus.minus$ 0.1], [0.16], [0.14 $plus.minus$ 0.00], [0.58 $plus.minus$ 0.01],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.004], [1857.3 $plus.minus$ 54.6], [0.84], [*15.48* $plus.minus$ 0.45], [*25.27* $plus.minus$ 0.74],
      [], [*Always-KM (Thm 1)*], [1.004], [1857.3 $plus.minus$ 54.6], [0.84], [*15.48* $plus.minus$ 0.45], [*25.27* $plus.minus$ 0.74],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Converged 4-way comparison (3-seed mean $plus.minus$ SD, 4 chains $times$ 1,500 post-warmup steps, $n = 4$; `results/converged_comparison.{csv,json}`). `Unif. ESS/1kG` bills `1.0x` per force (`bf16` or `fp64`) and `2.0x` per curvature probe or Lanczos HVP; `Mod. ESS/1kG` bills `0.25x` per `bf16` force or probe and `1.0x` per `fp64` force or HVP. `Pure bf16-Force HMC` dominates the 3-tier cascade on both non-stiff targets under *both* cost models, while `Always-KM` matches the 3-tier cascade identically on the stiff oscillator ($108 times$ uniform and $177 times$ modeled `ESS/1kG` over 4-step `fp64` HMC).],
) <tab:converged>

@tab:converged makes the regime separation unambiguous. On well-conditioned and heavy-tailed targets (*Eight Schools* and *10D Student-$t$*), `Pure bf16-Force HMC` (Proposition 1) matches `Standard fp64 HMC` within $6\%$ to $15\%$ even under *uniform* gradient weights (`98.00` vs. `115.02` and `90.70` vs. `96.28`) while delivering $3.41 times$ to $3.77 times$ higher hardware-modeled `ESS/1kG` (`392.02` and `362.81`); by contrast, `3-Tier Spatial-JIT KM` loses $1.74 times$ to $1.79 times$ uniform `ESS/1kG` and $1.97 times$ to $2.31 times$ modeled `ESS/1kG` relative to `Pure bf16-Force HMC` due to curvature-probe and guard overhead. Conversely, on the $kappa = 10^6$ rotated oscillator, both leapfrog samplers stall ($hat(R) > 3.8$), whereas `Always-KM` (Theorem 1) converges cleanly ($hat(R) = 1.004$, `1857.3` Min-ESS) and reproduces `3-Tier Spatial-JIT KM` identically (`15.48` uniform, `25.27` modeled `ESS/1kG`) without any hard-partition guard logic.

== Native NVIDIA L4 GPU Verification of Proposition 1

Because the CPU benchmarks above emulate `bf16` I/O around `fp64` evaluations and rely on a modeled `0.25x` cost factor, we directly measure native Tensor Core throughput and end-to-end converged HMC wall-clock time on a Google Colab *NVIDIA L4* GPU (`JAX 0.11.1`, `jax_enable_x64 = True`, `code/python/bench_colab_gpu_bf16.py`, `results/colab_gpu_bf16.{json,csv}`).
We construct a dense Bayesian logistic regression posterior with $N = 65,536$ observations and $d = 256$ features (condition number $kappa approx 25$, frozen diagonal MAP-Hessian preconditioner), comparing three exact-invariant kernels that all maintain $(q, p)$ and endpoint MH evaluations in `fp64` (using shift-invariant $(U_0 - U') + (K_0 - K')$): `Pure fp64 HMC`, `Prop 1 fp32-Force / fp64-State`, and `Prop 1 bf16-Force / fp64-State` (native `bfloat16` GEMMs with `fp32` accumulation).

First, in isolated batched force-evaluation microbenchmarks across $B in {16, 64, 256}$ chains, native `bf16` forces run *`8.43x`* faster than `fp64` at $B = 16$ (`0.295` vs. `2.488` ms; `1.94x` over `fp32`'s `0.572` ms), *`24.76x`* faster at $B = 64$ (`0.397` vs. `9.821` ms; `1.70x` over `fp32`'s `0.673` ms), and *`38.24x`* faster at $B = 256$ (`1.024` vs. `39.144` ms; `1.08x` over `fp32`'s `1.108` ms). Thus, the `0.25x` (`4x`) cost weight used in our CPU tables is conservative relative to real Ada Lovelace hardware.

#figure(
  text(size: 7.0pt)[
    #table(
      columns: 9,
      align: (left, right, right, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 4.5pt, y: 4pt),
      table.hline(stroke: 1.0pt),
      table.header([*Method ($B = 64$, $L = 8$)*], [*Wall (s)*], [*Speedup*], [*Acc.*], [*Worst $hat(R)$*], [*Min-ESS*], [*Min-ESS/s*], [*Max $|z|$*], [*Max SD Err*]),
      table.hline(stroke: 0.6pt),
      [Pure `fp64` HMC], [48.10 $plus.minus$ 0.57], [1.00$times$], [0.908], [0.9996], [25,600], [532.3 $plus.minus$ 6.4], [0.0122], [0.0120],
      [Prop 1 `fp32`-Force / `fp64`-State], [6.81 $plus.minus$ 0.06], [7.06$times$], [0.908], [0.9996], [25,600], [3756.9 $plus.minus$ 35.1], [0.0120], [0.0127],
      [*Prop 1 `bf16`-Force / `fp64`-State*], [*5.18* $plus.minus$ 0.05], [*9.29$times$*], [0.903], [0.9996], [25,600], [*4943.0* $plus.minus$ 44.4], [0.0118], [0.0136],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Native Google Colab *NVIDIA L4* GPU wall-clock benchmark of Proposition 1 on dense Bayesian logistic regression ($N = 65,536, d = 256, B = 64$ vmapped chains, 100 warmup + 400 post-warmup steps, $L = 8$ leapfrog steps, $h = 0.25$, 3-seed mean $plus.minus$ SD, warm-JIT; `results/colab_gpu_bf16.{json,csv}`). `Max |z|` and `Max SD Err` are measured against the pooled 3-seed `Pure fp64 HMC` reference ($76,800$ draws); `Min-ESS` saturates the $B times T = 25,600$ draw cap (slight antithetic lag-1 autocorrelation), so `Min-ESS/s` directly tracks converged wall-clock throughput.],
) <tab:colab-gpu-bf16>

@tab:colab-gpu-bf16 confirms that Proposition 1 translates raw Tensor Core speedups into real end-to-end sampling speedups with zero measurable posterior bias. `Prop 1 bf16-Force / fp64-State` completes all 500 macro-steps across 64 chains in *`5.18 s`* versus *`48.10 s`* for `Pure fp64 HMC` (*`9.29x` end-to-end wall-clock speedup*, and *`1.32x`* over `fp32`-force's `6.81 s`), while losing only `0.5` percentage points in acceptance (`0.903` vs. `0.908`), matching the pooled `fp64` posterior reference to `Max |z| = 0.0118` and `Max SD Err = 0.0136` ($hat(R) <= 0.9996$). The gap between the `24.76x` raw force kernel speedup at $B = 64$ and the `9.29x` end-to-end speedup reflects Amdahl's law on the single exact `fp64` endpoint potential evaluation per trajectory (`8` `bf16` forces take $approx 3.2$ ms, while `1` `fp64` MH check takes $approx 4.5$ ms on L4), implying that longer trajectories ($L > 8$) capture an even larger fraction of peak Tensor Core throughput.

== Main Benchmark Results and Extreme-Stiffness Stress Test

#figure(
  image("../results/figures/fig1_efficiency.svg", width: 98%),
  caption: [Modeled `ESS/1kG` across all six targets (mean $plus.minus$ SD across 3 seeds, log scale). On the first five targets, chains have not converged (`R-hat` `1.23` to `2.5`) and `Pure bf16-Force HMC` leads under this modeled metric; on the $kappa = 10^6$ oscillator (exact-draw starts, hand-set parameters), `3-Tier KM-MP` gains $24.84 times$ over 4-step `fp64` HMC.],
) <fig:efficiency>

#figure(
  text(size: 6.9pt)[#include "../results/tables/table1_main_bench.typ"],
  caption: [Multi-seed benchmark results across all six targets (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps; Extreme-Stiff Osc. has $kappa = 10^6$ with exact-draw starts, oracle variance preconditioner, and hand-set parameters). `Tier %` shows `F1/F2` admission percentages for 3-Tier KM-MP (remainder enters Tier 3) and coarse admission percentage for 2-Level Rev. Leapfrog (`--` for single-tier baselines). `R-hat` is 3-seed mean worst-coordinate rank-normalized split $hat(R)$; `Min-ESS` is worst-coordinate rank-normalized split bulk-ESS; `ESS/1kG` uses modeled gradient weights (`0.25x` `bf16`/probe, `1.0x` `fp64`/HVP); `Wall (ms)` is post-JIT CPU execution time for all 4 chains $times$ 400 steps ($n = 2$ post-JIT seeds).],
) <tab:main-bench>

@fig:efficiency and @tab:main-bench show four results:

1. *Comparison against Standard `fp64` HMC and matched-guard 2-Level Reversible Leapfrog on the five standard targets (non-converged chains).*
   At 400 macro-steps, four of the five standard targets have not converged (`Min-ESS` $4.9$ to $25.0$, split $hat(R)$ $1.23$ to $2.5$; the 100D Gaussian sits at the 4-chain estimator floor of `4.9` to `5.1` across all four samplers), and seed SDs overlap (`2.73 plus.minus 1.21` vs. `2.30 plus.minus 1.54` on Neal's Funnel; `2.68 plus.minus 1.27` vs. `3.12 plus.minus 1.29` on Stiff Quartic Funnel). Raw `Min-ESS` of `3-Tier KM-MP` trails Standard `fp64` HMC on three of five targets (`11.5` vs. `18.4` on Neal's Funnel, `16.6` vs. `25.0` on Stiff Quartic Funnel, `6.6` vs. `8.4` on Rosenbrock; `5.1` vs. `4.9` on 100D Gaussian; `830.8` vs. `813.2` on Eight Schools). Thus, the modeled `ESS/1kG` ratios (`2.73` vs. `2.30` on Neal's Funnel, `1.53` on Rosenbrock, `228.52` on Eight Schools, `1.24` on 100D Gaussian, `2.68` vs. `3.12` on Stiff Quartic Funnel) are driven by the unmeasured `0.25x` `bf16` cost denominator and by billing Standard `fp64` HMC 5 gradients without endpoint caching (with endpoint caching, Neal's Funnel reverses to `2.88 > 2.73`).
2. *Pure `bf16`-Force HMC beats 3-Tier KM-MP on all five standard targets.*
   Because Tier-3 Krylov-Magnus triggers rarely on the five standard targets ($0\%$ to $5\%$), Pure `bf16`-Force HMC avoids all guard probes and reverse checks, outperforming 3-Tier KM-MP by $1.74 times$ to $4.56 times$ in modeled ESS/1kG ($9.02$ vs. $2.73$ on Neal's Funnel, $12.22$ vs. $2.68$ on Stiff Quartic Funnel, $4.17$ vs. $1.53$ on Rosenbrock, $397.58$ vs. $228.52$ on Eight Schools, and $2.52$ vs. $1.24$ on 100D Gaussian) and by $6 times$ to $36 times$ in warm CPU `ESS/s` (e.g., on Neal's Funnel, $5387.7$ ESS/s for Pure `bf16` and $4461.5$ for Standard `fp64` HMC vs. $149.0$ for KM-MP).
3. *Extreme-stiffness oscillator ($kappa = 10^6$) and attribution controls.*
   On *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)* (with exact-draw starts, oracle variance preconditioner, and hand-set parameters), explicit leapfrog baselines stall behind the stiff-block stability limit ($h = 0.0015$, trajectory length $T = 0.006$ for the 4-step baselines and $T = 0.024$ for 2-Level Reversible Leapfrog): Standard `fp64` HMC gets $4.3$ Min-ESS ($hat(R) = 4.06$, $0.54$ ESS/1kG, SWD $0.699$), 2-Level Reversible Leapfrog gets $4.4$ Min-ESS ($hat(R) = 3.36$, $0.10$ ESS/1kG, SWD $0.587$), and Pure `bf16`-Force HMC collapses to $0.19$ acceptance (SWD $0.727$).
   In contrast, 3-Tier KM-MP short-circuits both leapfrog tiers on $100\%$ of steps and integrates at $h_(op("stiff")) = 0.20$ ($T = 0.80$), reaching $266.6$ Min-ESS ($hat(R) = 1.03$), $13.33$ ESS/1kG ($24.84 times$ Standard `fp64` HMC, $129.92 times$ 2-Level Reversible Leapfrog, $6.27 times$ Pure `bf16`-Force HMC), $9078.0$ warm CPU ESS/s ($11.3 times$ Standard `fp64` HMC's $805.7$ ESS/s), and $8 times$ lower SWD ($0.087$).
   Three attribution controls clarify what drives this gain:
   (a) Across 32 exact anchors, $m = 6$ Lanczos captures the true 3D stiff subspace with median maximum principal angle $0.0002 degree$ (max $0.0003 degree$) and maximum Ritz relative residual $6.17 times 10^(-15)$.
   (b) An *Always-KM* control (thresholds set below zero) reproduces 3-Tier KM-MP identically ($266.6$ Min-ESS, $13.33$ ESS/1kG, SWD $0.087$), confirming that Shifted Krylov-Magnus, not local switching, produces the oscillator gain.
   (c) A *trajectory-matched Standard `fp64` HMC* control ($n = 533$ steps at $h = 0.0015$, matching $T = 0.80$) mixes well ($406.0$ Min-ESS, $hat(R) = 1.02$, SWD $0.081$), but achieves only $0.4752$ ESS/1kG ($28.05 times$ lower than KM-MP's $13.331$) and takes $266.8$ ms warm CPU wall time ($8.2 times$ slower than KM-MP's $32.5$ ms).
   Across these six benchmarks, the 3-tier cascade is not jointly exercised at high occupancy on one target (Tier 3 runs $0\%$ to $5\%$ on the first five targets and $100\%$ on the oscillator).
4. *CPU wall-clock vs. accelerator cost.*
   Because our test machine runs CPU JAX without Tensor Cores, `jax.vmap` over `jax.lax.cond` evaluates predicated branches across the 4-chain batch and `bf16` arithmetic is software-emulated.
   Post-JIT CPU wall-clock time is $30.4$ to $62.0$ ms on 10D to 12D targets ($319.5$ ms on 100D) for 3-Tier KM-MP versus $2.6$ to $38.3$ ms for 4-step Standard `fp64` HMC.
   Realizing wall-clock speedups on standard targets requires native Tensor Core `bfloat16` log-density kernels plus chain-bucketing dispatch or finite-state-machine scheduling @dance2025efficiently.

== Methodological Ablation: 3-Tier Cascade vs. 2-Tier Variants

To compare bundled design settings across all five standard targets using identical random seeds and initializations, we evaluate:
(i) *2-Tier Grad-Norm + Fixed* (gradient-norm proxy $sigma_(op("grad"))$ with fixed heuristic $sigma_a$ and no Tier 2),
(ii) *2-Tier Curvature + Calibrated* (1-HVP Rayleigh curvature proxy $sigma_(op("curv"))$ sharing the 3-tier calibrated $sigma_a$, no Tier 2), and
(iii) *3-Tier Cascade (Ours)* (adding Tier-2 `fp64` mid leapfrog governed by Theorem 1).

#figure(
  image("../results/figures/fig4_proxy_ablation.svg", width: 98%),
  caption: [Three-way methodological ablation across all five standard targets (3-seed mean). Left: fraction of steps dispatched to Tier-3 Krylov-Magnus drops sharply under the 3-tier cascade, avoiding unnecessary Krylov HVPs. Right: relative modeled ESS per 1k `fp64`-equivalent gradients versus the 2-Tier Curvature + Calibrated ablation rises $1.69 times$ to $2.25 times$ on funnels, Eight Schools, and 100D Gaussian.],
) <fig:ablation>

#figure(
  text(size: 7.4pt)[#include "../results/tables/table3_proxy_ablation.typ"],
  caption: [Three-way ablation comparing bundled settings: 2-Tier Grad-Norm + Fixed, 2-Tier Curvature + Calibrated Anchor, and 3-Tier Cascade (mean $plus.minus$ SD over 3 seeds, 4 chains, 400 macro-steps; modeled `ESS/1kG` and 3-seed mean worst-coordinate split $hat(R)$).],
) <tab:ablation>

@fig:ablation and @tab:ablation quantify the progression from the 2-tier baseline to the 3-tier cascade (ratios computed from unrounded 3-seed means):
- *1-HVP curvature proxy + anchor calibration (2-Tier)* cuts boundary bounces relative to Grad-Norm across four of five targets ($7.9% -> 1.9%$ on Neal's Funnel, $5.9% -> 3.8%$ on Rosenbrock, $10.3% -> 4.1%$ on Eight Schools, $13.3% -> 7.6%$ on 100D Gaussian) and lifts modeled ESS/1kG by $1.35 times$ on Neal's Funnel, $1.31 times$ on Stiff Quartic Funnel, $2.56 times$ on Eight Schools, and $2.38 times$ on 100D Gaussian (dropping $0.91 times$ on Rosenbrock).
- *Recursive 3-Tier Cascade* adds a second gain in modeled `ESS/1kG` over 2-Tier Curvature + Calibrated: routing moderate-curvature and `bf16`-rounding states ($9\%$ to $21\%$ of steps) to 3-step `fp64` leapfrog instead of paying $m$ Lanczos HVPs and anchor variance increases modeled ESS/1kG by $2.25 times$ on Neal's Funnel ($1.21 -> 2.73$, acceptance $0.76 -> 0.88$), $2.09 times$ on Stiff Quartic Funnel ($1.28 -> 2.68$, SWD $0.162 -> 0.127$), $1.72 times$ on Eight Schools ($133.02 -> 228.52$), and $1.69 times$ on 100D Ill-Conditioned Gaussian ($0.74 -> 1.24$, though raw `Min-ESS` is `5.1` vs. `5.1` at the unconverged floor). On Rosenbrock, modeled ESS/1kG changes slightly ($1.44 -> 1.53$, $1.06 times$) and raw `Min-ESS` drops from $8.0$ to $6.6$ ($hat(R)$ rises $1.46 -> 1.79$), while SWD improves ($1.074 -> 0.964$).

== Exact-Start Stationarity Boundary Stress Test

To test empirically that the 3-tier nested cascade preserves target stationarity under frequent tier transitions, we initialize $128$ parallel chains from exact analytical draws of four exact-sampleable targets (three multiscale targets plus the $kappa = 10^6$ oscillator; the 100D Gaussian also admits exact sampling and was omitted here) and run $40$ macro-steps.
On the three multiscale targets, thresholds are set to pilot quantiles $(tau_1, tau_2) = (q_(0.50)(sigma_(op("curv"))), q_(0.80)(sigma_(op("curv"))))$, producing both broad occupancy ($13\%$ to $27\%$ Tier 1, $40\%$ to $46\%$ Tier 2, $27\%$ to $43\%$ Tier 3) and frequent per-chain consecutive-step tier transitions (`Trans.` = $30\%$, $17\%$, and $27\%$).
On the oscillator, thresholds are fixed at $(50, 200)$ so all steps remain in Tier 3 (`Trans.` = $0\%$).
Terminal position marginals diagnose stationarity and do not distinguish ordinary from skew-reversibility.
We compare terminal draws against fresh exact draws using SWD and Euclidean mean-vector discrepancy tolerances (`SWD <= 0.55`, $norm(hat(mu)_("term") - hat(mu)_("ref"))_2 <= 0.55$, relaxed to $0.62$/$0.85$ on Rosenbrock and $0.85$ mean tolerance on Neal's Funnel) plus a 199-replicate *signed* unbiased energy-distance permutation test (Monte Carlo resolution $1/200 = 0.005$, comparing signed U-statistics without zero-clamping), contrasted against a broken-guard negative control (reverse checks disabled, evaluated with identical SWD projection directions) on the three multiscale targets.

#figure(
  image("../results/figures/fig2_boundary_stress.svg", width: 96%),
  caption: [Exact-start stationarity stress test for the 3-tier cascade at nested pilot thresholds $(q_(0.50), q_(0.80))$ plus the $kappa = 10^6$ oscillator at $(50, 200)$. The exact reversible guard passes all four targets with signed permutation $p in [0.120, 0.705]$, whereas disabling reverse checks fails the permutation test on Neal's Funnel ($p = 0.015$, signed ED $+0.0911$) and Stiff Quartic Funnel ($p = 0.005$, signed ED $+0.0967$).],
) <fig:stress>

#figure(
  text(size: 7.0pt)[#include "../results/tables/table2_stress_test.typ"],
  caption: [Exact-start stationarity stress test metrics ($128$ exact-start chains, $40$ macro-steps). `Trans.` is the fraction of consecutive per-chain steps that change selected tier; `Signed ED` is the unclamped unbiased energy-distance U-statistic; `Perm. p` is the 199-replicate signed permutation p-value (resolution $0.005$).],
) <tab:stress>

As @fig:stress and @tab:stress show, the reversible 3-tier cascade gives signed permutation p-values above $0.05$ on all four tested targets: $0.120$ (Neal's Funnel, signed ED $+0.0269$, acceptance $0.629$), $0.705$ (Rosenbrock, signed ED $-0.0266$, acceptance $0.793$), $0.155$ (Stiff Quartic Funnel, signed ED $+0.0065$, acceptance $0.593$), and $0.600$ (Extreme-Stiffness Oscillator, signed ED $-0.0060$, acceptance $0.743$).
Note two limitations of this test's power: first, `stress_test.csv` records `gate_pass = True` on all seven rows (including the broken controls) because the relaxed SWD and mean tolerances do not discriminate; @tab:stress assigns `FAIL` solely from the 199-replicate permutation p-value ($<= 0.05$). Second, on Rosenbrock the broken-guard negative control still gives $p = 0.195$ (signed ED $+0.0219$, acceptance $0.881$), whereas on both funnels the broken-guard control fails at $alpha = 0.05$: Neal's Funnel gives $p = 0.015$ (signed ED $+0.0911$, acceptance $0.756$) and Stiff Quartic Funnel reaches the 199-replicate floor $p <= 0.005$ (signed ED $+0.0967$, acceptance $0.737$).

== Hyperparameter Sensitivity Grid

We examine sensitivity to the Tier-1 curvature threshold $tau_1$ (with derived $tau_2 = max(8 tau_1, 2.5 / h_(op("mid"))^2)$) and an uncalibrated auxiliary anchor width $sigma_a$ (scaled by $0.5 times$, $1.0 times$, and $2.0 times$ around $max(0.6 h_(op("bulk")) n_(op("stiff")), 0.75)$) across four pilot curvature quantiles (`p20`, `p50`, `p80`, `p95`) on Neal's Funnel (10D) under the 3-tier cascade using the same 3 paired seeds in every cell.

#figure(
  image("../results/figures/fig3_sensitivity_plateau.svg", width: 92%),
  caption: [Sensitivity of Min-ESS per 1k modeled gradients to pilot curvature quantile $tau_1$ and anchor width $sigma_a$ on Neal's Funnel (10D) under the 3-tier cascade (mean $plus.minus$ SD across 3 paired seeds per cell). Point size indicates Tier-1 fast-path fraction.],
) <fig:sensitivity>

@fig:sensitivity shows that with 3 paired seeds per cell and low Tier-3 occupancy ($1.3%$ to $3.7%$), efficiency rises monotonically with $tau_1$ (meaning the method performs best when its switching machinery is used least): at $1.0 times$ anchor width across `p20`, `p50`, `p80`, and `p95`, modeled `ESS/1kG` is $1.05 plus.minus 0.41$, $1.30 plus.minus 0.70$, $1.59 plus.minus 0.45$, and $1.96 plus.minus 0.54$. Because Tier 3 rarely triggers, `p20` cells match to three decimals (`Min-ESS` `8.349`, `R-hat` `1.517`) across all three $sigma_a$ multipliers, so invariance to $sigma_a$ here reflects low Tier-3 occupancy rather than robustness. Boundary bounce rate peaks at `p80` ($30.6%$, acceptance $0.615$, SWD $0.706$) before dropping to $9.6%$ at `p95` (acceptance $0.831$, SWD $0.448$).

== Reference Comparison Against Window-Adapted NUTS and `posteriordb`

To place both fixed-length 3-Tier KM-MP and dynamic `KM-ChEES-MultiSeg` next to a tuned baseline, we compare them against BlackJAX window-adapted NUTS @cabezas2024blackjax @hoffman2014nouturn across 3 seeds, 4 chains, and 480 post-warmup draws on three synthetic targets and two hierarchical models from `posteriordb` @magnusson2025posteriordb (centered and non-centered Eight Schools @rubin1981estimation).
All samplers start from the same cold Gaussian positions $Normal(0, 0.5^2 I)$ per seed: NUTS uses 400 adaptive warmup steps, fixed-length KM-MP uses 60+60 pilot iterations (120 KM warmup steps on the oscillator), and `KM-ChEES-MultiSeg` uses 100 Stage-1 plus 120 Stage-2 ChEES warmup steps. Crucially, BlackJAX NUTS executes under `jax.jit(jax.vmap(...))` (lockstep across chains), whereas KM-MP executes under per-chain `jax.lax.map`, which biases CPU sampling `ESS/s` against NUTS when chains diverge in trajectory length.
On the $kappa = 10^6$ oscillator, we also include *dense-mass-matrix NUTS* (`NUTS (Dense)`) as an explicit fixed-subspace control.
All methods are scored with the same custom rank-normalized split-chain diagnostics; KM-MP variants do not instrument NUTS leapfrog divergences, so `Div.` is recorded as `null` (`--` in @tab:sota-pdb), while `Samp/Tot (s)` separates JIT-warmed sampling wall time from total end-to-end wall time (including warmup and XLA compilation).
Before running this comparison, an unarchived 64-chain check of `KM-ChEES-MultiSeg` from exact draws of Stiff Quartic Funnel (12D) for 40 steps at thresholds actively exercising all three tiers (`41%/50%/9%` Halton, `43%/48%/9%` uniform, `18%` to `20%` boundary bounces) yielded terminal-draw max $|z| = 1.51$ and $1.72$ (all-draws max $|z| = 1.41$ and $1.89$).

#figure(
  image("../results/figures/fig5_chees_multiseg.svg", width: 95%),
  caption: [3-seed mean worst-coordinate `Min-ESS` across five synthetic and `posteriordb` targets (4 chains $times$ 480 draws). `KM-ChEES-MultiSeg` increases `Min-ESS` over fixed-length `3-Tier KM-MP`.],
) <fig:chees-multiseg>

#figure(
  text(size: 6.4pt)[#include "../results/tables/table4_sota_posteriordb.typ"],
  caption: [Multi-seed reference comparison of fixed-length `3-Tier KM-MP`, dynamic `KM-ChEES-MultiSeg`, and BlackJAX window-adapted NUTS (3-seed means, 4 chains, 480 post-warmup draws from $Normal(0, 0.5^2 I)$ starts, CPU JAX; NUTS runs via `jax.vmap` while KM-MP runs via `jax.lax.map`). Synthetic targets report `SWD` against exact draws; `posteriordb` models (`pdb`) report standardized mean errors (`Max z`, `RMS z`) and relative SD error (`Max SD Err`). `Div.` reports mean post-warmup NUTS divergences (`--` for KM-MP variants); `R-hat` and `Min-ESS` use our custom rank-normalized split-chain diagnostics (baseline KM-MP had 1 stuck chain on seed 0 of Stiff Quartic Funnel, giving `R-hat = inf`; `KM-ChEES-MultiSeg` had no stuck chains); `ESS/1kG` uses the fused-segment modeled `0.25x` `bf16` cost convention for KM-MP variants and `1.0x` `fp64` gradients for NUTS (without granting NUTS a `bf16` discount); `Samp/Tot (s)` reports JIT-warmed sampling wall time vs. total end-to-end CPU wall time.],
) <tab:sota-pdb>

@fig:chees-multiseg and @tab:sota-pdb show four results:
- *`KM-ChEES-MultiSeg` vs. fixed-length KM-MP and diagonal NUTS (per-target, per-metric).*
  ChEES automatically adapts $K_(max)$ to `[7, 7, 8]` on Neal's Funnel, `[7, 8, 7]` on Stiff Quartic Funnel, `[8, 8, 7]` on centered Eight Schools, `[3, 2, 7]` on non-centered Eight Schools, and `[4, 4, 3]` on the 12D oscillator.
  Across all five targets, `KM-ChEES-MultiSeg` increases `Min-ESS` by $2.13 times$ to $6.38 times$ over fixed-length `3-Tier KM-MP` ($2.13 times$ to $4.3 times$ excluding the frozen-chain `0` convention on seed 0 of Stiff Quartic Funnel). In modeled `ESS/1kG`, it scores $1.96 times$ to $383.1 times$ higher than diagonal NUTS when KM-MP receives the unmeasured `0.25x` `bf16` discount and NUTS is billed at `1.0x` (under uniform `1.0x`/`2.0x` weights, NUTS beats or matches `KM-ChEES-MultiSeg` on four of five targets). On the individual targets:
  (1) On *Neal's Funnel* and *Stiff Quartic Funnel*, neither sampler has converged (`R-hat` `1.10` vs. `1.18` on Neal's Funnel; `1.07` vs. `1.10` on Stiff Quartic). `KM-ChEES-MultiSeg` has higher `Min-ESS` (`40.1` vs. `18.2`, and `60.0` vs. `48.9`) and lower SWD on Neal's Funnel (`0.319` vs. `0.327`), whereas diagonal NUTS achieves lower SWD on Stiff Quartic Funnel (`0.077` vs. `0.114`).
  (2) On *non-centered Eight Schools (`pdb`)*, `KM-ChEES-MultiSeg` has higher `Min-ESS` (`1446.3` vs. `1067.8`), whereas diagonal NUTS has lower `Max z` (`0.041` vs. `0.049`) and `Max SD Err` (`0.047` vs. `0.053`).
  (3) On *centered Eight Schools (`pdb`)*, `KM-ChEES-MultiSeg` has `Min-ESS = 86.2` vs. NUTS's `91.9`, and lower 3-seed mean `R-hat` (`1.05` vs. `1.08`), `Max z` (`0.113` vs. `0.165`), `RMS z` (`0.061` vs. `0.090`), and `Max SD Err` (`0.083` vs. `0.094`). However, this difference comes from NUTS seed 2 (`116` divergences, `Min-ESS = 17.8`); on seeds 0 and 1, NUTS has higher `Min-ESS` (`109.4` and `148.4` vs. `73.9` and `108.3`) and on seed 0 better `Max z` (`0.094` vs. `0.128`) and `RMS z` (`0.036` vs. `0.067`).
- *Where dense-mass NUTS leads in $d = 12$.*
  On the low-dimensional fixed-subspace *$kappa = 10^6$ oscillator ($d = 12$)*, *dense-mass NUTS* learns the $12 times 12$ global covariance during warmup and leads (`1190.0` Min-ESS, $hat(R) = 1.01$, `31.50` ESS/1kG, SWD `0.061`, `0.46` s warmed sampling / `25.49` s total), compared to `843.5` Min-ESS and matching SWD (`0.060`) for `KM-ChEES-MultiSeg`.
- *Where fixed-length and ChEES KM-MP beat diagonal-mass NUTS on the 12D oscillator.*
  On the 12D oscillator, BlackJAX diagonal-mass NUTS saturates the default tree-depth cap (`1,017` gradients/draw, $1.95 times 10^6$ post-warmup gradients for 1,920 draws) to reach `65.9` Min-ESS (`0.03` ESS/1kG, SWD `0.121`, `7.07` s warmed sampling, `9.6` sampling `ESS/s`).
  Under the fused-segment cost convention, fixed-length `3-Tier KM-MP` reaches `363.3` Min-ESS (`15.45` ESS/1kG, $458.2 times$ higher, `0.38` s warmed sampling, `971.5` sampling `ESS/s`, `30.24` s total), while `KM-ChEES-MultiSeg` reaches `843.5` Min-ESS (`12.91` ESS/1kG, $383.1 times$ higher than BlackJAX NUTS, `1.15` s warmed sampling, `749.4` sampling `ESS/s`).
- *CPU wall-clock and compilation comparison.*
  In @tab:sota-pdb, `KM-ChEES-MultiSeg` samples in `0.08` to `0.21` s on the four moderate targets (versus `0.04` to `0.15` s for vmapped diagonal NUTS), yielding 3-seed mean sampling `ESS/s` of `262.3` vs. `281.3` on Neal's Funnel, `267.3` vs. `816.8` on Stiff Quartic Funnel, `528.9` vs. `731.3` on centered Eight Schools, and `26036.8` vs. `27944.5` on non-centered Eight Schools. Thus, on moderate-stiffness CPU targets, `KM-ChEES-MultiSeg` trails diagonal NUTS in CPU sampling `ESS/s` and incurs higher total elapsed time including Stage-2 XLA compilation (`40.31` to `56.78` s total vs. `21.03` to `29.09` s for NUTS).
- *Cross-engine NUTS verification (`nutpie 0.16.11` & `CmdStan 2.40.0`).*
  To verify that the stiffness CFL barrier and funnel pathologies are not specific to BlackJAX, we benchmarked compiled Rust `nutpie 0.16.11` (Fisher-divergence diagonal adaptation via `bridgestan 2.9.0`) and C++ `CmdStan 2.40.0` (`diag_e`) on an uncontended 2-vCPU Google Colab VM (4 chains $times$ 3 seeds, 400 warmup / 600 sampling) with BridgeStan-vs-JAX log-density and gradient parity verified to `<= 3.0e-11` (`results/colab_sota_nuts.{csv,json}`; the Colab driver script is not archived in the repository, and `nutpie` low-rank adaptation, Exponential HMC, and public WALNUTS are not run).
  As shown in @tab:colab-nuts, on the 12D $kappa = 10^6$ rotated stiff oscillator both compiled diagonal NUTS engines also saturate near the default tree-depth cap (`2.39M` leapfrog steps for `nutpie`, `2.44M` for `CmdStan`, `996` and `1,019` per draw), yielding `0.113` and `0.041` `ESS/1kG`. Because `nutpie` reaches `271.1` Min-ESS (versus `65.9` for BlackJAX), `KM-ChEES-MultiSeg`'s `12.91` `ESS/1kG` is `114x` higher than `nutpie` (and `315x` higher than `CmdStan`).
  On `neals_funnel_10d`, both compiled engines incur neck divergences (`1.0` and `4.3`/run) and higher `R-hat` (`1.156` and `1.220` vs. `1.10` for `KM-ChEES-MultiSeg`); on `eight_schools_centered`, they incur `10.7` and `32.3` divergences/run with `RMS z = 0.071` and `0.077` (`R-hat = 1.063` for `nutpie` and `1.048` for `CmdStan`, vs. `KM-ChEES-MultiSeg`'s `RMS z = 0.061` and `R-hat = 1.05`).

#figure(
  text(size: 6.8pt)[
    #table(
      columns: 10,
      align: (left, left, right, right, right, right, right, right, right, right),
      stroke: none,
      inset: (x: 4.5pt, y: 4pt),
      table.hline(stroke: 1.0pt),
      table.header([*Target*], [*Engine*], [*Comp. (s)*], [*Samp. (s)*], [*Divs*], [*Max $hat(R)$*], [*Min-ESS*], [*Leapfrogs*], [*ESS/1kG*], [*ESS/s*]),
      table.hline(stroke: 0.6pt),
      [`oscillator_12d_kappa1e6`], [`nutpie 0.16.11`], [39.1], [11.73], [0.0], [1.018], [271.1], [2,390,313], [0.113], [23.1],
      [`oscillator_12d_kappa1e6`], [`CmdStan 2.40.0`], [17.9], [13.66], [0.0], [1.052], [100.9], [2,444,535], [0.041], [7.4],
      [`neals_funnel_10d`], [`nutpie 0.16.11`], [27.3], [0.23], [1.0], [1.156], [25.3], [72,051], [0.343], [109.6],
      [`neals_funnel_10d`], [`CmdStan 2.40.0`], [14.4], [0.36], [4.3], [1.220], [24.0], [115,406], [0.358], [85.0],
      [`eight_schools_centered`], [`nutpie 0.16.11`], [30.0], [0.19], [10.7], [1.063], [102.4], [26,255], [3.839], [526.2],
      [`eight_schools_centered`], [`CmdStan 2.40.0`], [16.1], [0.30], [32.3], [1.048], [115.9], [43,906], [2.835], [392.0],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Uncontended 2-vCPU Google Colab NUTS cross-check (3-seed means, 4 chains, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity `<= 3.0e-11`). `Samp. (s)` and `ESS/s` cover warmup plus sampling (excluding one-time C++ compilation).],
) <tab:colab-nuts>

== High-Dimensional Locally Stiff Scale-Up ($d = 256$ to $300$)

To test whether `3-Tier KM-MP` scales past the $d = 12$ regime where dense-mass NUTS leads and whether all three tiers operate jointly at high dimension, we benchmark two $d = 256$ to $300$ targets (3 seeds, 4 chains, initialized from cold draws $q_0 ~ Normal(0, 0.5^2 I_d)$ before KM pre-relaxation, CPU JAX; both plans use hand-set configuration rather than the automated Phase-1 pipeline):
1. *Rotated Oscillator (256D)*: rank-3 dense orthonormal rotated stiff modes $kappa = (10^6, 2.5 times 10^5, 4 times 10^4)$ plus smooth nonlinear quadratic shears on coordinates $(0, 1)$ and $(2, 3)$ (400 draws, Phase-1 warmup uses 40-iteration L-BFGS-B relaxation plus 120 KM steps, counted in total wall time, whereas NUTS starts cold).
2. *Rotated Stiff Wall (300D)*: smooth $Normal(0, I_(300))$ interior with rank-3 rotated one-sided softplus walls $U_(op("wall"))(q) = 1/2 sum_(j=1)^3 kappa_j (op("softplus")(beta (v_j^top q - R)) / beta)^2$ at $kappa = (10^6, 3 times 10^5, 10^5)$, $R = 0.8$, $beta = 100$ (600 draws; Phase-1 warmup uses 30 clipped-GD steps plus 160 KM steps, whereas NUTS starts cold). Because the three rotated marginals $u_j = v_j^top q$ are independent and 1D, reference moments are available via Gauss-Kronrod quadrature ($EE[u] = (-0.3770, -0.3741, -0.3714)$).

We compare per-chain `3-Tier KM-MP` against a seed-0 vmapped lockstep control (`vmap`), BlackJAX Diagonal NUTS (300 warmup steps, vmapped), BlackJAX Dense NUTS (seed 0 under a 120 s end-to-end process timeout covering subprocess startup, JAX import, compilation, warmup, sampling, and diagnostics), and Pure `bf16` HMC (including an `fp64`-GD pre-relaxed control on the 300D wall). Unlike the standard suite's `fp64` target wrapper, both high-dimensional targets define `bf16` projections and penalties directly in their fast log-density.

#figure(
  text(size: 6.5pt)[#include "../results/tables/table5_high_d_stiff.typ"],
  caption: [High-dimensional ($d = 256, 300$) CPU wall-clock benchmark (3-seed means for multi-seed rows, 4 chains, initialized from $q_0 ~ Normal(0, 0.5^2 I_d)$ before KM pre-relaxation; 400 draws on 256D oscillator, 600 draws on 300D stiff wall). `T1/T2/T3 %` gives empirical tier occupancy; `Div.` reports NUTS divergences (`--` for KM-MP and Pure `bf16` HMC); `Stuck` reports mean frozen chains out of 4; `ESS/s (S)` and `ESS/s (Tot)` report CPU `Min-ESS` per second of sampling and total wall time. KM-MP reuses compiled XLA kernels across seeds 1 and 2 while the NUTS runner compiles a fresh jitted function per seed call. Dense NUTS hit the 120 s end-to-end process timeout (`TIMEOUT`), so sample time and ESS are unavailable (`--`).],
) <tab:high-d-stiff>

@tab:high-d-stiff shows four findings:
- *Dense-mass NUTS hits the 120 s end-to-end process timeout.*
  At $d = 256$ and $d = 300$, dense-mass NUTS exceeds the 120 s single-seed process budget (which includes subprocess startup, JAX import, and XLA compilation; an $O(d^3)$ factorization at $d = 256$ itself takes milliseconds, and dense NUTS cannot globally precondition a one-sided nonlinear wall). Because dense NUTS did not complete and only two dimensions are tested, linear scaling in $d$ is not established against dense NUTS.
  On *Rotated Oscillator (256D)*, diagonal NUTS reaches `Min-ESS = 18.2` ($hat(R) = 1.177$, `8.430` s sampling), Pure `bf16` HMC freezes (`4/4` stuck chains at step size `0.20`), and `3-Tier KM-MP` achieves `191.5` Min-ESS ($hat(R) = 1.044$, `0/4` stuck chains) at `782.5` sample `ESS/s` ($359.1 times$ vmapped diagonal NUTS) and `306.3` 3-seed mean total `ESS/s` ($305.4 times$ diagonal NUTS when amortizing KM-MP's cached XLA kernel across seeds 1 and 2; on matched cold-compile seed 0, the total `ESS/s` ratio is $22.2 times$, `25.98` vs. `1.17`).
- *3-tier switching on Rotated Stiff Wall (300D).*
  `3-Tier KM-MP` exercises all three tiers dynamically ($65%$ Tier 1 / $17%$ Tier 2 / $18%$ Tier 3), mixes with `0/4` stuck chains (`Min-ESS = 308.0`, $hat(R) = 1.032$), matches 1D quadrature moments (3-seed mean max $|Delta EE[u_j]| = 0.045$), and delivers `1032.3` sample `ESS/s` ($10.4 times$ vmapped diagonal NUTS's `99.3`) and `478.7` 3-seed mean total `ESS/s` ($14.3 times$ diagonal NUTS's `33.5` with kernel caching across seeds 1 and 2; on matched cold-compile seed 0, the total `ESS/s` ratio is $2.31 times$, `64.59` vs. `27.98`).
  However, diagonal NUTS achieves higher raw `Min-ESS` (`408.1` vs. `308.0`) and lower `R-hat` (`1.018` vs. `1.032`) on this target (note that moment error `max_u_mean_err` was not computed for NUTS in `high_d_stiff.csv`), and its `1201 / 2400` ($50.0%$) divergences are energy-error rejections at the sharp $beta = 100$ wall boundary, not stalling.
- *Per-chain vs. vmapped CPU execution.*
  In the matched seed-0 pairs, per-chain sampling takes `0.428` s versus `0.389` s for `jax.vmap` on 256D, and `0.449` s versus `0.371` s on 300D. On seeds 1 and 2 (after host/XLA state warms), per-chain sampling drops to `0.209` s on 256D and `0.253` s on 300D (yielding 3-seed means of `0.282` s and `0.319` s, with 2.4x seed-to-seed variation on 256D: `0.428`, `0.179`, `0.238` s), whereas `jax.vmap` was only timed on seed 0. On GPU/TPU, lockstep SIMD execution still requires chain-bucketing dispatch to realize branching savings.
- *Pure `bf16` control and Opt-In `HANRA-v2` on 128D Multiplicative Rotated Funnels.*
  From cold starts on the 300D stiff wall, Pure `bf16` HMC suffers `1`, `2`, and `2` stuck chains out of `4` across the three seeds (mean `1.7/4`, `Min-ESS = 0.0`, $hat(R) = infinity$).
  However, if pre-relaxed into the smooth interior via `fp64` gradient descent (`Pure bf16 (fp64-GD ctrl)`), Pure `bf16` HMC achieves `129.2` Min-ESS ($hat(R) = 1.046$) and `3696.4` sample `ESS/s` on CPU because the wall-tail mass is small enough to MH-reject wall hits without resolving the wall.

  Separately, to test state-dependent multiplicative stiffness where the isotropic anchor fails, we evaluate a 128D gated multiplicative rotated funnel ($kappa = (10^5, 3 times 10^4, 10^4)$, $z ~ Normal(0, 1)$) under both a smooth gate ($beta = 4, z_0 = 0.5$, $PP(z > 0.5) = 0.309$) and a sharp gate ($beta = 20, z_0 = 0.8$, $PP(z > 0.8) = 0.212$), with $4$ chains $times$ $600$ draws (1 seed).
  Note three protocol details: all KM variants start the 600-draw measured run directly at the exact draws with no warmup, whereas diagonal NUTS first runs 300 adaptive warmup steps; isotropic KM uses anchor width $sigma_a = 0.50$, whereas `HANRA-v2` uses $sigma_a = 0.25$ (smooth gate) and $0.30$ (sharp gate); and both regimes share the same stiffness spectrum $kappa = (10^5, 3 times 10^4, 10^4)$.
  In unarchived regression tests on $d = 16$ ($8$ chains $times$ $400$ draws from exact starts), `HANRA-v2` gave $hat(EE)[z] = +0.078$ and $hat(EE)[sum_j (1 + tau_j(z)) u_j^2] = 2.946$ vs. `3.000`, deterministic Lanczos restart captured all 3 degenerate stiff modes, and `FG-KM` achieved flip round-trip error $7.44 times 10^(-15)$.

#figure(
  text(size: 6.5pt)[#include "../results/tables/table6_mult_funnel_128d.typ"],
  caption: [128D gated multiplicative rotated funnel benchmark ($kappa = (10^5, 3 times 10^4, 10^4)$, 4 chains $times$ 600 draws from exact starts, 1 seed). KM variants start directly at exact draws (anchor width `0.50` for isotropic vs. `0.25`/`0.30` for `HANRA-v2`), whereas NUTS first runs 300 adaptive warmup steps. `Div.` reports NUTS divergences (`--` for KM variants); `Cross.` reports total gate crossings across all 4 chains (including the first transition from initialization for KM).],
) <tab:mult-funnel-128d>

  As @tab:mult-funnel-128d shows, on the smooth gate diagonal NUTS suffers `408` divergences and is biased out of the stiff throat (`z mean = -0.695`, `P(z > 0.5) = 0.082`, per-chain occupancies `[0.100, 0.228, 0.000, 0.000]`, `111` crossings `[33, 78, 0, 0]`, `2.98` sampling `ESS/s`).
  Isotropic `3-Tier KM-MP` freezes on the smooth gate (`Min-ESS = 0.0`, $hat(R) = infinity$, `Acc. = 0.132`, `0` crossings, per-chain occupancies `[0, 0, 0, 1]`), whereas opt-in `HANRA-v2` produces gate crossings where the isotropic anchor produces none (`17` crossings `[4, 0, 12, 1]`, per-chain occupancies `[0.402, 0.000, 0.395, 0.308]`, `Acc. = 0.198`, `Min-ESS = 5.2`, $hat(R) = 2.13$, `2.35` sampling `ESS/s`; `FG-KM + HANRA-v2` achieves `14` crossings `[9, 0, 2, 3]`, per-chain occupancies `[0.905, 0.000, 0.003, 0.210]`, `Acc. = 0.385`, `z mean = -0.026`, `P(z > 0.5) = 0.280`, `Min-ESS = 6.5`, $hat(R) = 1.65$, `4.71` sampling `ESS/s`). Still, one chain has zero crossings in both HANRA runs, and the elevated $hat(R)$ (`1.65` to `2.13`) and low `Min-ESS` (`5.2` to `6.5`) show slow mixing and limit any accuracy claim.
  On the sharp gate, diagonal NUTS suffers `375` divergences and misses the stiff throat (`P(z > 0.8) = 0.000`, `0` crossings, yielding an apparent `Min-ESS = 251.4` on the smooth half-space alone). All three KM variants also make zero gate crossings across all four chains, with per-chain occupancies `[0, 0, 0, 1]`: their pooled `P(z > 0.8) = 0.250` comes solely from initialization and provides no evidence of transport across the sharp throat.

= Discussion and Limitations

*Scope of contribution and recommendation against hard-partition switching.*
Our theoretical and empirical evidence—confirmed cleanly on converged chains in @tab:converged—supports two standalone, defensible contributions rather than the 3-tier Spatial-JIT cascade as a combined default:
1. *`bf16`-Force / `fp64`-State Canonical Shears (Proposition 1):* Restricting `bfloat16` arithmetic to a position-only force oracle inside `fp64` velocity Verlet with `fp64` endpoints preserves Lebesgue measure and $F$-reversibility in exact arithmetic, retains $85\%$ to $94\%$ of `fp64` HMC's uniform-weight efficiency on converged CPU targets (`98.00` vs. `115.02` on Eight Schools; `90.70` vs. `96.28` on Student-$t$), delivers *`9.29x`* real end-to-end GPU wall-clock speedup (`24.76x` raw force kernel) on an NVIDIA L4 over `Pure fp64 HMC` at `Max |z| = 0.0118` (@tab:colab-gpu-bf16), and outperforms the 3-tier cascade on every standard target (`1.74x` to `4.56x` modeled `ESS/1kG`, `1.74x` to `1.79x` uniform on converged runs) as well as on the pre-relaxed 300D wall.
2. *Anchored Matrix-Free Shifted Krylov-Magnus HMC (Theorem 1):* Linearizing local stiff modes via $m$ CGS-reorthogonalized Lanczos HVPs around a flip-antisymmetric auxiliary midpoint anchor removes the explicit leapfrog stability ceiling on fixed-subspace stiffness in $d = 12$ to $300$ with zero Lanczos truncation bias ($108 times$ uniform and $177 times$ modeled `ESS/1kG` over 4-step `fp64` HMC on the converged 12D $kappa = 10^6$ oscillator; $28.05 times$ over trajectory-matched `fp64` HMC), matching the 3-tier cascade identically on stiff oscillators without guard overhead.

By contrast, our empirical ablation of the hard-partition *3-Tier Spatial-JIT* cascade shows that disjoint deterministic guard partitions incur unnecessary curvature-probe overhead on smooth targets and $15\%$ to $31\%$ reverse-membership bounces near tier boundaries without beating the appropriate single-tier primitive on either regime. Rather than hard bounce partitions, future multiscale samplers that seek to blend low-precision leapfrog with exponential or variable-step integrators should use *soft stochastic tier selection* via Gibbs Self-Tuning (GIST) @bou-rabee2026gist—where tier choice is a randomized auxiliary transition whose proposal ratio enters the MH acceptance smoothly without hard-boundary rejections—or single-tier smooth variable-step / exponential-force integrators (such as velocity-rescaled or variational exponential-force leapfrog, VEFRL).

*Limitations.*
First, on low-stiffness CPU standard targets, chains at 400 macro-steps have not converged (`R-hat` `1.23` to `2.5`), raw `Min-ESS` trails `fp64` HMC on 3 of 5 targets, and modeled `ESS/1kG` gains vanish under uniform `fp64` cost weights ($1.0 times$ force, $2.0 times$ probe/HVP) or endpoint caching on Neal's Funnel; furthermore, `KM-ChEES-MultiSeg` trails vmapped diagonal NUTS in CPU sampling `ESS/s` on all four moderate targets, and while @tab:colab-gpu-bf16 validates `9.29x` end-to-end GPU speedups for single-tier Proposition 1 on a dense matrix-multiply posterior, realizing comparable GPU speedups for adaptive multi-tier switching still requires chain-bucketing dispatch.
Second, all stiff-target runs bypass automated Phase-1 calibration via hand-set configurations (`is_extreme_stiff` or fixed plans) and use exact-draw starts (12D oscillator in @tab:main-bench, 128D funnel) or KM-only pre-relaxation (256D/300D in @tab:high-d-stiff), while `nutpie` low-rank adaptation, Exponential HMC, and public WALNUTS are not run.
Third, Theorem 1 and Lemma 1 hold only in exact arithmetic (floating-point rounding near `bf16` cell boundaries can flip guard predicates without a formal bias bound) and prove stationarity rather than ergodicity: because kernel $B$ never moves mass between tiers and reverse-membership bounces reach $15%$ to $31%$, reducibility or slow tier crossing is a practical risk (illustrated by the frozen isotropic chains in @tab:mult-funnel-128d).
Fourth, on continuously varying multiplicative rotated funnels, `HANRA-v2` incurs $3 times$ Lanczos cost per Tier-3 step, mixes slowly on the smooth gate ($hat(R) in [1.65, 2.13]$), and produces zero crossings on the sharp gate; separated multimodal posteriors also require multi-chain initialization or tempering.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
