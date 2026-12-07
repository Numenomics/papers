#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
  subtitle: "Exact-Arithmetic Target Invariance, IEEE-754 Hardening, and an Empirical Ablation of 3-Tier Spatial Switching",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hamiltonian Monte Carlo (HMC) faces two bottlenecks: uniform double-precision force evaluations waste arithmetic across smooth regions, while explicit leapfrog stalls behind the $h < 2 / sqrt(lambda_(max))$ stability ceiling on stiff multiscale targets. We establish two exact-arithmetic geometric HMC primitives that preserve the double-precision target law without quantization or truncation bias. First, *mixed-precision canonical shears* (Proposition 1) restrict bfloat16 arithmetic to a position-only force oracle inside double-precision leapfrog updates and Metropolis-Hastings checks. Second, *Anchored Matrix-Free Shifted Krylov-Magnus HMC* (Theorem 1) integrates stiff modes analytically via Lanczos Hessian-vector products around a flip-antisymmetric auxiliary midpoint anchor. We also resolve three finite-precision IEEE-754 edge cases: near-mode curvature fallback, strict reverse-tier verification, and single-rounded double-to-bfloat16 conversion. On an NVIDIA L4 GPU for dense Bayesian logistic regression ($N = 65,536, d = 256$), bfloat16 force evaluations yield a 9.29x end-to-end speedup over double-precision HMC at matched accuracy. On a 12D rotated oscillator ($kappa = 10^6$), standalone Krylov-Magnus achieves 28x higher efficiency than trajectory-matched double-precision HMC. Finally, an ablation of hard-partition 3-tier switching shows that single-tier primitives outperform the cascade across all regimes, favoring standalone deployment or soft stochastic tier selection.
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

Hierarchical Bayesian models such as Neal's funnel @neal2003slice, Eight Schools @rubin1981estimation, curved Rosenbrock ridges @pagani2022ndim, and stiff differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb exhibit local curvature spanning orders of magnitude across the typical set. Standard Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc and NUTS @hoffman2014nouturn use a single global step size $h$, which faces the explicit velocity Verlet stability limit $h < 2 / sqrt(lambda_(max))$ in stiff regions and wastes gradient budget crawling through smooth regions.

Locally adaptive leapfrog samplers such as WALNUTS @bou-rabee2026walnuts, locally adaptive HMC @tran2026locally, GIST @bou-rabee2026gist @bou-rabee2024localgist, and Delayed-Rejection HMC @modi2024delayed @turok2024sampling shrink $h$ locally, but still require $O(sqrt(lambda_(max)))$ explicit sub-steps across stiff regions and evaluate every force in full precision. Exponential integrators @hochbruck2010exponential @blanes2009magnus and Exponential HMC @chao2015exponential remove linear stiffness using a static global Gaussian split, while Riemannian Manifold HMC @girolami2011riemann and SoftAbs @betancourt2013general adapt metrics continuously at $O(d^3)$ factorization cost per step. Meanwhile, hardware-aware MCMC studies @sountsov2024running @hoffman2021chees warn that bfloat16 leapfrog updates degrade energy conservation, and recent mixed-precision analyses @solinas2026neural bound discrete MH bias rather than constructing invariant continuous HMC kernels (@tab:positioning).

We establish two standalone, exact-arithmetic geometric HMC primitives and evaluate a hard-partition 3-tier switching cascade (3-Tier KM-MP) as an empirical ablation:
1. *Mixed-Precision Canonical Shears (Proposition 1):* Restricting bfloat16 arithmetic to a deterministic position-only force oracle inside double-precision state updates and Metropolis-Hastings (MH) checks preserves Lebesgue measure and exact $F$-reversibility without force differentiability.
2. *Anchored Matrix-Free Shifted Krylov-Magnus HMC (Theorem 1):* Linearizing local stiff modes around a flip-antisymmetric auxiliary midpoint anchor $a ~ r(a | q, p)$ via $m$ CGS-reorthogonalized Lanczos Hessian-vector products (HVPs) @lanczos1950iteration ($O(m^2 d + m^3)$ assembly, $O(m d)$ modal flow) eliminates the leapfrog stability ceiling on fixed-subspace stiff modes with zero Lanczos truncation bias at the invariant-law level.
3. *Empirical Ablation of Hard-Partition 3-Tier Switching (Lemma 1) and IEEE-754 Hardening:* Combining both primitives with a double-precision mid-tier via disjoint flip-symmetric guards ($cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$) preserves exact invariance, but Pure bfloat16-Force HMC strictly beats the 3-tier cascade on all non-stiff targets while Always-KM matches it identically on stiff oscillators. We also resolve three IEEE-754 edge cases (@app:ieee754) and argue for standalone deployment or soft stochastic GIST tier selection @bou-rabee2026gist.

#figure(
  table(
    columns: 6,
    align: (left, left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Method*], [*Adaptation*], [*Integrator*], [*Reversibility*], [*Ref. Precision*], [*Stiffness Cost*]),
    table.hline(stroke: 0.6pt),
    [WALNUTS @bou-rabee2026walnuts], [Dyadic micro-step $epsilon_i$], [Leapfrog only], [Backward micro-step check], [Homog. fp64], [$O(sqrt(lambda_(max)))$ sub-steps],
    [DR-HMC @modi2024delayed], [Rejection fallback], [Leapfrog only], [Delayed-rejection MH], [Homog. fp64], [Coarse + fine leapfrog],
    [Exp-HMC @chao2015exponential], [Static global split], [Global exponential], [Symmetric splitting], [Homog. fp64], [$O(d^3)$ one-time cov.],
    [RMHMC @girolami2011riemann], [Local metric $G(q)$], [Implicit leapfrog], [Fixed-point solves], [Homog. fp64], [$O(d^3)$ per step],
    [*3-Tier KM-MP (Ours)*], [*Nested 3-tier guards*], [*bf16 LF $arrow.r$ fp64 LF $arrow.r$ KM*], [*Nested Closure*], [*bf16 / fp64*], [*$m$ HVPs + $n_(op("stiff")) + 1$ res. grads*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning against multiscale and geometric HMC methods. Ref. Precision lists standard reference implementations; Section 3 compares against a custom 2-level reversible leapfrog baseline and NUTS, not full WALNUTS or DR-HMC.],
) <tab:positioning>

= Mathematical Formulation

We target a continuous potential $U : RR^d -> RR$ with canonical density $pi(z) prop exp(-H(z))$ on phase space $z = (q, p) in RR^(2 d)$, frozen diagonal mass matrix $M = diag(m_1, dots, m_d)$ ($s = M^(-1/2)$), and
$ H(q, p) = U(q) + 1/2 norm(s dot.o p)_2^2. $ <eq:hamiltonian>
Endpoint MH checks use IEEE-754 double precision ($H_(op("fp64"))$). The momentum-flip involution $F(q, p) = (q, -p)$ satisfies $F compose F = op("id")$, $|det nabla F| = 1$, and $H(F(z)) = H(z)$. All mass matrices, step sizes, and thresholds are frozen during Phase-1 planning before Phase-2 sampling.

== Mixed-Precision Canonical Shears

Updating $(q, p)$ directly in bfloat16 breaks bijectivity. Instead, we keep $(q, p)$ in double precision and confine bfloat16 arithmetic to a deterministic position-only force oracle:
$ g_(op("bf16"))(q) := op("cast")_(op("fp64"))(op("cast")_(op("bf16"))(nabla U_(op("bf16"))(op("cast")_(op("bf16"))(q)))). $ <eq:bf16-oracle>
The fast macro-integrator $Phi_(op("fast"))$ applies $n_(op("fast"))$ double-precision velocity Verlet substeps of size $h_(op("fast"))$:
$ p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q), quad q arrow.l q + h_(op("fast")) (s^2 dot.o p), quad p arrow.l p - h_(op("fast"))/2 g_(op("bf16"))(q). $ <eq:fast-verlet>

#proposition(title: "Lebesgue Measure Preservation and Reversibility of Quantized-Force Shears")[
  Let $g : RR^d -> RR^d$ be any finite measurable map depending solely on $q$. In exact real arithmetic, $Phi_(op("fast"))$ in @eq:fast-verlet is Lebesgue measure-preserving and strictly $F$-reversible:
  $ F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1). $
  For the piecewise-constant oracle $g_(op("bf16"))$ in @eq:bf16-oracle, $nabla Phi_(op("fast"))(z)$ exists and satisfies $det nabla Phi_(op("fast"))(z) = 1$ Lebesgue-a.e.
] <prop:mp-shear>

(Proof in @app:proofs.) Because $H_(op("fp64"))$ governs endpoint MH acceptance, bfloat16 quantization affects acceptance and autocorrelation but not the exact-arithmetic invariant law @rasmussen2003gaussian. In IEEE-754 arithmetic, rounding across a bfloat16 cell boundary can still flip a guard predicate; @app:ieee754 documents an explicit CPU boundary witness and single-rounded double-to-bfloat16 conversion.

== Recursive 3-Tier Curvature Guards and Nested Closure

A gradient-norm stiffness proxy $sigma_(op("grad"))(q) = norm(s dot.o g_(op("bf16"))(q))_2$ mistakes steep linear slopes for high curvature. We instead use a position-only directional Rayleigh-quotient proxy via forward-mode JVP of $g_(op("bf16"))$:
$ sigma_(op("curv"))(q) := |u(q)^top (s dot.o cal(J)_(g_(op("bf16")))(q)[s dot.o u(q)])|, $ <eq:curv-proxy>
where $tilde(g)(q) = s dot.o g_(op("bf16"))(q)$ and $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + 10^(-12))$ (setting $sigma_(op("curv"))(q) = infinity$ on non-finite output, with a near-mode $e_0$ fallback in @app:ieee754). Although @eq:curv-proxy can underestimate $lambda_(max)$ when $nabla U(q)$ is orthogonal to a stiff subspace or on indefinite Hessians, exact invariance requires only $F$-invariance of $sigma_(op("curv"))(q)$.

To separate bfloat16 rounding failures from extreme stiffness, we define two flip-symmetric endpoint predicates $A_1, A_2$:
$ A_k(z, z') := ind[op("finite")(z, z') and max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) <= tau_k and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_k], quad k in {1, 2}, $ <eq:guard>
which satisfy
$ A_k(z, z') = A_k(F(z'), F(z)) quad forall z, z' in RR^(2 d), quad k in {1, 2}. $ <eq:guard-sym>
With Tier-1 bfloat16 leapfrog $Phi_1 = Phi_(op("fast"))$ and Tier-2 double-precision leapfrog $Phi_2 = Phi_(op("mid"))$, we partition phase space disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$:
$ cal(F)_1 := {z : A_1(z, Phi_1(z)) = 1}, quad cal(F)_2 := {z in cal(F)_1^c : A_2(z, Phi_2(z)) = 1}, quad cal(S) := (cal(F)_1 union cal(F)_2)^c. $ <eq:partition>

#lemma(title: "Recursive Nested Closure")[
  Let $Phi_1, dots, Phi_(K-1)$ be Lebesgue measure-preserving, $F$-reversible maps with flip-symmetric predicates $A_1, dots, A_(K-1)$ (arbitrary thresholds $(tau_k, Delta H_k)$), and set $cal(F)_k := {z in.not union.big_(j < k) cal(F)_j : A_k(z, Phi_k(z)) = 1}$. In exact arithmetic, for every $z in cal(F)_k$, the reversed image $w = F(Phi_k(z))$ satisfies $A_k(w, Phi_k(w)) = 1$. Thus:
  1. $cal(F)_1$ is closed under $F compose Phi_1$ ($w in cal(F)_1$ without reverse checks).
  2. For $k >= 2$, verifying $w in cal(F)_k$ reduces to checking only $w in.not union.big_(j < k) cal(F)_j$.
] <thm:closure>

(Proof in @app:proofs.) Away from IEEE-754 boundary flips (@app:ieee754), Tier 1 requires no reverse check, Tier 2 checks only $w in.not cal(F)_1$ (short-circuiting if $sigma_(op("curv"))(q') > tau_1$), and both tiers short-circuit logically whenever $sigma_(op("curv"))(q) > tau_k$, routing extreme stiffness straight to Tier 3.

== Anchored Matrix-Free Shifted Krylov-Magnus HMC

On $cal(S)$, linearizing around $q$ breaks reversibility and un-anchored midpoint linearization breaks volume preservation. Following involutive MCMC @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating, we augment $(z, a)$ with a stochastic auxiliary anchor $a in RR^d$, producing a frozen-coefficient quadratic/linear split inspired by single-point Magnus splitting @magnus1954exponential @blanes2009magnus.

1. *Flip-antisymmetric midpoint anchor:* Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2), quad R = 3 sqrt(d), quad c_a = 1/2 n_(op("stiff")) h_(op("stiff")). $ <eq:anchor-mean>
Because the displacement is odd in $p$, $mu_a(q, p)$ and $mu_a(q', -p')$ aim toward a shared midpoint region while exactness relies only on $log r(a | q', -p') - log r(a | q, p)$. Phase 1 freezes $sigma_a$ from ${0.75, 1.0, 1.5, 2.25} times max(n_(op("stiff")) h_(op("stiff")), 0.75)$ on 16 high-curvature pilot states.

2. *Matrix-free positive-curvature Lanczos operator:* In whitened shifted coordinates $tilde(q) = s^(-1) dot.o (q - a), tilde(p) = s dot.o p$, seed $v_1(a) = tilde(g)_0 / norm(tilde(g)_0)_2$ (fallback $e_0$ if $norm(tilde(g)_0)_2 <= 10^(-12)$) and run $m$ steps of single-pass CGS-reorthogonalized Lanczos @lanczos1950iteration on $tilde(H)(a) v = s dot.o (nabla^2 U_(op("fp64"))(a)(s dot.o v))$ (zero-padding on lucky breakdown $beta_r <= 10^(-10)$), costing $m$ HVPs, $O(m^2 d)$ orthogonalization, and an $O(m^3)$ tridiagonal eigensolve $T_m = U_m diag(lambda_1, dots, lambda_m) U_m^top$. Capping $lambda_j <= 10^8$, setting $omega_j = sqrt(max(lambda_j, 0))$, and defining $I_+ := {j : omega_j > 10^(-3)}$, we form
$ tilde(A)_m^+(a) := sum_(j in I_+) omega_j^2 w_j w_j^top = W_m^top diag(omega_j^2 ind[j in I_+]) W_m, quad W_m := U_m^top Q_m. $ <eq:lanczos-op>

3. *Exact Shifted-Oscillator Strang splitting:* Project $tilde(g)_0$ onto $I_+$ ($hat(g)_j = (W_m tilde(g)_0)_j ind[j in I_+]$, $d_j = hat(g)_j / omega_j^2$ on $I_+$, $tilde(g)_(parallel) = W_m^top hat(g)$) and split $tilde(H)$ algebraically using the identical operator @eq:lanczos-op:
$ tilde(H)(tilde(q), tilde(p)) = underbrace(1/2 norm(tilde(p))_2^2 + 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) + tilde(g)_(parallel)^top tilde(q), tilde(H)_0(tilde(q), tilde(p); a)) + underbrace(U_(op("fp64"))(a + s dot.o tilde(q)) - 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) - tilde(g)_(parallel)^top tilde(q), tilde(R)(tilde(q); a)). $ <eq:km-split>
Each step of size $h_(op("stiff"))$ applies Strang splitting @strang1968construction @hairer2006geometric: a residual half-kick $-nabla_(tilde(q)) tilde(R)$, exact closed-form $cos(omega_j h_(op("stiff"))), sin(omega_j h_(op("stiff")))$ rotations on $(c_(q,j) + d_j, c_(p,j))$ for $j in I_+$ plus free drift on the complement, and a second residual half-kick. Repeating $n_(op("stiff"))$ times defines $Phi_(op("KM"))(dot ; a)$ (matching a dense augmented matrix exponential within $1.11 times 10^(-16)$ in regression tests; @app:ieee754).

#theorem(title: "Pre-Refresh Skew-Detailed Balance, Target Stationarity, and Zero Lanczos Truncation Bias")[
  Assume $U$ is finite and $C^1$ on $RR^d$ (with HVP existing everywhere) and $a |-> (W_m(a), Omega(a), I_+(a), hat(g)(a))$ is deterministic and measurable. In exact arithmetic, for every frozen $a in RR^d$, $Phi_(op("KM"))(dot ; a)$ satisfies $tilde(H)_0 + tilde(R) equiv tilde(H)$ (zero Lanczos truncation bias), preserves $2 d$-dimensional Lebesgue measure fiberwise, and satisfies $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$. Define the unified involutive MH kernel $B$ proposing $T(z) = F(Phi_k(z))$ on $cal(F)_k$ ($k in {1, 2}$) and $T_a(z) = F(Phi_(op("KM"))(z; a))$ on $cal(S)$ with acceptance probability
  $ alpha_(op("stiff"))(z -> z'; a) = ind[w in cal(S) and op("finite")(z')] dot min(1, exp(H(z) - H(z') + log r(a | w) - log r(a | z))), $ <eq:stiff-mh>
  where $z' = Phi_(op("KM"))(z; a), w = F(z')$. Then:
  1. $B$ satisfies *ordinary detailed balance* with respect to $pi(z) prop exp(-H(z))$.
  2. $K_(op("MH")) = F B$ (accepting $Phi(z)$ and bouncing to $F(z)$ on rejection) is *skew-reversible* and preserves $pi(z)$.
  3. Composing $K_(op("MH"))$ with exact OU partial momentum refreshment $O$: $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ yields a *stationary* kernel $O K_(op("MH"))$ preserving $pi(z)$ (Algorithm 1).
] <thm:km-exact>

(Proof in @app:proofs.) Although $B$ never crosses tier boundaries, the final flip $F$ and OU refreshment $O$ perturb $p$ and enable tier transitions on subsequent steps; Theorem 1 proves stationarity, not ergodicity. Algorithm 1 summarizes one macro-step.

#algorithm(title: "Single Step of 3-Tier Spatial-JIT Krylov-Magnus Mixed-Precision HMC")[
  *Input:* Double-precision state $z = (q, p)$, frozen Phase-1 plan $(s, h_(op("fast")), n_(op("fast")), h_(op("mid")), n_(op("mid")), h_(op("stiff")), n_(op("stiff")), m, tau_1, tau_2, Delta H_1, Delta H_2, c_a, R, sigma_a, rho)$.
  1. Evaluate $H_0 = H_(op("fp64"))(z)$ and $sigma_0 = sigma_(op("curv"))(q)$ via @eq:curv-proxy.
  2. *Tier 1 ($cal(F)_1$):* If $sigma_0 <= tau_1$, run $z_1 = Phi_1(z)$ (bf16 forces, fp64 state). If finite, $sigma_(op("curv"))(q_1) <= tau_1$, and $|H_(op("fp64"))(z_1) - H_0| <= Delta H_1$, admit Tier 1 with $log alpha = min(0, H_0 - H_(op("fp64"))(z_1))$ (no reverse check by Lemma 1).
  3. *Tier 2 ($cal(F)_2$):* Else if $sigma_0 <= tau_2$, run $z_2 = Phi_2(z)$ (fp64). If finite, $sigma_(op("curv"))(q_2) <= tau_2$, and $|H_(op("fp64"))(z_2) - H_0| <= Delta H_2$, admit Tier 2 and verify $w_2 = (q_2, -p_2) in.not cal(F)_1$ (short-circuited if $sigma_(op("curv"))(q_2) > tau_1$); set $log alpha = min(0, H_0 - H_(op("fp64"))(z_2))$ if $w_2 in.not cal(F)_1$, else $-infinity$.
  4. *Tier 3 ($cal(S)$):* Else sample $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$, build $(W_m, Omega, I_+, hat(g))$ via $m$ Lanczos HVPs at $a$, integrate $z_s = Phi_(op("KM"))(z; a)$, verify $w_s = (q_s, -p_s) in cal(S)$ (short-circuited via $sigma_(op("curv"))(q_s)$), and set $log alpha = min(0, H_0 - H_(op("fp64"))(z_s) + log r(a | w_s) - log r(a | z))$ if $w_s in cal(S)$ and finite, else $-infinity$.
  5. *Involutive MH + OU refreshment:* Accept $(q', p')$ with probability $exp(log alpha)$, else bounce to $(q, -p)$; refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

*Dynamic trajectory adaptation (`KM-ChEES-MultiSeg`) and opt-in `HANRA-v2`.* Because $K_(op("MH")) = F B$ preserves $pi(z)$, composing $(K_(op("MH")))^(K_t)$ for state-independent $K_t in {1, dots, K_(max)}$ followed by full refreshment ($rho = 0$) leaves $pi(z)$ invariant while letting each short segment choose its own tier and local anchor. `KM-ChEES-MultiSeg` tunes $h_(op("fast"))$ and $K_(max) in {1, dots, 8}$ in a frozen two-stage ChEES warmup @hoffman2021chees (100 + 120 steps), draws $K_t$ via Cranley-Patterson randomized Halton jittering in Phase 2, and caches $(U_(op("fp64"))(q), g_(op("bf16"))(q), sigma_(op("curv"))(q))$ across segments (cutting Tier-1 work per 4-step segment by $43\%$–$50\%$) inside `jax.lax.map`. For state-dependent multiplicative rotated funnels where isotropic anchors fail, @app:hanra details an opt-in Hessian-Aligned Newton-Damped Reversible Anchor (`HANRA-v2`) and 4th-order Force-Gradient KM.

= Experimental Evaluation

All CPU benchmarks run in double-precision JAX (v0.12.1) with Phase-1 calibration separated from frozen Phase-2 execution. Diagnostics use a single custom rank-normalized split-chain $hat(R)$ and bulk-ESS implementation @vehtari2021rank with autocorrelation floor $tau >= 1$ (capping ESS at total draws) and scale-invariant frozen-chain detection (zero-range or non-finite chains receive ESS $= 0, hat(R) = infinity$); SWD uses 128 random projections (in $arcsinh$ coordinates on funnels). Because CPU runs emulate bfloat16 I/O around double-precision evaluations, we report both *uniform* gradient weights ($1.0 times$ force, $2.0 times$ probe/HVP) and *hardware-modeled* weights ($0.25 times$ bf16/probe, $1.0 times$ fp64/HVP), and directly verify native Tensor Core throughput on an NVIDIA L4 GPU in Section 3.2.

== Converged Comparison: Proposition 1 and Theorem 1 vs. 3-Tier Cascade

To compare the two standalone primitives cleanly on converged chains ($hat(R) <= 1.018$), we run a 4-way benchmark (3 seeds, 4 chains, 1,500 post-warmup steps, $n = 4$) on *Non-Centered Eight Schools (10D)*, *Correlated Student-$t$ (10D, $nu = 2.5$)*, and *Extreme-Stiffness Rotated Oscillator (12D, $kappa = 10^6$)* (three stiff modes with $lambda_(max) = 10^6$ and nine smooth modes with a quadratic shear, mixed by a dense orthogonal $R in O(12)$, so diagonal preconditioning fails and explicit leapfrog faces $h < 2 times 10^(-3)$). We compare Standard fp64 HMC, Pure bf16-Force HMC (Proposition 1), Always-KM (Theorem 1, $tau_1 = tau_2 = -1$), and the 3-Tier Spatial-JIT KM cascade (@tab:converged).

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
      [Eight Schools (10D)], [Standard fp64 HMC], [1.003], [3450.5 $plus.minus$ 356.9], [0.92], [*115.02* $plus.minus$ 11.90], [115.02 $plus.minus$ 11.90],
      [], [*Pure bf16-Force HMC (Prop 1)*], [1.004], [2940.1 $plus.minus$ 439.6], [0.85], [98.00 $plus.minus$ 14.65], [*392.02* $plus.minus$ 58.61],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.003], [2567.3 $plus.minus$ 456.5], [0.85], [56.20 $plus.minus$ 12.00], [199.24 $plus.minus$ 51.46],
      [], [Always-KM (Thm 1)], [1.006], [1126.7 $plus.minus$ 62.7], [0.62], [9.39 $plus.minus$ 0.52], [15.33 $plus.minus$ 0.85],
      table.hline(stroke: 0.4pt),
      [Student-$t$ (10D)], [Standard fp64 HMC], [1.007], [2888.5 $plus.minus$ 361.8], [0.83], [*96.28* $plus.minus$ 12.06], [96.28 $plus.minus$ 12.06],
      [], [*Pure bf16-Force HMC (Prop 1)*], [1.015], [2721.1 $plus.minus$ 583.6], [0.72], [90.70 $plus.minus$ 19.45], [*362.81* $plus.minus$ 77.81],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.008], [3005.5 $plus.minus$ 437.9], [0.73], [50.58 $plus.minus$ 2.34], [157.00 $plus.minus$ 17.04],
      [], [Always-KM (Thm 1)], [1.018], [710.1 $plus.minus$ 194.2], [0.64], [5.92 $plus.minus$ 1.62], [9.66 $plus.minus$ 2.64],
      table.hline(stroke: 0.4pt),
      [Oscillator (12D, $kappa=10^6$)], [Standard fp64 HMC ($h=0.0015$)], [3.867], [4.3 $plus.minus$ 0.0], [0.87], [0.14 $plus.minus$ 0.00], [0.14 $plus.minus$ 0.00],
      [], [Pure bf16-Force HMC], [3.875], [4.3 $plus.minus$ 0.1], [0.16], [0.14 $plus.minus$ 0.00], [0.58 $plus.minus$ 0.01],
      [], [3-Tier Spatial-JIT KM (ablation)], [1.004], [1857.3 $plus.minus$ 54.6], [0.84], [*15.48* $plus.minus$ 0.45], [*25.27* $plus.minus$ 0.74],
      [], [*Always-KM (Thm 1)*], [1.004], [1857.3 $plus.minus$ 54.6], [0.84], [*15.48* $plus.minus$ 0.45], [*25.27* $plus.minus$ 0.74],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Converged 4-way comparison (3-seed mean $plus.minus$ SD, 4 chains $times$ 1,500 post-warmup steps, $n = 4$). Unif. ESS/1kG bills $1.0 times$ per force and $2.0 times$ per probe or HVP; Mod. ESS/1kG bills $0.25 times$ per bf16 force/probe and $1.0 times$ per fp64 force/HVP.],
) <tab:converged>

@tab:converged separates both regimes cleanly. On Eight Schools and Student-$t$, Pure bf16-Force HMC retains $85\%$–$94\%$ of double-precision HMC's uniform-weight efficiency while achieving $3.41 times$–$3.77 times$ higher modeled ESS/1kG ($392.02$ and $362.81$); 3-Tier Spatial-JIT KM loses $1.74 times$–$2.31 times$ efficiency to Pure bf16-Force HMC because of probe and guard overhead. On the $kappa = 10^6$ oscillator, both leapfrog samplers stall ($hat(R) > 3.8$), whereas Always-KM converges cleanly ($hat(R) = 1.004$, $108 times$ uniform and $177 times$ modeled ESS/1kG over 4-step fp64 HMC) and reproduces 3-Tier KM-MP identically without guard logic.

== Native NVIDIA L4 GPU Verification of Proposition 1

To replace emulated bfloat16 costs with real Tensor Core measurements, we benchmark dense Bayesian logistic regression ($N = 65,536, d = 256, kappa approx 25$, frozen diagonal MAP-Hessian preconditioner) on an *NVIDIA L4* GPU (JAX 0.11.1, double precision enabled). All three kernels keep $(q, p)$ and endpoint MH checks in double precision (using shift-invariant $(U_0 - U') + (K_0 - K')$): Pure fp64 HMC, Prop 1 fp32-Force / fp64-State, and Prop 1 bf16-Force / fp64-State (native bfloat16 matmuls with fp32 accumulation).

In isolated batched force microbenchmarks, native bfloat16 forces run $8.43 times$ faster than double precision at $B = 16$ ($0.295$ vs. $2.488$ ms), $24.76 times$ faster at $B = 64$ ($0.397$ vs. $9.821$ ms; $1.70 times$ over fp32), and $38.24 times$ faster at $B = 256$ ($1.024$ vs. $39.144$ ms), confirming that our CPU $0.25 times$ ($4 times$) cost weight is conservative on Ada Lovelace hardware.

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
      [Pure fp64 HMC], [48.10 $plus.minus$ 0.57], [1.00$times$], [0.908], [0.9996], [25,600], [532.3 $plus.minus$ 6.4], [0.0122], [0.0120],
      [Prop 1 fp32-Force / fp64-State], [6.81 $plus.minus$ 0.06], [7.06$times$], [0.908], [0.9996], [25,600], [3756.9 $plus.minus$ 35.1], [0.0120], [0.0127],
      [*Prop 1 bf16-Force / fp64-State*], [*5.18* $plus.minus$ 0.05], [*9.29$times$*], [0.903], [0.9996], [25,600], [*4943.0* $plus.minus$ 44.4], [0.0118], [0.0136],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Native NVIDIA L4 GPU wall-clock benchmark of Proposition 1 on dense Bayesian logistic regression ($N = 65,536, d = 256, B = 64$ chains, 100 warmup + 400 sampling steps, $L = 8, h = 0.25$, 3-seed mean $plus.minus$ SD, warm-JIT). Max $|z|$ and Max SD Err are measured against the pooled Pure fp64 reference ($76,800$ draws).],
) <tab:colab-gpu-bf16>

End-to-end (@tab:colab-gpu-bf16), Prop 1 bf16-Force / fp64-State finishes in $5.18$ s versus $48.10$ s for Pure fp64 HMC ($9.29 times$ speedup; $1.32 times$ over fp32 forces at $6.81$ s), losing only $0.5$ percentage points in acceptance ($0.903$ vs. $0.908$) with zero measurable bias (Max $|z| = 0.0118$, Max SD Err $= 0.0136$, $hat(R) <= 0.9996$). The gap between $24.76 times$ raw force speedup and $9.29 times$ end-to-end speedup is Amdahl's law on the single exact fp64 endpoint potential check per trajectory ($approx 4.5$ ms vs. $approx 3.2$ ms for 8 bf16 forces), so longer trajectories ($L > 8$) capture even more Tensor Core throughput.

== Reference Comparison Against Window-Adapted NUTS and `posteriordb`

We compare fixed-length 3-Tier KM-MP and dynamic KM-ChEES-MultiSeg against BlackJAX window-adapted NUTS @cabezas2024blackjax @hoffman2014nouturn across 3 seeds, 4 chains, and 480 post-warmup draws from matched cold starts $Normal(0, 0.5^2 I)$ on Neal's Funnel, Stiff Quartic Funnel (12D), the 12D $kappa = 10^6$ oscillator (including dense-mass NUTS), and centered/non-centered Eight Schools from `posteriordb` @magnusson2025posteriordb (@fig:chees-multiseg, @tab:sota-pdb). Note that BlackJAX NUTS runs lockstep via `jax.vmap` whereas KM-MP runs per-chain via `jax.lax.map`. (A separate 64-chain exact-start check of KM-ChEES-MultiSeg on Stiff Quartic Funnel with active 3-tier transitions gave terminal max $|z| = 1.51$–$1.72$.)

#figure(
  image("../results/figures/fig5_chees_multiseg.svg", width: 95%),
  caption: [3-seed mean worst-coordinate Min-ESS across five synthetic and `posteriordb` targets (4 chains $times$ 480 draws).],
) <fig:chees-multiseg>

#figure(
  text(size: 6.4pt)[#include "../results/tables/table4_sota_posteriordb.typ"],
  caption: [Multi-seed reference comparison of fixed-length 3-Tier KM-MP, KM-ChEES-MultiSeg, and BlackJAX NUTS (3-seed means, 4 chains, 480 draws from $Normal(0, 0.5^2 I)$ starts, CPU JAX). Baseline KM-MP had 1 stuck chain on one seed of Stiff Quartic Funnel ($hat(R) = infinity$); KM-ChEES-MultiSeg had none. ESS/1kG uses the fused modeled $0.25 times$ bf16 convention for KM-MP and $1.0 times$ fp64 for NUTS.],
) <tab:sota-pdb>

Three takeaways emerge from @tab:sota-pdb and the compiled NUTS cross-check (@tab:colab-nuts):
- *Moderate targets and `posteriordb`:* KM-ChEES-MultiSeg lifts Min-ESS $2.13 times$–$6.38 times$ over fixed-length KM-MP. Under uniform $1.0 times$/$2.0 times$ cost weights, however, diagonal NUTS matches or beats KM-ChEES-MultiSeg on 4 of 5 targets and leads in CPU sampling ESS/s on all four moderate targets (with lower total wall time including XLA compilation: $21.03$–$29.09$ s vs. $40.31$–$56.78$ s). On centered Eight Schools, KM-ChEES-MultiSeg's lower mean RMS $z$ ($0.061$ vs. $0.090$) stems from one high-divergence NUTS seed (116 divergences); on the other two seeds, NUTS has higher Min-ESS.
- *Low-dimensional ($d = 12$) stiff oscillator:* Dense-mass NUTS learns the $12 times 12$ covariance and leads ($1190.0$ Min-ESS, $31.50$ ESS/1kG). Against diagonal-mass NUTS (which saturates the tree-depth cap at $1,017$ gradients/draw, $0.03$ ESS/1kG), KM-ChEES-MultiSeg achieves $843.5$ Min-ESS and $383.1 times$ higher ESS/1kG ($12.91$, $749.4$ vs. $9.6$ sampling ESS/s).
- *Compiled NUTS cross-check (`nutpie` 0.16.11 and `CmdStan` 2.40.0; @tab:colab-nuts):* On an uncontended 2-vCPU VM (BridgeStan-vs-JAX parity $<= 3.0 times 10^(-11)$), both compiled diagonal NUTS engines also saturate the tree-depth cap on the 12D oscillator ($0.113$ and $0.041$ ESS/1kG, $114 times$–$315 times$ below KM-ChEES-MultiSeg) and incur funnel divergences ($10.7$–$32.3$/run on centered Eight Schools).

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
      [12D Oscillator ($kappa=10^6$)], [`nutpie` 0.16.11], [39.1], [11.73], [0.0], [1.018], [271.1], [2,390,313], [0.113], [23.1],
      [12D Oscillator ($kappa=10^6$)], [`CmdStan` 2.40.0], [17.9], [13.66], [0.0], [1.052], [100.9], [2,444,535], [0.041], [7.4],
      [10D Neal's Funnel], [`nutpie` 0.16.11], [27.3], [0.23], [1.0], [1.156], [25.3], [72,051], [0.343], [109.6],
      [10D Neal's Funnel], [`CmdStan` 2.40.0], [14.4], [0.36], [4.3], [1.220], [24.0], [115,406], [0.358], [85.0],
      [Eight Schools (ctr)], [`nutpie` 0.16.11], [30.0], [0.19], [10.7], [1.063], [102.4], [26,255], [3.839], [526.2],
      [Eight Schools (ctr)], [`CmdStan` 2.40.0], [16.1], [0.30], [32.3], [1.048], [115.9], [43,906], [2.835], [392.0],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Uncontended 2-vCPU NUTS cross-check (3-seed means, 4 chains, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.0 times 10^(-11)$). Samp. (s) and ESS/s cover warmup plus sampling.],
) <tab:colab-nuts>

== High-Dimensional Locally Stiff Scale-Up ($d = 256$ to $300$)

To test scaling past $d = 12$ where dense-mass NUTS leads, we benchmark two targets (3 seeds, 4 chains, cold starts $q_0 ~ Normal(0, 0.5^2 I_d)$ before KM pre-relaxation, hand-set plans, native bfloat16 fast projections; @tab:high-d-stiff):
1. *Rotated Oscillator (256D):* rank-3 rotated stiff modes $kappa = (10^6, 2.5 times 10^5, 4 times 10^4)$ plus quadratic shears on coordinates $(0, 1)$ and $(2, 3)$ (400 draws; KM warmup uses 40 L-BFGS-B + 120 KM steps).
2. *Rotated Stiff Wall (300D):* $Normal(0, I_(300))$ interior with rank-3 rotated one-sided softplus walls ($kappa = (10^6, 3 times 10^5, 10^5), R = 0.8, beta = 100$; 600 draws; KM warmup uses 30 clipped-GD + 160 KM steps; 1D quadrature reference $EE[u] = (-0.3770, -0.3741, -0.3714)$).

#figure(
  text(size: 6.5pt)[#include "../results/tables/table5_high_d_stiff.typ"],
  caption: [High-dimensional ($d = 256, 300$) CPU wall-clock benchmark (3-seed means for multi-seed rows, 4 chains, cold starts before KM pre-relaxation). KM-MP reuses compiled XLA kernels across later seeds while NUTS recompiles per seed; Dense NUTS hit the 120 s end-to-end process timeout.],
) <tab:high-d-stiff>

- *256D Rotated Oscillator:* Dense-mass NUTS hits the 120 s single-seed process timeout (which includes startup and XLA compilation; linear scaling in $d$ is not established against dense NUTS). Diagonal NUTS reaches only $18.2$ Min-ESS ($hat(R) = 1.177$) and Pure bf16 HMC freezes ($4/4$ stuck chains), whereas 3-Tier KM-MP achieves $191.5$ Min-ESS ($hat(R) = 1.044$) at $782.5$ sample ESS/s ($359.1 times$ diagonal NUTS) and $22.2 times$ higher total ESS/s on matched cold-compile seed 0 ($25.98$ vs. $1.17$; $305.4 times$ across 3 seeds with XLA caching).
- *300D Rotated Stiff Wall:* 3-Tier KM-MP exercises all three tiers dynamically ($65\%$ T1 / $17\%$ T2 / $18\%$ T3), reaches $308.0$ Min-ESS ($hat(R) = 1.032$, max $|Delta EE[u_j]| = 0.045$), and delivers $10.4 times$ sample ESS/s ($1032.3$ vs. $99.3$) and $2.31 times$ cold-seed total ESS/s ($64.59$ vs. $27.98$) over diagonal NUTS (which achieves higher raw Min-ESS $408.1$ despite $50.0\%$ wall-boundary divergences). From cold starts, Pure bf16 HMC suffers $1.7/4$ stuck chains, but once pre-relaxed into the smooth interior by fp64 GD, it reaches $129.2$ Min-ESS and $3696.4$ sample ESS/s by MH-rejecting rare wall hits. On matched cold seeds, `jax.vmap` slightly edges per-chain `jax.lax.map` ($0.371$–$0.389$ s vs. $0.428$–$0.449$ s); GPU branching still requires chain-bucketing dispatch @dance2025efficiently.
- *State-dependent multiplicative stiffness (128D funnel):* As detailed in @app:hanra (@tab:mult-funnel-128d), isotropic KM freezes on a 128D multiplicative rotated funnel; opt-in `HANRA-v2` enables slow mixing on the smooth gate ($hat(R) = 1.65$–$2.13$) but still makes zero crossings on the sharp gate.

== 3-Tier Spatial-JIT Ablation Takeaway

@app:supp documents four supplementary studies of the 3-tier cascade: the 400-step six-target benchmark (@fig:efficiency, @tab:main-bench), the 3-tier vs. 2-tier proxy ablation (@fig:ablation, @tab:ablation), the exact-start stationarity boundary stress test (@fig:stress, @tab:stress), and the Neal's Funnel hyperparameter sensitivity grid (@fig:sensitivity). Together with @tab:converged, they yield a decisive ablation takeaway:
1. *Adding Tier 2 improves over 2-tier switching:* Routing $9\%$–$21\%$ of moderate-curvature steps to 3-step fp64 leapfrog instead of Krylov-Magnus lifts modeled ESS/1kG by $1.69 times$–$2.25 times$ over 2-Tier Curvature + Calibrated (@tab:ablation), and the exact reversible guard passes all four exact-start stationarity permutation tests ($p in [0.120, 0.705]$), whereas disabling reverse checks fails on both funnels ($p <= 0.015$, @tab:stress).
2. *Yet single-tier primitives dominate the 3-tier cascade in every regime:* On all five standard targets, Pure bf16-Force HMC beats 3-Tier KM-MP by $1.74 times$–$4.56 times$ in modeled ESS/1kG and $6 times$–$36 times$ in CPU ESS/s (@tab:main-bench), and the sensitivity grid confirms that efficiency rises monotonically as $tau_1$ increases and switching turns off (@fig:sensitivity). On the $kappa = 10^6$ oscillator, Always-KM matches 3-Tier KM-MP identically ($266.6$ Min-ESS, $28.05 times$ higher ESS/1kG and $8.2 times$ faster CPU wall time than trajectory-matched $n = 533$ fp64 HMC), with $m = 6$ Lanczos capturing the 3D stiff subspace to $0.0002 degree$.

= Discussion and Limitations

Our theoretical and empirical results support deploying the two primitives *standalone* rather than behind a hard-partition 3-tier cascade:
- *Mixed-Precision Canonical Shears (Proposition 1)* preserve exact-arithmetic invariance, retain $85\%$–$94\%$ of fp64 uniform-weight efficiency on converged CPU targets, achieve a $9.29 times$ end-to-end speedup ($24.76 times$ raw force) on an NVIDIA L4 GPU at Max $|z| = 0.0118$, and beat the 3-tier cascade on every non-stiff target.
- *Anchored Matrix-Free Shifted Krylov-Magnus (Theorem 1)* eliminates the explicit leapfrog stability ceiling on fixed-subspace stiffness in $d = 12$–$300$ with zero Lanczos truncation bias ($28.05 times$ over trajectory-matched fp64 HMC on the 12D oscillator; $359 times$ sample ESS/s over diagonal NUTS at $d = 256$), matching the 3-tier cascade without guard overhead.

By contrast, hard-partition 3-tier switching incurs probe overhead on smooth targets and $15\%$–$31\%$ reverse-membership bounces near tier boundaries. Future multiscale samplers blending low-precision leapfrog with exponential integrators should instead use *soft stochastic tier selection* via GIST @bou-rabee2026gist or smooth single-tier variable-step / exponential-force integrators.

*Limitations.* (1) On low-stiffness CPU targets, 400-step chains are unconverged, modeled ESS/1kG gains vanish under uniform fp64 weights or endpoint caching, and KM-ChEES-MultiSeg trails vmapped diagonal NUTS in CPU sampling ESS/s; GPU speedups for adaptive switching still require chain-bucketing dispatch. (2) All stiff-target runs use hand-set plans and exact-draw starts or KM-only pre-relaxation rather than automated Phase-1 calibration, and `nutpie` low-rank adaptation, Exponential HMC, and public WALNUTS were not run. (3) Proposition 1, Lemma 1, and Theorem 1 hold in exact arithmetic and establish stationarity rather than ergodicity (floating-point boundary flips lack a formal bias bound, and bounces can impede tier crossing). (4) On multiplicative rotated funnels, `HANRA-v2` costs $3 times$ Lanczos passes per step, mixes slowly on smooth gates, and fails to cross sharp gates; multimodal targets require multi-chain initialization or tempering.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#pagebreak(weak: true)
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs <app:proofs>

== Proof of Proposition 1 (Quantized-Force Shears)
#proof[
  Write one substep as $Phi_h = K_(h/2) compose D_h compose K_(h/2)$, where $K_t(q, p) = (q, p - t g(q))$ and $D_h(q, p) = (q + h s^2 dot.o p, p)$. In exact real arithmetic, $K_t$ translates $p$ by a function of $q$ alone, so $(K_t)^(-1) = K_(-t)$ and $K_t$ preserves Lebesgue measure by Fubini's theorem without requiring differentiability of $g$. Similarly, $D_h$ preserves Lebesgue measure with $(D_h)^(-1) = D_(-h)$. For momentum reversal, $F compose K_t compose F = K_(-t) = K_t^(-1)$ and $F compose D_h compose F = D_(-h) = D_h^(-1)$. Because $Phi_h$ is palindromic, $F compose Phi_h compose F = Phi_h^(-1)$, and induction over $n_(op("fast"))$ substeps gives $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$ and Lebesgue measure preservation. For $g_(op("bf16"))$ in @eq:bf16-oracle, $g_(op("bf16"))$ is locally constant inside open bfloat16 rounding cells (classical derivative $0$), and measure-preserving substeps pull back measure-zero cell boundaries to measure-zero sets, yielding $det nabla Phi_(op("fast"))(z) = 1$ Lebesgue-a.e.
]

== Proof of Lemma 1 (Recursive Nested Closure)
#proof[
  Let $z in cal(F)_k$ and $w = F(Phi_k(z))$. Since $Phi_k$ is $F$-reversible ($F compose Phi_k compose F = Phi_k^(-1)$),
  $ Phi_k(w) = Phi_k(F(Phi_k(z))) = F(Phi_k^(-1)(Phi_k(z))) = F(z). $
  By flip-symmetry @eq:guard-sym of $A_k$, $A_k(w, Phi_k(w)) = A_k(F(Phi_k(z)), F(z)) = A_k(z, Phi_k(z)) = 1$. For $k = 1$, there are no lower tiers, so $w in cal(F)_1$ immediately. For $k >= 2$, $w in cal(F)_k$ holds iff $A_k(w, Phi_k(w)) = 1$ and $w in.not union.big_(j < k) cal(F)_j$; since the first condition holds automatically, checking $w in.not union.big_(j < k) cal(F)_j$ is necessary and sufficient.
]

== Proof of Theorem 1 (Skew-Detailed Balance, Stationarity, and Zero Truncation Bias)
#proof[
  *Zero Lanczos truncation bias.* In @eq:km-split, the identical active operator $tilde(A)_m^+(a)$ (masked to $0$ outside $I_+$) and linear shift $tilde(g)_(parallel)$ are added to $tilde(H)_0$ and subtracted from $tilde(R)$, so $tilde(H)_0 + tilde(R) equiv tilde(H)$ identically for any $m >= 1$ and any lucky breakdown rank $r <= m$.

  *Fiberwise volume preservation and $F$-reversibility at fixed $a$.* At fixed $a$, $W_m, Omega, I_+, hat(g)$ are constant. Because $U$ is finite and $C^1$, each residual kick translates $tilde(p)$ by a function of $tilde(q)$ alone (measure-preserving by Fubini's theorem, $F$-reversible). On orthonormal rows $j in I_+$, $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ applies $2 times 2$ symplectic rotations with determinant $cos^2(omega_j h) + sin^2(omega_j h) = 1$ plus unit-Jacobian free drift on the complement, reversed identically by flipping $tilde(p)$. Because the whitened map is canonical ($det(s^(-1)) det(s) = 1$), the palindromic Strang composition preserves Lebesgue measure on $RR^(2 d)$ at fixed $a$ and satisfies $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$.

  *Detailed balance of $B$, skew-detailed balance of $F B$, and stationarity of $O F B$.* On $cal(F)_1$, Lemma 1 gives $w = T_1(z) in cal(F)_1$, yielding symmetric accepted flux $ind[z in cal(F)_1] ind[w in cal(F)_1] min(pi(z), pi(w)) delta_(T_1(z))(d w) d z$. On $cal(F)_2$, Lemma 1 gives $A_2(w, Phi_2(w)) = 1$, so multiplying by $ind[w in.not cal(F)_1]$ yields symmetric accepted flux on $cal(F)_2$. On $cal(S)$, augmenting $z$ with $a ~ r(a | z)$ and applying the measurable fiberwise involution $Psi(z, a) = (T_a(z), a)$ (preserving $d z d a$ by Fubini's theorem) with @eq:stiff-mh gives the symmetric extended flux
  $ ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)) delta_(T_a(z))(d w) d z d a. $
  Integrating over $a$ yields a symmetric marginal kernel $B$ with zero cross-tier flux, satisfying ordinary detailed balance for $pi(z)$. Applying $F$ after $B$ (@horowitz1991generalized) yields the skew-reversible $pi$-preserving kernel $K_(op("MH")) = F B$. Composing with exact $pi$-preserving OU refreshment $O$ yields a stationary kernel $O K_(op("MH"))$ preserving $pi(z)$.
]

= IEEE-754 Hardening and Finite-Precision Edge Cases <app:ieee754>

#remark(title: "Numerical Implementation and IEEE-754 Hardening")[
  Translating Proposition 1, Lemma 1, and Theorem 1 to IEEE-754 floating point exposes three edge cases:
  1. *Near-mode / saddle $e_0$ fallback in $sigma_(op("curv"))(q)$:* When $norm(tilde(g)(q))_2^2 <= 10^(-24)$, $u(q)$ collapses toward $0$, blinding @eq:curv-proxy. Substituting deterministic $u(q) = e_0$ preserves $F$-invariance and recovers stiff curvature along $e_0$ (e.g., $sigma_(op("curv"))(0) approx 1000$ on $1000 q_0^2 + q_1^2$).
  2. *Strict Tier-1 and full Tier-2 reverse checks:* Because IEEE-754 drift rounding across a bfloat16 cell boundary can flip $A_k$, enabling an explicit Tier-1 reverse check and full Tier-2 membership check ($w_2 in.not cal(F)_1$ and $A_2(w_2, Phi_2(w_2)) = 1$) rejects finite-precision boundary escalations cleanly.
  3. *Direct bit-level double-to-bfloat16 round-to-nearest-even:* Casting fp64 $arrow.r$ fp32 $arrow.r$ bf16 suffers double rounding on midpoints such as $x = 1 + 2^(-7) + 2^(-8) - 2^(-25)$, overshooting to $1 + 2^(-6)$ instead of $1 + 2^(-7)$. Operating directly on the 64-bit significand guarantees single-step round-to-nearest-even across normal, subnormal, infinity, and quiet-NaN ranges.
] <rem:ieee754-hardening>

*Explicit CPU boundary witness and regression checks.* For $U(q) = q^2 / 2, s = 1, h_(op("fast")) = 0.1, n_(op("fast")) = 1, tau_1 = 100, Delta H_1 = 0.06$, the near-boundary state $q = 1 + 2^(-8) + 2^(-24), p = -80$ yields forward energy change $+0.048742$ (admitted) but reverse trial $-0.079992$ (excluded), with round-trip errors $2.22 times 10^(-16)$ in $q$ and $3.91 times 10^(-4)$ in $p$ ($0 / 2,000$ disagreements occurred on standard-normal draws, which hit a boundary with probability $approx 10^(-13)$). In dense augmented matrix-exponential regression tests, one step of $Phi_(op("KM"))$ matches within $1.11 times 10^(-16)$ (flip round-trip $<= 1.11 times 10^(-16)$) across breakdown, indefinite Hessians, zero-gradient anchors, and $lambda = 10^(-6)$, and within $1.46 times 10^(-11)$ (round-trip $8.97 times 10^(-11)$) on a $10^(10)$-eigenvalue capped test.

= Opt-In Tier-3 `HANRA-v2` and 128D Multiplicative Funnel <app:hanra>

On multiplicative rotated funnels $U(z, x) = 1/2 z^2 / sigma_z^2 + 1/2 norm(x)_2^2 + 1/2 sum_(j=1)^r tau_j(z) (v_j^top x)^2 - 1/2 sum_(j=1)^r log(1 + tau_j(z))$, an isotropic anchor perturbs $V a_x$ by $O(sigma_a sqrt(r)) >> tau(z)^(-1/2)$, triggering $O(tau'(a_z) sigma_a^2)$ cross-derivative blowup. Opt-in *HANRA-v2* replaces the isotropic anchor with: (1) deterministic orthogonal-restart $k$-step CGS-Lanczos at $q$ and $q'$; (2) an anisotropic Gaussian anchor $r(a | q, p) = Normal(mu(q, p), s Lambda(q)^(-1) s)$ with $Lambda(q) = sigma_a^(-2) I_d + 0.25 W_k(q)^top diag(omega^2) W_k(q)$ ($O(k d)$ sampling, closed-form $log det Lambda(q)$); (3) bounded Newton centering along stiff modes with quadratic velocity damping $(1 + (c_a omega_j)^2)^(-1)$; and (4) optional 4th-order Chin/Omelyan Force-Gradient KM (FG-KM; flip round-trip $7.44 times 10^(-15)$ in $d = 16$ checks).

By Theorem 1, `HANRA-v2` preserves skew-detailed balance for any positive measurable $r(a | q, p)$, at $3 times$ Lanczos cost per Tier-3 step. Freezing $A_m^+(a)$ at $a_z$ still leaves residual curvature $(tau(z) - tau(a_z)) V^top V$ (informally suggesting $h_(op("KM")) lt.tilde O(kappa^(-1/3))$, though linear Strang stability can exceed $h^2 |delta| = 4$ away from $omega h approx k pi$ resonances). On a 128D gated multiplicative rotated funnel ($kappa = (10^5, 3 times 10^4, 10^4)$, 4 chains $times$ 600 draws from exact starts, 1 seed; @tab:mult-funnel-128d), isotropic KM freezes on the smooth gate ($0$ crossings), while `HANRA-v2` and `FG-KM + HANRA-v2` achieve $14$–$17$ crossings across 3 of 4 chains but still mix slowly ($hat(R) = 1.65$–$2.13$, Min-ESS $5.2$–$6.5$). On the sharp gate ($beta = 20$), NUTS misses the throat completely ($0$ crossings) and all KM variants also make $0$ crossings.

#figure(
  text(size: 6.5pt)[#include "../results/tables/table6_mult_funnel_128d.typ"],
  caption: [128D gated multiplicative rotated funnel ($kappa = (10^5, 3 times 10^4, 10^4)$, 4 chains $times$ 600 draws from exact starts, 1 seed). KM starts at exact draws without warmup; NUTS runs 300 warmup steps.],
) <tab:mult-funnel-128d>

= Supplementary Benchmarks, Ablations, and Sensitivity Grid <app:supp>

== Unconverged 400-Step Multi-Seed Benchmark and Attribution Controls

We evaluate six targets (10D Neal's Funnel, 12D Stiff Quartic Funnel, 10D Rosenbrock, 10D non-centered Eight Schools, 100D ill-conditioned Gaussian $kappa = 10^4$, and 12D $kappa = 10^6$ rotated oscillator) across 3 seeds, 4 chains, and 400 macro-steps ($rho = 0.75, Delta H_1 = Delta H_2 = 0.9$, $m = 6$ for $d <= 20$ and $m = 10$ for $d = 100$; oscillator uses exact starts, oracle preconditioner, and hand-set $tau_1 = 50, tau_2 = 200, h_(op("stiff")) = 0.20, sigma_a = 1.5$). Four samplers are compared: 3-Tier KM-MP, Standard fp64 HMC (5 gradients/step without endpoint caching), a custom 2-Level Reversible Leapfrog baseline, and Pure bf16-Force HMC (@fig:efficiency, @tab:main-bench).

#figure(
  image("../results/figures/fig1_efficiency.svg", width: 98%),
  caption: [Modeled ESS/1kG across all six targets (400 macro-steps, 3-seed mean $plus.minus$ SD, log scale). Chains on the first five targets have not converged ($hat(R) = 1.23$–$2.5$).],
) <fig:efficiency>

#figure(
  text(size: 6.9pt)[#include "../results/tables/table1_main_bench.typ"],
  caption: [400-step multi-seed benchmark across six targets (3-seed mean $plus.minus$ SD, 4 chains; unfused `vmap` logical counts, modeled $0.25 times$ bf16/probe cost).],
) <tab:main-bench>

On the five standard targets, 400 steps are unconverged ($hat(R) = 1.23$–$2.5$), raw Min-ESS of 3-Tier KM-MP trails fp64 HMC on 3 of 5 targets, uniform fp64 weights reverse modeled gains ($0.69$ vs. $2.30$ on Neal's Funnel; $51.76$ vs. $101.65$ on Eight Schools), and Pure bf16-Force HMC beats 3-Tier KM-MP by $1.74 times$–$4.56 times$ in modeled ESS/1kG and $6 times$–$36 times$ in CPU ESS/s. On the $kappa = 10^6$ oscillator, 3-Tier KM-MP retains $14.12 times$–$15.93 times$ gains under stricter HVP/probe weights, Always-KM reproduces it identically ($266.6$ Min-ESS, $13.33$ ESS/1kG), $m = 6$ Lanczos captures the 3D stiff subspace to $0.0002 degree$ (Ritz residual $6.17 times 10^(-15)$), and trajectory-matched fp64 HMC ($n = 533$ at $h = 0.0015$) gets $0.4752$ ESS/1kG ($28.05 times$ lower) in $266.8$ ms ($8.2 times$ slower than KM-MP's $32.5$ ms).

== Methodological Ablation: 3-Tier Cascade vs. 2-Tier Variants

@fig:ablation and @tab:ablation compare 2-Tier Grad-Norm + Fixed, 2-Tier Curvature + Calibrated, and 3-Tier Cascade across the five standard targets. Switching from gradient-norm to Rayleigh curvature + calibrated anchor cuts bounces on 4 of 5 targets, and adding Tier-2 double-precision mid leapfrog lifts modeled ESS/1kG a further $1.69 times$–$2.25 times$ on funnels, Eight Schools, and 100D Gaussian ($1.06 times$ on Rosenbrock).

#figure(
  image("../results/figures/fig4_proxy_ablation.svg", width: 98%),
  caption: [Three-way ablation across five standard targets (3-seed mean): Tier-3 dispatch fraction (left) and relative modeled ESS/1kG vs. 2-Tier Curvature + Calibrated (right).],
) <fig:ablation>

#figure(
  text(size: 7.4pt)[#include "../results/tables/table3_proxy_ablation.typ"],
  caption: [Three-way ablation comparing 2-Tier Grad-Norm + Fixed, 2-Tier Curvature + Calibrated, and 3-Tier Cascade (3-seed mean $plus.minus$ SD, 400 macro-steps).],
) <tab:ablation>

== Exact-Start Stationarity Boundary Stress Test

We initialize $128$ chains from exact draws of four targets and run $40$ macro-steps at $(tau_1, tau_2) = (q_(0.50), q_(0.80))$ ($17\%$–$30\%$ per-step tier transitions on the three multiscale targets; $(50, 200)$ on the oscillator), testing terminal draws via a 199-replicate signed unbiased energy-distance permutation test against a broken-guard control (reverse checks disabled; @fig:stress, @tab:stress). The reversible cascade passes all four targets ($p in [0.120, 0.705]$), whereas the broken-guard control fails on Neal's Funnel ($p = 0.015$) and Stiff Quartic Funnel ($p <= 0.005$; Rosenbrock gives $p = 0.195$).

#figure(
  image("../results/figures/fig2_boundary_stress.svg", width: 96%),
  caption: [Exact-start stationarity stress test ($128$ chains, $40$ steps). Exact reversible guards pass all four targets ($p in [0.120, 0.705]$); disabling reverse checks fails on both funnels.],
) <fig:stress>

#figure(
  text(size: 7.0pt)[#include "../results/tables/table2_stress_test.typ"],
  caption: [Exact-start stationarity stress test metrics ($128$ chains, $40$ steps; FAIL assigned from 199-replicate signed permutation $p <= 0.05$).],
) <tab:stress>

== Hyperparameter Sensitivity Grid

@fig:sensitivity varies $tau_1 in {q_(0.20), q_(0.50), q_(0.80), q_(0.95)}$ and uncalibrated $sigma_a$ multipliers ${0.5 times, 1.0 times, 2.0 times}$ on Neal's Funnel (3 paired seeds). Modeled ESS/1kG rises monotonically with $tau_1$ ($1.05 -> 1.96$ at $1.0 times$ anchor width) while boundary bounces peak at $30.6\%$ ($q_(0.80)$) and drop to $9.6\%$ ($q_(0.95)$), confirming that the 3-tier cascade performs best when switching triggers least.

#figure(
  image("../results/figures/fig3_sensitivity_plateau.svg", width: 92%),
  caption: [Sensitivity of modeled ESS/1kG to $tau_1$ quantile and $sigma_a$ multiplier on Neal's Funnel (3 paired seeds; point size indicates Tier-1 fraction).],
) <fig:sensitivity>
