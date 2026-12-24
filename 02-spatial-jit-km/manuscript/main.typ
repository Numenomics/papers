#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
  subtitle: "Target invariance in exact arithmetic and the cost of switching integrators",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Can Hamiltonian Monte Carlo (HMC) use a quantized force without changing its target? A momentum kick translates each momentum fiber, so any finite measurable force that depends only on position preserves volume. We keep the state and Metropolis energies in double precision. On an NVIDIA L4, replacing fp64 forces with bfloat16 matrix products reduced warmup and sampling time from 48.10 to 5.18 seconds ($9.29 times$) for dense logistic regression ($N = 65,536, d = 256$).

    For stiff problems we draw an auxiliary anchor, build a Lanczos basis from Hessian-vector products and integrate the projected oscillators analytically. With a correction for the reverse anchor density, the Metropolis kernel preserves the target for any retained rank in exact arithmetic. On a 12D oscillator with a fixed stiff subspace ($kappa = 10^6$), this method yielded $28.05 times$ as many effective samples per modeled gradient equivalent as fp64 leapfrog at comparable trajectory length. A three-tier rule chose the oscillator integrator on every step of that experiment. On five other targets, the cost of checking when to switch outweighed the gains over bfloat16-force leapfrog. We give a floating-point counterexample to automatic reverse admission and test explicit reverse checks.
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
#set figure(placement: auto)

= Introduction

In Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc and NUTS @hoffman2014nouturn, a single stiff direction can dictate the step size for every coordinate. For a harmonic mode of squared frequency $lambda_(max)$, velocity Verlet requires $h < 2 / sqrt(lambda_(max))$ for linear stability. In Neal's funnel @neal2003slice, centered Eight Schools @rubin1981estimation, Rosenbrock ridges @pagani2022ndim and differential-equation inverse problems @carpenter2018predator @kidger2022neural @magnusson2025posteriordb, curvature can also vary with position.

WALNUTS @bou-rabee2026walnuts, locally adaptive HMC @tran2026locally, GIST @bou-rabee2026gist @bou-rabee2024localgist and delayed rejection @modi2024delayed @turok2024sampling provide ways to adapt a leapfrog trajectory. Traversing a fixed time interval with a stiff harmonic mode still takes order $sqrt(lambda_(max))$ stable explicit steps. Exponential integrators @hochbruck2010exponential @blanes2009magnus can treat a linear part analytically. Exponential HMC @chao2015exponential uses a global Gaussian approximation. Dense Riemannian metrics @girolami2011riemann and SoftAbs @betancourt2013general can require $O(d^3)$ work per step (@tab:positioning).

The cost of each force evaluation also matters on accelerators @sountsov2024running @hoffman2021chees. Finite-precision analyses address bias in Metropolis calculations @solinas2026neural. Here we separate the precision of the force from that of the state. Proposition 1 permits a discontinuous force in an otherwise real-arithmetic leapfrog map. Theorem 1 treats the stiff modes by holding a random local quadratic approximation fixed during a proposal. Both constructions use the original potential in the acceptance probability.

We call the state-dependent choice between bfloat16-force leapfrog, fp64 leapfrog and Krylov-Magnus (KM) integration the Spatial-JIT cascade, or 3-Tier KM-MP. Lemma 1 identifies which reverse checks the endpoint guards imply. We compare the cascade with each method alone to measure the cost of that choice.


#figure(
  text(size: 7.2pt)[
    #table(
      columns: 6,
      align: (left, left, left, left, left, left),
      stroke: none,
      inset: (x: 3.5pt, y: 2.8pt),
      table.hline(stroke: 1.0pt),
      table.header([*Method*], [*Adaptation*], [*Integrator*], [*Reversibility*], [*Ref. Precision*], [*Stiffness Cost*]),
      table.hline(stroke: 0.6pt),
      [WALNUTS @bou-rabee2026walnuts], [Dyadic micro-step $epsilon_i$], [Leapfrog only], [Backward check], [Homog. fp64], [$O(sqrt(lambda_(max)))$ sub-steps],
      [DR-HMC @modi2024delayed], [Rejection fallback], [Leapfrog only], [Delayed-rejection MH], [Homog. fp64], [Coarse + fine leapfrog],
      [Exp-HMC @chao2015exponential], [Static global split], [Global exponential], [Symmetric splitting], [Homog. fp64], [$O(d^3)$ one-time cov.],
      [RMHMC @girolami2011riemann], [Local metric $G(q)$], [Implicit leapfrog], [Fixed-point solves], [Homog. fp64], [$O(d^3)$ per step],
      [3-Tier KM-MP], [Endpoint guards], [bf16 LF, fp64 LF, KM], [Tier membership], [bf16 / fp64], [$m$ HVPs + $n_(op("stiff")) + 2$ grads],
      table.hline(stroke: 1.0pt),
    )
  ],
  caption: [Integration and reversal rules. The KM count includes the anchor gradient and residual forces, excluding guards. The two-level control in the experiments uses a reversible energy guard. WALNUTS and DR-HMC appear here for context only.],
) <tab:positioning>

= Mathematical Formulation

We target a continuous potential $U : RR^d -> RR$ with canonical density $pi(z) prop exp(-H(z))$ on phase space $z = (q, p) in RR^(2 d)$, frozen diagonal mass matrix $M = diag(m_1, dots, m_d)$ ($s = M^(-1/2)$), and
$ H(q, p) = U(q) + 1/2 norm(s dot.o p)_2^2. $ <eq:hamiltonian>
We assume a normalizable target and positive masses. In the proofs we evaluate $H$ exactly. The implementation uses double precision ($H_(op("fp64"))$) for endpoint Metropolis-Hastings (MH) checks. The momentum-flip involution $F(q, p) = (q, -p)$ satisfies $F compose F = op("id")$, $|det nabla F| = 1$, and $H(F(z)) = H(z)$. We fix the mass, step sizes and thresholds before sampling.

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

With the endpoint correction based on $H$, quantization can change acceptance and autocorrelation while leaving the invariant law unchanged in exact arithmetic @rasmussen2003gaussian. The proof in @app:proofs uses translations, so it does not require a smooth surrogate potential. Rounding the state can still change a guard decision (@app:ieee754).

== Curvature guards and reverse admission

A gradient-norm stiffness proxy $sigma_(op("grad"))(q) = norm(s dot.o g_(op("bf16"))(q))_2$ mistakes steep linear slopes for high curvature. We instead use a position-only directional Rayleigh-quotient proxy computed by forward-mode automatic differentiation. Here $cal(J)$ denotes the program’s Jacobian-vector product (JVP) using JAX tangent rules for casts. The classical derivative of the quantized function would vanish inside each rounding cell.
$ sigma_(op("curv"))(q) := |u(q)^top (s dot.o cal(J)_(g_(op("bf16")))(q)[s dot.o u(q)])|, $ <eq:curv-proxy>
Here $tilde(g)(q) = s dot.o g_(op("bf16"))(q)$ and $u(q) = tilde(g)(q) / sqrt(norm(tilde(g)(q))_2^2 + 10^(-12))$ (setting $sigma_(op("curv"))(q) = infinity$ on non-finite output, with a near-mode $e_0$ fallback in @app:ieee754). Although @eq:curv-proxy can underestimate $lambda_(max)$ when $nabla U(q)$ is orthogonal to a stiff subspace or on indefinite Hessians, a deterministic position-only probe still gives a flip-invariant guard.

To separate bfloat16 rounding failures from extreme stiffness, we define two flip-symmetric endpoint predicates $A_1, A_2$:
$ A_k(z, z') := ind[op("finite")(z, z') and max(sigma_(op("curv"))(q), sigma_(op("curv"))(q')) <= tau_k and |H_(op("fp64"))(z') - H_(op("fp64"))(z)| <= Delta H_k], quad k in {1, 2}, $ <eq:guard>
which satisfy
$ A_k(z, z') = A_k(F(z'), F(z)) quad forall z, z' in RR^(2 d), quad k in {1, 2}. $ <eq:guard-sym>
With Tier-1 bfloat16 leapfrog $Phi_1 = Phi_(op("fast"))$ and Tier-2 double-precision leapfrog $Phi_2 = Phi_(op("mid"))$, we partition phase space disjointly as $RR^(2 d) = cal(F)_1 union.sq cal(F)_2 union.sq cal(S)$:
$ cal(F)_1 := {z : A_1(z, Phi_1(z)) = 1}, quad cal(F)_2 := {z in cal(F)_1^c : A_2(z, Phi_2(z)) = 1}, quad cal(S) := (cal(F)_1 union cal(F)_2)^c. $ <eq:partition>

#lemma(title: "Closure under reverse admission")[
  Let $Phi_1, dots, Phi_(K-1)$ be Lebesgue measure-preserving, $F$-reversible maps with flip-symmetric predicates $A_1, dots, A_(K-1)$ (arbitrary thresholds $(tau_k, Delta H_k)$), and set $cal(F)_k := {z in.not union.big_(j < k) cal(F)_j : A_k(z, Phi_k(z)) = 1}$. In exact arithmetic, for every $z in cal(F)_k$, the reversed image $w = F(Phi_k(z))$ satisfies $A_k(w, Phi_k(w)) = 1$. Thus:
  1. $cal(F)_1$ is closed under $F compose Phi_1$ ($w in cal(F)_1$ without reverse checks).
  2. For $k >= 2$, verifying $w in cal(F)_k$ reduces to checking only $w in.not union.big_(j < k) cal(F)_j$.
] <thm:closure>

In exact arithmetic, Lemma 1 implies that Tier 1 needs no reverse evaluation. Tier 2 need only exclude $w in cal(F)_1$, which follows immediately if $sigma_(op("curv"))(q') > tau_1$. Similarly, if the starting curvature exceeds both thresholds, the sampler can skip both leapfrog proposals. Only failed forward admission selects the next tier. A reverse mismatch rejects the proposal.

== Anchored Matrix-Free Shifted Krylov-Magnus HMC

A quadratic model built at the starting position can change when the trajectory runs backward. We instead draw an auxiliary anchor $a in RR^d$ and hold it fixed for the entire segment, following involutive MCMC @tierney1998note @neklyudov2020involutive @cusumanotowner2020automating. The name Krylov-Magnus refers to this single frozen operator @magnus1954exponential @blanes2009magnus. We use no higher Magnus commutators.

1. *Midpoint anchor.* Draw $a ~ r(a | q, p) = Normal(a | mu_a(q, p), sigma_a^2 M^(-1))$, where
$ mu_a(q, p) = q + c_a (s^2 dot.o p) / sqrt(1 + norm(s dot.o p)_2^2 / R^2), quad R = 3 sqrt(d), quad c_a = 1/2 n_(op("stiff")) h_(op("stiff")). $ <eq:anchor-mean>
Because the displacement is odd in $p$, $mu_a(q, p)$ and $mu_a(q', -p')$ aim toward a shared midpoint region while exactness relies only on $log r(a | q', -p') - log r(a | q, p)$. When calibration is enabled, the pilot selects $sigma_a$ from ${0.75, 1.0, 1.5, 2.25} times max(n_(op("stiff")) h_(op("stiff")), 0.75)$ on 16 high-curvature pilot states.

2. *Lanczos projection.* In whitened shifted coordinates $tilde(q) = s^(-1) dot.o (q - a), tilde(p) = s dot.o p$, let $tilde(g)_0 = s dot.o nabla U(a)$ and seed $v_1(a) = tilde(g)_0 / norm(tilde(g)_0)_2$ (fallback $e_0$ if $norm(tilde(g)_0)_2 <= 10^(-12)$). Run $m$ Lanczos steps with one pass of classical Gram-Schmidt (CGS) reorthogonalization @lanczos1950iteration using Hessian-vector products (HVPs) on $tilde(H)(a) v = s dot.o (nabla^2 U_(op("fp64"))(a)(s dot.o v))$. Pad with zeros after breakdown ($beta_r <= 10^(-10)$). Assembly requires $m$ HVPs, $O(m^2 d)$ orthogonalization, and an $O(m^3)$ eigensolve of the tridiagonal matrix $T_m = U_m diag(lambda_1, dots, lambda_m) U_m^top$. Capping $lambda_j <= 10^8$, setting $omega_j = sqrt(max(lambda_j, 0))$, and defining $I_+ := {j : omega_j > 10^(-3)}$, we form
$ tilde(A)_m^+(a) := sum_(j in I_+) omega_j^2 w_j w_j^top = W_m^top diag(omega_j^2 ind[j in I_+]) W_m, quad W_m := U_m^top Q_m. $ <eq:lanczos-op>
Here $w_j^top$ is row $j$ of $W_m$. Only the active rows need to be orthonormal. We choose eigenvectors deterministically at repeated eigenvalues. The modal flow costs $O(m d)$ once the basis is available.

3. *Shifted oscillators.* Project $tilde(g)_0$ onto $I_+$ ($hat(g)_j = (W_m tilde(g)_0)_j ind[j in I_+]$, $d_j = hat(g)_j / omega_j^2$ on $I_+$, $tilde(g)_(parallel) = W_m^top hat(g)$) and split $tilde(H)$ algebraically using the identical operator @eq:lanczos-op:
$ tilde(H)_0(tilde(q), tilde(p); a) &= 1/2 norm(tilde(p))_2^2 + 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) + tilde(g)_(parallel)^top tilde(q), \
  tilde(R)(tilde(q); a) &= U_(op("fp64"))(a + s dot.o tilde(q)) - 1/2 tilde(q)^top tilde(A)_m^+ tilde(q) - tilde(g)_(parallel)^top tilde(q), \
  tilde(H)(tilde(q), tilde(p)) &= tilde(H)_0(tilde(q), tilde(p); a) + tilde(R)(tilde(q); a). $ <eq:km-split>
Write $c_(q,j) = w_j^top tilde(q)$ and $c_(p,j) = w_j^top tilde(p)$. A Strang step @strang1968construction @hairer2006geometric starts and ends with a momentum increment $-h_(op("stiff")) nabla_(tilde(q)) tilde(R) / 2$. Between kicks, the pair $(omega_j (c_(q,j) + d_j), c_(p,j))$ rotates clockwise by $omega_j h_(op("stiff"))$ for each $j in I_+$. The complement drifts freely. Repeating this step $n_(op("stiff"))$ times defines $Phi_(op("KM"))(dot ; a)$. We compare the step with a dense augmented matrix exponential in @app:ieee754.

#theorem(title: "Stationarity of the anchored and guarded kernels")[
  Assume $U$ is finite and $C^1$ on $RR^d$ (with HVP existing everywhere) and $a |-> (W_m(a), Omega(a), I_+(a), hat(g)(a))$ is deterministic and measurable with orthonormal active rows. In exact arithmetic, for every frozen $a in RR^d$, $Phi_(op("KM"))(dot ; a)$ satisfies $tilde(H)_0 + tilde(R) equiv tilde(H)$ (zero Lanczos truncation bias), preserves $2 d$-dimensional Lebesgue measure fiberwise, and satisfies $F compose Phi_(op("KM"))(dot ; a) compose F = Phi_(op("KM"))(dot ; a)^(-1)$. Let $B$ propose $T(z) = F(Phi_k(z))$ on $cal(F)_k$ ($k in {1, 2}$), accepting with probability $ind[T(z) in cal(F)_k] min(1, exp(H(z) - H(T(z))))$. On $cal(S)$ draw $a ~ r(dot | z)$ and propose $T_a(z) = F(Phi_(op("KM"))(z; a))$ with acceptance probability
  $ alpha_(op("stiff"))(z -> z'; a) = ind[w in cal(S) and op("finite")(z')] dot min(1, exp(H(z) - H(z') + log r(a | w) - log r(a | z))), $ <eq:stiff-mh>
  where $z' = Phi_(op("KM"))(z; a), w = F(z')$. On rejection $B$ retains $z$.
  1. $B$ satisfies *ordinary detailed balance* with respect to $pi(z) prop exp(-H(z))$.
  2. $K_(op("MH")) = F B$ (accepting $Phi(z)$ and bouncing to $F(z)$ on rejection) is *skew-reversible* and preserves $pi(z)$.
  3. Composing $K_(op("MH"))$ with exact OU partial momentum refreshment $O$ given by $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$ for independent $xi ~ Normal(0, I_d)$ and $|rho| <= 1$ yields a *stationary* kernel $O K_(op("MH"))$ preserving $pi(z)$ (Algorithm 1).
] <thm:km-exact>

The proof in @app:proofs also covers standalone KM by taking $cal(S) = RR^(2 d)$. Changing the rank changes the residual and can affect mixing. The proof gives no stability guarantee for the residual. Although $B$ stays within a tier, the final flip and the Ornstein-Uhlenbeck (OU) refresh can change tier membership. Stationarity alone does not ensure ergodicity.

#algorithm(title: "One step of the three-tier cascade")[
  Start with $z = (q, p)$ and a frozen plan. For each tier the plan fixes step size and count. It also specifies $s, m, tau_1, tau_2, Delta H_1, Delta H_2, c_a, R, sigma_a$ and $rho$. The reverse checks here are the minimum required in exact arithmetic. See @app:ieee754 for the additional checks in software.
  1. Evaluate $H_0 = H_(op("fp64"))(z)$ and $sigma_0 = sigma_(op("curv"))(q)$ via @eq:curv-proxy.
  2. If $sigma_0 <= tau_1$, compute $z_1 = Phi_1(z)$ with bf16 forces. If $A_1(z,z_1) = 1$, select $z_1$, set $log alpha = min(0, H_0 - H_(op("fp64"))(z_1))$ and go to step 5.
  3. If $sigma_0 <= tau_2$, compute $z_2 = Phi_2(z)$ in fp64. If $A_2(z,z_2) = 1$, select $z_2$ and go to step 5 with $log alpha = min(0, H_0 - H_(op("fp64"))(z_2))$ when $F(z_2) in.not cal(F)_1$ and $-infinity$ otherwise.
  4. Draw $a ~ Normal(mu_a(q, p), sigma_a^2 M^(-1))$. Build the basis from $m$ HVPs at $a$ and select $z_s = Phi_(op("KM"))(z; a)$. For a finite endpoint with $w_s = F(z_s) in cal(S)$, set $log alpha = min(0, H_0 - H_(op("fp64"))(z_s) + log r(a | w_s) - log r(a | z))$. Otherwise set $log alpha = -infinity$.
  5. Accept the selected endpoint with probability $exp(log alpha)$. On rejection take $(q, -p)$. In either case refresh $p arrow.l rho p + sqrt(1 - rho^2) s^(-1) dot.o xi$.
] <alg:spatial-jit-km>

For a state-independent segment count $K_t in {1, dots, K_(max)}$, the composition $(K_(op("MH")))^(K_t)$ followed by a full refresh ($rho = 0$) preserves $pi$. Each segment can select its own tier and anchor. KM-ChEES-MultiSeg uses a two-stage warmup (100 + 120 steps) and randomized Halton jitter in production. The ChEES heuristic @hoffman2021chees tunes $h_(op("fast"))$ and $K_(max) in {1, dots, 8}$ using nominal fast-tier time even when a step bounces or takes another tier. The oscillator uses a fixed step size and anchor width. The fused implementation carries $(U_(op("fp64"))(q), g_(op("bf16"))(q), sigma_(op("curv"))(q))$ between segments and processes one chain at a time.

= Experimental Evaluation

We use CPU JAX 0.12.1 with fp64 enabled. Our split-chain diagnostics use rank normalization @vehtari2021rank and cap bulk effective sample size (ESS) at the draw count. A frozen coordinate in any chain or a nonfinite chain gives zero minimum ESS and infinite $hat(R)$. Min-ESS and maximum $hat(R)$ summarize coordinates within a run. Unless stated otherwise, we average those summaries over seeds. We also compute sliced Wasserstein distance (SWD) with 128 projections, using $arcsinh$ on funnels.

In the standard CPU suite, we round positions and gradients to bf16 around an fp64 density. ESS/1kG is Min-ESS per 1,000 weighted gradient equivalents. The uniform and modeled weights in @tab:converged exclude endpoint density costs. Neither predicts wall time without a workload-specific cost measurement.

== Four samplers at 1,500 draws per chain

We ran 3 seeds with 4 chains each (@tab:converged). Non-centered Eight Schools and the correlated Student-$t$ ($nu = 2.5$) each have 10 dimensions. After 120 pilot steps, the bf16 step size was $1.25 times$ the fp64 baseline. The cascade used three middle-tier steps and four steps in each other tier.

The 12D oscillator has three independent Gaussian modes with precisions $10^6$, $2.5 times 10^5$ and $4 times 10^4$. Only the nine remaining coordinates enter the nonlinear shears. A dense rotation $R in O(12)$ hides the fixed stiff directions from diagonal scaling. Starting at exact draws, we took four steps of size $0.0015$ for leapfrog (stability limit $2 times 10^(-3)$) or $0.20$ for KM. This comparison fixes step count. The separate 533-step control in @app:supp approximately matches trajectory length.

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
  caption: [Four samplers (3-seed mean $plus.minus$ SD, 4 chains $times$ 1,500 draws). Unif. ESS/1kG bills $1.0 times$ per force and $2.0 times$ per probe or HVP. Mod. ESS/1kG bills $0.25 times$ per bf16 force/probe and $1.0 times$ per fp64 force/HVP.],
) <tab:converged>

On Eight Schools and Student-$t$, bf16-force HMC retained $85\%$–$94\%$ of fp64 HMC’s uniform-weight efficiency. At the modeled prices it achieved $392.02$ and $362.81$ ESS/1kG, respectively, or $3.41 times$–$3.77 times$ the fp64 rate and $1.97 times$–$2.31 times$ the cascade rate. Mean maximum $hat(R)$ reached $1.018$ on Student-$t$ and the worst seed reached $1.024$.

On the oscillator, both leapfrog methods had mean maximum $hat(R) > 3.8$. The cascade chose KM on every step and matched Always-KM ($hat(R) = 1.004$). The ratios of $108 times$ uniform and $176 times$ modeled ESS/1kG against four-step fp64 HMC compare against a poorly mixing chain.

== Mixed-precision logistic regression on an NVIDIA L4

For dense Bayesian logistic regression ($N = 65,536, d = 256, kappa approx 25$), we froze a diagonal preconditioner from the Hessian at the posterior mode. JAX 0.11.1 used bf16 matrix products with fp32 accumulation, fp64 state updates and fp64 energy differences. The isolated bf16 force was $8.43 times$ faster than fp64 at $B = 16$ ($0.295$ vs. $2.488$ ms), $24.76 times$ at $B = 64$ ($0.397$ vs. $9.821$ ms, $1.70 times$ over fp32), and $38.24 times$ at $B = 256$ ($1.024$ vs. $39.144$ ms).

With 64 chains, warmup and sampling took $5.18$ s for bf16, $6.81$ s for fp32 and $48.10$ s for fp64 (@tab:colab-gpu-bf16). The $9.29 times$ speedup over fp64 ($1.32 times$ over fp32) includes an fp64 endpoint potential per proposal. Acceptance fell by 0.5 percentage points, from $0.908$ to $0.903$. The mean maximum coordinate discrepancy was $0.0118$ reference standard deviations, with maximum relative SD error averaging $0.0136$. These empirical differences do not bound bias.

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
  caption: [NVIDIA L4 timings on dense Bayesian logistic regression ($N = 65,536, d = 256, B = 64$ chains, 100 warmup + 400 sampling steps, $L = 8, h = 0.25$, 3-seed mean $plus.minus$ SD, compilation excluded). Max $|z|$ and Max SD Err are seed means of coordinate maxima relative to the pooled Pure fp64 reference ($76,800$ draws). The GPU script uses ordinal ranks for ties and caps ESS at 25,600 per run.],
) <tab:colab-gpu-bf16>

== Window-adapted NUTS and Eight Schools

We compared fixed-length 3-Tier KM-MP and KM-ChEES-MultiSeg with BlackJAX window-adapted NUTS @cabezas2024blackjax @hoffman2014nouturn. We ran both KM methods one chain at a time and vectorized NUTS across chains. All methods started warmup at the same four $Normal(0, 0.5^2 I)$ positions per seed. We retained 480 draws per chain for each of 3 seeds. NUTS used 400 warmup steps. The five targets include both parameterizations of Eight Schools from `posteriordb` @magnusson2025posteriordb (@fig:chees-multiseg, @tab:sota-pdb). In a separate exact-start check with 64 chains on the quartic funnel, the two segment schedules gave terminal maximum $|z| = 1.51$ and $1.72$ in standard errors of the terminal mean.

#figure(
  image("../results/figures/fig5_chees_multiseg.svg", width: 76%),
  caption: [3-seed mean worst-coordinate Min-ESS across five synthetic and `posteriordb` targets (4 chains $times$ 480 draws).],
) <fig:chees-multiseg>

#figure(
  text(size: 6.4pt)[#include "../results/tables/table4_sota_posteriordb.typ"],
  caption: [CPU sampling and total time in seconds. Total time includes warmup and compilation. Both KM variants use fused counts with a $0.25 times$ bf16 weight. NUTS counts integration steps. Divergences were recorded only for NUTS. One fixed-length quartic funnel chain stuck on one seed, yielding infinite $hat(R)$.],
) <tab:sota-pdb>

On the four targets other than the oscillator, MultiSeg increased Min-ESS by $2.13 times$–$6.38 times$ over fixed-length KM. It exceeded diagonal NUTS in raw Min-ESS on three of the four. The exception was centered Eight Schools ($86.2$ vs. $91.9$). MultiSeg had a smaller mean RMS $z$ there ($0.061$ vs. $0.090$), driven by one NUTS seed with 116 divergences. NUTS had higher Min-ESS on the other two seeds.

Diagonal NUTS delivered more effective samples per second of CPU sampling on all four targets. On Neal’s funnel the rates were $281.3$ for NUTS and $262.3$ for MultiSeg. On the quartic funnel they were $816.8$ and $267.3$. Total elapsed times ranged from $21.03$ to $29.09$ s for NUTS and $40.31$ to $56.78$ s for MultiSeg.

On the 12D oscillator, dense-mass NUTS learned the $12 times 12$ covariance and led with $1190.0$ Min-ESS and $31.50$ ESS/1kG. Diagonal NUTS averaged $1,017$ integration steps per draw, near the tree-depth limit. MultiSeg reached $843.5$ Min-ESS and $12.91$ modeled ESS/1kG, $383.1 times$ the unrounded diagonal rate (displayed as $0.03$). Sampling rates were $749.4$ and $9.6$ ESS/s, respectively.

A separate two-vCPU run used nutpie 0.16.11 and CmdStan 2.40.0 (@tab:colab-nuts). Both diagonal engines averaged close to the tree-depth limit on the oscillator ($0.113$ and $0.041$ ESS/1kG) and recorded $10.7$ and $32.3$ divergences per run on centered Eight Schools. Their runs used 600 draws per chain and a different timing protocol.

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
  caption: [Uncontended 2-vCPU NUTS cross-check (3-seed means, 4 chains, 400 warmup / 600 sampling, BridgeStan-vs-JAX parity $<= 3.0 times 10^(-11)$). Samp. (s) and ESS/s cover warmup plus sampling. Divs and maximum $hat(R)$ are means of per-run counts and maxima.],
) <tab:colab-nuts>

== Rotated oscillators and one-sided walls in higher dimensions

We used 3 seeds, 4 chains and $q_0 ~ Normal(0, 0.5^2 I_d)$ before KM pre-relaxation (@tab:high-d-stiff). These targets use bf16 projections directly. Both hand-set plans used four steps per tier, $m = 6$ and $sigma_a = 1.5$. The oscillator used $(tau_1, tau_2) = (50, 200)$ and $h_(op("stiff")) = 0.20$. The wall used $(20, 250)$ and $0.12$.
1. *Rotated Oscillator (256D):* rank-3 rotated stiff modes $kappa = (10^6, 2.5 times 10^5, 4 times 10^4)$ plus quadratic shears on coordinates $(0, 1)$ and $(2, 3)$ (400 draws; KM warmup uses 40 L-BFGS-B + 120 KM steps).
2. *Rotated Stiff Wall (300D):* $Normal(0, I_(300))$ interior with rank-3 rotated one-sided softplus walls ($kappa = (10^6, 3 times 10^5, 10^5), R = 0.8, beta = 100$; 600 draws; KM warmup uses 30 clipped-GD + 160 KM steps; 1D quadrature reference $EE[u] = (-0.3770, -0.3741, -0.3714)$).

#figure(
  text(size: 6.5pt)[
    #show "vmap": [batched]
    #include "../results/tables/table5_high_d_stiff.typ"
  ],
  caption: [High-dimensional ($d = 256, 300$) CPU wall-clock benchmark (3-seed means for multi-seed rows, 4 chains, cold starts before KM pre-relaxation). KM-MP reuses compiled XLA kernels across later seeds while NUTS recompiles per seed. Dense NUTS hit the 120 s end-to-end process timeout.],
) <tab:high-d-stiff>

On the 256D oscillator, all cascade steps used KM. Its Min-ESS was $191.5$ ($hat(R) = 1.044$), compared with $18.2$ ($hat(R) = 1.177$) for diagonal NUTS. All four bf16-only chains stuck at the chosen step size. The cascade produced $782.5$ ESS/s during sampling, $359.1 times$ the diagonal rate. Including compilation on seed 0 reduced the ratio to $22.2 times$ ($25.98$ vs. $1.17$ ESS/s). The three-seed ratio of $305.4 times$ includes compilation reuse for KM only. The dense NUTS process timed out before we could determine sampling time.

On the 300D wall, the cascade used the three tiers on $65\%$, $17\%$ and $18\%$ of steps. Min-ESS reached $308.0$ ($hat(R) = 1.032$) with maximum $|Delta EE[u_j]| = 0.045$. Diagonal NUTS reached $408.1$ Min-ESS but flagged $50.0\%$ of draws as divergent. The cascade’s sampling rate was $10.4 times$ higher ($1032.3$ vs. $99.3$ ESS/s). The ratio including compilation on seed 0 was $2.31 times$ ($64.59$ vs. $27.98$).

Without pre-relaxation, bf16-only HMC had 1, 2 and 2 stuck chains out of four (mean $1.7/4$). After fp64 gradient descent moved the starts into the interior, it reached $129.2$ Min-ESS and $3696.4$ sampling ESS/s. On matched seed 0, vectorizing across chains took $0.389$ and $0.371$ s on the oscillator and wall, respectively. Processing one chain at a time took $0.428$ and $0.449$ s, respectively.


== When does switching pay?

In the 400-step runs, the middle tier handled $9\%$–$21\%$ of proposals with three fp64 leapfrog steps. Relative to the calibrated two-tier rule, the modeled gain was $1.69 times$–$2.25 times$ on four targets and $1.06 times$ on Rosenbrock. The simpler bf16-only method still delivered $1.74 times$–$4.56 times$ as many effective samples per modeled cost as the three-tier rule. The short chains limit the precision of these estimates (@app:supp).

On the oscillator, switching contributed no improvement because the cascade always chose KM. On the wall, the outcome depended on initialization. On the 128D multiplicative funnel, even adapting the anchor covariance left the sharp gate uncrossed (@app:hanra).

= Discussion and Limitations

The L4 result applies to batched dense matrix products. Low-precision arithmetic helps when those products account for much of the runtime and force errors leave acceptance high. A directional probe adds work even if the sampler almost always selects the first tier. Grouping chains by the computation they need @dance2025efficiently could reduce that cost on accelerators. We did not time adaptive switching on a GPU.

The oscillator favors KM because a small basis captures a fixed stiff subspace. The analytical rotations remove the explicit step-size restriction on those modes. Remaining curvature, coupling and splitting error can still limit the step size. Dense NUTS performed better in 12 dimensions. The high-dimensional timeouts establish no scaling law. We did not benchmark nutpie low-rank adaptation, Exponential HMC or WALNUTS.

Near tier boundaries, reverse mismatches rejected roughly $15\%$–$31\%$ of proposals in some funnel settings. A stochastic choice with a GIST correction @bou-rabee2026gist could avoid hard boundaries. Its cost and mixing remain open questions. Neither the finite-precision checks nor the exact-start experiments give a bound on stationary bias.

One alternative fixes a diagonal-plus-low-rank harmonic model at a mode found during warmup. It retains the symmetric residual kicks and samples from a trajectory window. For a two-state window, choose the forward or inverse step with equal probability, then select between the current state and its neighbor in proportion to their Boltzmann weights. For an invertible step, this random choice of origin gives pairwise detailed balance. Always stepping forward can violate it.

Lean 4 proofs over the reals (`Cascade.Transforms.Shear`, `Cascade.Kernels.Leapfrog`, `Cascade.Kernels.VerletReversibility`, and `Cascade.Kernels.SplitHarmonicWindow`) establish volume preservation for the canonical kick and drift shears with continuously differentiable forces, reversibility of leapfrog and the frozen split-harmonic step, and the two-state window result. The proofs in @app:proofs treat measurable forces, random anchors and tier selection. The formalization does not cover the full cascade or mixed-precision IEEE-754 roundoff.

#heading(numbering: none)[AI Assistance Disclosure]
Gemini 4 Neon and Gemini 4 Hydrogen assisted with research, implementation and drafting. OpenAI Codex assisted with implementation checks and editing.

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs <app:proofs>

== Proof of Proposition 1 (Quantized-Force Shears)
#proof[
  Write one substep as $Phi_h = K_(h/2) compose D_h compose K_(h/2)$, with $K_t(q, p) = (q, p - t g(q))$ and $D_h(q, p) = (q + h s^2 dot.o p, p)$. In exact real arithmetic, $K_t$ and $D_h$ preserve Lebesgue measure by Fubini's theorem without differentiating $g$, satisfy $F compose K_t compose F = K_t^(-1)$ and $F compose D_h compose F = D_h^(-1)$, and palindromic induction over $n_(op("fast"))$ substeps gives $F compose Phi_(op("fast")) compose F = Phi_(op("fast"))^(-1)$. For $g_(op("bf16"))$ (@eq:bf16-oracle), classical derivative is $0$ inside open bfloat16 cells, and measure-preserving substeps pull back measure-zero boundaries to measure-zero sets, yielding $det nabla Phi_(op("fast"))(z) = 1$ a.e.
]

== Proof of Lemma 1 (Recursive Nested Closure)
#proof[
  For $z in cal(F)_k$ and $w = F(Phi_k(z))$, $F$-reversibility gives $Phi_k(w) = F(Phi_k^(-1)(Phi_k(z))) = F(z)$, so flip-symmetry @eq:guard-sym yields $A_k(w, Phi_k(w)) = A_k(z, Phi_k(z)) = 1$. Thus $w in cal(F)_1$ automatically for $k = 1$, and checking $w in.not union.big_(j < k) cal(F)_j$ is necessary and sufficient for $k >= 2$.
]

== Proof of Theorem 1 (Skew-Detailed Balance, Stationarity, and Zero Truncation Bias)
#proof[
  Adding and subtracting identical active $(tilde(A)_m^+(a), tilde(g)_(parallel))$ in @eq:km-split gives $tilde(H)_0 + tilde(R) equiv tilde(H)$ for all $m >= 1$ (zero Lanczos truncation bias). At fixed $a$, residual kicks preserve Lebesgue measure and are $F$-reversible, while $exp(h_(op("stiff")) cal(L)_(tilde(H)_0))$ applies unit-determinant $2 times 2$ symplectic rotations on $I_+$ plus free drift on the complement. Since $det(s^(-1)) det(s) = 1$, Strang splitting preserves Lebesgue measure and $F$-reversibility fiberwise. On $cal(F)_1, cal(F)_2$, Lemma 1 yields symmetric within-tier accepted flux. On $cal(S)$, the fiberwise involution $Psi(z, a) = (T_a(z), a)$ with @eq:stiff-mh yields symmetric extended flux $ind[z in cal(S)] ind[w in cal(S)] min(pi(z) r(a | z), pi(w) r(a | w)) delta_(T_a(z))(d w) d z d a$. Integrating over $a$ gives detailed balance for $B$. Applying $F$ gives skew reversibility and invariance for $K_(op("MH")) = F B$ @horowitz1991generalized. OU refreshment $O$ preserves $pi(z)$.
]

= Floating-point guard decisions <app:ieee754>

#remark(title: "Implementation differences")[
  When $norm(tilde(g)(q))_2^2 <= 10^(-24)$, both implementations probe along $e_0$. For $U(q) = (1000 q_0^2 + q_1^2)/2$ this gives $sigma_(op("curv"))(0) approx 1000$. Rust evaluates an HVP at the rounded position. JAX propagates tangents through casts, so the two proxies may differ.

  Rust checks reverse admission at both leapfrog tiers by default. JAX enables the full Tier 2 check by default and offers the Tier 1 check as an option. A mismatch causes rejection. Passing the check does not imply bitwise reversal.

  Rust’s direct fp64-to-bf16 conversion and the NumPy reference round the significand once and handle subnormals, infinities and quiet NaNs. For example, $1 + 2^(-7) + 2^(-8) - 2^(-25)$ rounds to $1 + 2^(-7)$ directly and to $1 + 2^(-6)$ through fp32. The JAX force uses backend casts.
] <rem:ieee754-hardening>

For $U(q) = q^2 / 2, s = 1, h_(op("fast")) = 0.1, n_(op("fast")) = 1, tau_1 = 100, Delta H_1 = 0.06$, $(q = 1 + 2^(-8) + 2^(-24), p = -80)$ has forward $+0.048742$ (admitted) vs. reverse $-0.079992$ (excluded), with round-trip errors $2.22 times 10^(-16)$ ($q$) and $3.91 times 10^(-4)$ ($p$). Among 2,000 draws, zero showed a guard disagreement under the standard normal law. One $Phi_(op("KM"))$ step matches dense matrix exponential within $1.11 times 10^(-16)$ across breakdown, indefinite Hessians, zero-gradient anchors, and $lambda = 10^(-6)$, and within $1.46 times 10^(-11)$ (round-trip $8.97 times 10^(-11)$) for an input eigenvalue of $10^(10)$ capped at $10^8$.

= Hessian-aligned anchors on a 128D funnel <app:hanra>

On multiplicative rotated funnels $U(z, x) = 1/2 z^2 / sigma_z^2 + 1/2 norm(x)_2^2 + 1/2 sum_(j=1)^r tau_j(z) (v_j^top x)^2 - 1/2 sum_(j=1)^r log(1 + tau_j(z))$, isotropic anchors perturb $V a_x$ by $O(sigma_a sqrt(r)) >> tau(z)^(-1/2)$, so the force error can grow on the scale $O(tau'(a_z) sigma_a^2)$. The Hessian-aligned option uses deterministic orthogonal restarts in $k$-step CGS-Lanczos at $q$ and $q'$. It draws from $r(a | q, p) = Normal(mu(q, p), s Lambda(q)^(-1) s)$ with $Lambda(q) = sigma_a^(-2) I_d + 0.25 W_k(q)^top diag(omega^2) W_k(q)$. A bounded Newton correction centers the anchor and $(1 + (c_a omega_j)^2)^(-1)$ damps velocity. Theorem 1 allows any positive measurable conditional density evaluated in both directions. The modal log determinant assumes orthonormal active rows. The two endpoint bases and the anchor basis require three Lanczos passes. An optional fourth-order force-gradient variant (FG-KM) gave a round-trip error of $7.44 times 10^(-15)$ in $d = 16$.

We used one seed, 4 chains and 600 draws with $kappa = (10^5, 3 times 10^4, 10^4)$. KM started directly at exact draws. NUTS took 300 adaptation steps first. The isotropic width was $0.50$ on both gates. Aligned widths were $0.25$ on the smooth gate and $0.30$ on the sharp gate.

On the smooth gate ($beta = 4$), isotropic KM recorded no crossings. Aligned KM recorded $(4, 0, 12, 1)$ crossings per chain and FG-KM recorded $(9, 0, 2, 3)$, or 17 and 14 in total. Both mixed poorly ($hat(R) = 1.65$–$2.13$, Min-ESS $5.2$–$6.5$). No method crossed the sharp gate ($beta = 20$) during sampling. All KM variants retained the initial chain occupancies $(0, 0, 0, 1)$. Their pooled occupancy of $0.250$ therefore says nothing about transport.

= Short runs, trajectory controls and guard tests <app:supp>

The 400-step comparison used 3 seeds, 4 chains, $rho = 0.75$, $Delta H_1 = Delta H_2 = 0.9$, $m = 6$ for $d <= 20$ and $m = 10$ for $d = 100$. The 100D Gaussian used the 80th pilot percentile and a fast step capped at $0.22$. Other standard targets used the 90th percentile. The custom two-level control retries with four subdivisions per coarse step after failed energy admission and checks reverse membership.

Across the five standard targets, the cascade’s mean maximum $hat(R)$ ranged from $1.013$ on Eight Schools to $2.188$ on the 100D Gaussian. With uniform weights the cascade and fp64 HMC gave $0.69$ vs. $2.30$ ESS/1kG on Neal’s funnel and $51.76$ vs. $101.65$ on Eight Schools. The bf16-only method gave roughly $6 times$–$36 times$ the cascade’s reported CPU ESS/s. The short runs count each initial probe separately. The fused implementation reuses the preceding endpoint probe.

For the oscillator ($tau_1 = 50, tau_2 = 200, h_(op("stiff")) = 0.20, sigma_a = 1.5$), the cascade and Always-KM both gave $266.6$ Min-ESS and $13.33$ modeled ESS/1kG. The 533-step fp64 control covered $0.7995$ units of time versus $0.80$ for KM. It gave $406.0$ Min-ESS but only $0.475$ ESS/1kG, a $28.05 times$ advantage for KM in modeled efficiency. On seeds 1 and 2, mean recorded times were $32.5$ ms for the cascade, $38.3$ ms for Always-KM and $266.8$ ms for fp64 HMC. The $8.2 times$ timing ratio thus applies to the cascade. Across 32 anchors, the median largest principal angle to the 3D stiff subspace was $0.0002 degree$ and the largest relative Ritz residual was $6.17 times 10^(-15)$.

We compared terminal positions from 128 exact starts after 40 steps against independent reference draws using 199 energy-distance permutations. Guarded runs gave $p in [0.120, 0.705]$ on four targets. The oscillator stayed in Tier 3. The other three used $(tau_1, tau_2) = (q_(0.50), q_(0.80))$ and changed tiers on $17\%$–$30\%$ of steps. Removing reverse checks gave $p = 0.015$ on Neal’s funnel, $0.005$ on the quartic funnel and $0.195$ on Rosenbrock. These tests concern terminal position marginals only.

On Neal’s funnel, raising $tau_1$ through the 20th, 50th, 80th and 95th pilot percentiles increased modeled ESS/1kG monotonically from $1.05$ to $1.96$ at the default anchor width. Reverse rejections peaked at $30.6\%$ for $q_(0.80)$ and fell to $9.6\%$ at $q_(0.95)$.
