#import "../../shared/typst/paper.typ": *

#show bibliography: set text(size: 9.5pt)

#show: paper.with(
  title: "Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation",
  subtitle: "Automated Error Discovery, Mechanized Real-Algebraic Proofs, Curvature-Bounded Parameter Transforms, and Tail-Stable Hessian-Vector Products",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Gradient-based Bayesian samplers routinely diverge, stall, or emit NaN trajectories even on well-posed statistical targets. Textbook log-densities, parameter bijectors, and automatic differentiation (AD) adjoints suffer overflow, subnormal flushing, catastrophic cancellation, or unbounded curvature in IEEE-754 binary64 arithmetic. Existing floating-point rewrite tools improve scalar expressions without proving derivative preservation across AD tapes, while formal verification of probabilistic software rarely addresses extreme-tail special functions, smooth manifold transforms, or second-order directional derivatives. We present a synthesis-and-verification method that pairs automated floating-point error discovery with machine-checked Lean 4 proofs, exhaustive IEEE-754 edge-value differential testing, 60-digit `mpmath` reference tables, and per-coordinate ULP resolution arbitration. First, we prove exact real-algebraic equivalences, range invariants, derivative preservation, and sharp asymptotic tail bounds for core probabilistic kernels: tail-branched `log_softplus` (absolute error below $4.3 times 10^(-17)$ for $x < -37$ and below $2.4 times 10^(-18)$ for $x > 37$), reciprocal-scaled Cauchy and square-root-ratio Student-$t$ `log1p` kernels that avoid intermediate squaring overflow beyond $|z| > 1.34 times 10^(154)$, cancellation-free `cauchit_inv` and `log_sigmoid`, Mächler-branched log-space Kumaraswamy inverse CDFs, IR-layer subnormal-preserving `softplus` and `sigmoid`, exact $plus.minus infinity$/NaN-parity SIMD `log_add_exp`, `log1p`-shifted `log_sum_exp`, and overflow-safe reverse-mode division. Second, we introduce a mean-centered `OrderedSoftplus` bijector with a unimodular centering matrix, exact Fréchet log-Jacobian $-sum_(j=1)^n "softplus"(-u_j)$, and uniform curvature bound $1/4$, eliminating the unbounded $e^(2u)$ Hessian blow-up of exponential ordered transforms. We pair it with DAG-derived dependent triangular bijectors and tail-stable Cholesky-correlation, log-space simplex, nearer-bound interval, and orthonormal Helmert zero-sum transforms. Third, we derive coupled forward-over-reverse exact AD Hessian-vector products (HVPs) with constrained-transform pullbacks, three-term Mills' ratio asymptotics for normal log-CDF/CCDF second derivatives beyond $|x| > 30$, exact softmax Hessian weights, and overflow-safe quotient second derivatives. We harden the HVP pass with branch-free finite-value domain guards `assert_finite(v) = assert_pos_finite(|v| + 1)` that preserve atomic `tanh` precision at $10^(-308)$, narrowly scoped `AssertPosFinite` HVP tangent handling, and left-associated `(g * d2) * da` accumulation, and we prove position-only leapfrog reversibility, Lebesgue preservation, and exact 23-bit binary32 midpoint uniform representability. Of the 4,490 declarations in our Lean 4 development (attribute-aware; 4,483 line-leading), 167 directly mechanize this paper's core kernel, bijector, and integrator theorems with zero custom axioms and zero `sorry` across `lean/src` and `overlap` (excluding statement-only challenge stubs in `lean/challenges`); analytic manuscript proofs cover auxiliary derivatives, decimal bound evaluations, global $C^infinity$ regularity, and composite Jacobian-determinant equalities. Runtime implementations are audited across a 23-value IEEE-754 edge-value matrix (with documented lowering exclusions and smooth-point HVP restrictions), 24 MIR verification units (29 seeded mutants), and 19 kernel Miri tests in `numenomics-kernels`. In an end-to-end 32-model (1,152-run) MCMC benchmark, the white-box backend achieves 100.0% reliability (96.1% black-box; 98.1% direct-native with 2 flagged runs) and zero silent failures across all three verified backends.
  ],
  keywords: (
    "floating-point stabilization",
    "probabilistic programming",
    "formal verification",
    "Lean 4",
    "smooth bijectors",
    "automatic differentiation",
    "Hessian-vector products",
    "geometric integration",
  ),
  bib-path: "/27-verified-fp64-ppl-kernels/manuscript/references.bib",
)

#let RR = math.bb("R")
#let NN = math.bb("N")
#let softplus = math.op("softplus")
#let sigmoid = math.op("sigmoid")
#let sech = math.op("sech")
#let logSech = math.op("logSech")
#let log1p = math.op("log1p")
#let expm1 = math.op("expm1")
#let logit = math.op("logit")
#let asinh = math.op("asinh")
#let hypot = math.op("hypot")
#let sign = math.op("sign")
#let logDiffExp = math.op("logDiffExp")
#let logAddExp = math.op("logAddExp")
#let logSumExp = math.op("logSumExp")
#let cauchitInv = math.op("cauchitInv")
#let diag = math.op("diag")
#let id = math.op("id")
#let tab(body) = {
  set text(size: 8.1pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 3.5pt, y: 3.2pt))
  body
}

= Introduction

Gradient-based Markov chain Monte Carlo (MCMC) methods such as Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) @neal2011mcmc @betancourt2017conceptual evaluate target log-densities, gradients, and increasingly Hessian-vector products (HVPs) far outside the bulk of the posterior during warmup, leapfrog overshoots, and heavy-tailed excursions. In IEEE-754 binary64 arithmetic @ieee754_2019 @goldberg1991what @higham2002accuracy, textbook statistical formulas break down across these tails. Squaring a standardized residual $z$ in a Cauchy or Student-$t$ log-density overflows to $+infinity$ whenever $|z| > sqrt("DBL_MAX") approx 1.34 times 10^(154)$. Subtracting two nearly equal terms in $1/2 + arctan(x)/pi$, $x - ln(1 + e^x)$, or $1 - tanh^2(u)$ destroys all 53 bits of significand precision. Vectorized exponential approximations that flush subnormal outputs below $-708$ collapse gradient signals across $x in (-744.44, -708.40)$. Standard exponential ordered-vector bijectors ($x_k = x_(k-1) + e^(u_k)$) induce unbounded $e^(2 u_k)$ curvature along upper-tail ridges. Naive reverse-mode division computes $-g a / b^2$, overflowing $b^2$ even when both $g / b$ and $a / b$ are finite. Finally, composing forward-over-reverse AD mechanically over normal log-CDF primitives yields $-r(x + r)$ where $r(x) = phi(x)/Phi(x) approx -x$, losing digits catastrophically for $x < -30$.

Two mature research traditions address adjacent halves of this problem without closing the gap for probabilistic programming languages (PPLs). On one side, automated floating-point rewrite tools such as Herbie @panchekha2015herbie and static round-off analyzers such as Rosa @darulova2014sound, Daisy @darulova2018daisy, and FPTaylor @solovyev2015rigorous @solovyev2018rigorous improve or bound scalar expressions, while interactive libraries such as Flocq @boldo2011flocq, Gappa @dedinechin2011certifying, VCFloat2 @appel2024vcfloat2, and LAProof @kellison2023laproof certify scalar elementary functions and dense linear algebra in Coq. None of these systems verify that piecewise branch rewrites preserve first and second derivatives across reverse-mode and forward-over-reverse AD tapes, nor do they construct curvature-bounded manifold bijectors or time-reversible mixed-precision integrators. On the other side, production PPL math stacks (Stan Math @carpenter2015stanmath, TensorFlow Probability @dillon2017tensorflow, NumPyro @phan2019numpyro, JAX @bradbury2018jax, and PyTorch @paszke2019pytorch) rely on hand-tuned special-function branches without mechanized proofs of real-algebraic equivalence, derivative agreement, or sharp tail truncation bounds, and still expose unbounded-curvature exponential ordered transforms and fragile composite second derivatives.

This paper presents a synthesis, formalization, and numerical auditing pipeline for binary64 probabilistic programming kernels, smooth constrained bijectors, exact second-order AD, and geometric integrator arithmetic. We make four contributions:

+ *Machine-checked stabilized log-density, link, SIMD, and reverse-mode primitives (Section 3).* Guided by automated floating-point error discovery and verified in Lean 4 @demoura2021lean4 @mathlib2020lean, we prove sharp asymptotic tail error bounds for `log_softplus` (Theorem 1: absolute error $< 4.3 times 10^(-17)$ for $x < -37$ and $< 2.4 times 10^(-18)$ for $x > 37$). We also prove exact value, range, and derivative equivalences for reciprocal-scaled Cauchy `log1p_sq`, square-root-ratio Student-$t$ `log1p_sq_div`, negative-tail `cauchit_inv`, cancellation-free `log_sigmoid`, Mächler-branched log-space Kumaraswamy inverse CDFs @kumaraswamy1980generalized @maechler2012accurately, IR-layer subnormal-preserving `softplus` and `sigmoid`, exact $plus.minus infinity$/NaN-parity portable/AVX2+FMA `log_add_exp`, `log1p`-shifted `log_sum_exp`, and overflow-safe reverse-mode division (Theorem 2).
+ *Curvature-bounded and tail-stable constrained bijectors (Section 4).* We introduce a mean-centered `OrderedSoftplus` bijector and prove that it is a global $C^infinity$ bijection onto strictly increasing vectors with unimodular centering matrix ($det C_"center" = 1$), exact Fréchet log-Jacobian $-sum_(j=1)^n softplus(-u_j)$, 1-Lipschitz increments, and uniform curvature bound $softplus''(u) = sigma(u)(1 - sigma(u)) <= 1/4$ (Theorem 3). We also derive lower-triangular Fréchet Jacobians from first principles for DAG-ordered dependent interval bijectors (instantiated on GARCH(1,1) stationarity) and verify tail-stable Cholesky-correlation (division-free VJP), log-space stick-breaking simplex, nearer-bound interval, and orthonormal Helmert zero-sum transforms (Theorem 4).
+ *Tail-stabilized exact forward-over-reverse HVP and integrator arithmetic (Section 5).* We formulate coupled forward-over-reverse AD HVPs in $O("tape ops")$ with exact constrained-transform pullback $h_c = dot(macron(a))_c x'_c + macron(a)_c x''_c v_c + (ln |x'_c|)'' v_c$, signed normal log-CDF/CCDF second derivatives paired with three-term Mills' ratio asymptotics @mills1926table beyond $|x| > 30$ (truncation error $approx 7.8 times 10^(-10)$ at $|x| = 30$), exact softmax Hessian weights, and conditional-branch tangent frames. We harden this pass with overflow-safe `Div` second derivatives, branch-free finite-value domain guards `assert_finite(v) =` #box[`assert_pos_finite(|v| + 1)`] that preserve atomic `tanh` precision at $10^(-308)$, and narrowly scoped `AssertPosFinite` HVP tangent handling with left-associated $(g dot d_2) dot dot(a)$ multiplication order (Proposition 1). We also prove exact time-reversibility and Lebesgue volume preservation for velocity-Verlet leapfrog rollouts under arbitrary deterministic position-only forces (with an explicit counterexample showing why initial-state precision gating breaks detailed balance) and exact 23-bit binary32 representability of midpoint open-interval uniforms $(2k + 1)/2^(24) in (0, 1 - 2^(-24)]$ (Theorem 5).
+ *Exhaustive IEEE-754 matrix auditing, per-coordinate ULP arbitration, and empirical evaluation (Sections 2, 7--8).* We pair the mechanized real-analytic proofs with an exhaustive 23-value IEEE-754 edge-value differential test matrix across portable/AVX2 vectorized math, scalar IR, forward-over-reverse HVP, and a reference interpreter, a per-coordinate ULP resolution arbitration rule for floating-point oracle certification, and an end-to-end 32-model (1,152-run) MCMC benchmark across 9 CPU backends plus zero-C++ native compilation on 26 native-DSL models.

Section 2 catalogs binary64 failure modes and details the synthesis, verification, and auditing pipeline. Sections 3, 4, and 5 present the main theorems and algorithms. Section 6 reviews related work, Section 7 reports the IEEE-754 edge-value audit and end-to-end MCMC benchmarks, and Section 8 delineates the mechanized proof boundary and remaining limitations. Appendices A and B contain complete derivations of the Mills' ratio second-derivative series and auxiliary proofs.

= Binary64 Failure Taxonomy and Verification Pipeline

== Taxonomy of IEEE-754 binary64 failure modes in Bayesian inference

IEEE-754 binary64 numbers provide 53 bits of significand precision, with machine epsilon $epsilon_"mach" = 2^(-52) approx 2.2204 times 10^(-16)$ and unit roundoff $u = 2^(-53) approx 1.1102 times 10^(-16)$ @ieee754_2019. Their finite range spans from minimum positive subnormal $2^(-1074) approx 4.9407 times 10^(-324)$ and minimum positive normal $2^(-1022) approx 2.2251 times 10^(-308)$ up to $"DBL_MAX" = (2 - 2^(-52)) dot 2^(1023) approx 1.7977 times 10^(308)$. Six structural failure modes recur across gradient-based Bayesian inference:

+ *Intermediate squaring overflow.* Because $sqrt("DBL_MAX") approx 1.3408 times 10^(154)$, evaluating $ln(1 + z^2)$ or $ln(1 + z^2 / nu)$ directly overflows $z^2$ to $+infinity$ whenever $|z| > 1.34 times 10^(154)$, even though the true log-density $approx 2 ln|z| - ln nu$ is modest ($<= 1420$). Likewise, reverse-mode division $-g a \/ b^2$ overflows $b^2$ when $|b| > 1.34 times 10^(154)$ and underflows $b^2$ to zero when $|b| < 1.57 times 10^(-162)$ (or overflows $(a \/ b) \/ b$ near $|b| approx 10^(-155)$), turning finite gradients into NaN or zero even when both $g \/ b$ and $a \/ b$ are finite.
+ *Catastrophic tail cancellation.* Subtracting nearly equal quantities destroys relative accuracy. In `cauchit_inv` ($1/2 + arctan(x)/pi$), both terms approach magnitude $1/2$ as $x -> -infinity$ and cancel; for $x < -10^(16)$, the sum rounds to exact $0$ instead of $-1/(pi x)$. In `log_sigmoid` ($x - softplus(x)$), positive $x > 37$ cancels completely. In `CholCorr`, $tanh(u)$ rounds to $1.0$ for $|u| > 19.1$, making $1 - tanh^2(u) = 0$ and collapsing the Cholesky diagonal and log-Jacobian to $-infinity$. In `log_softplus`, $softplus(x) = ln(1 + e^x)$ underflows to $0$ below $x approx -745$, producing $ln(0) = -infinity$ even though $ln(softplus(x)) approx x$ is finite and smooth.
+ *SIMD subnormal flushing.* Vectorized polynomial `exp` kernels often flush inputs below $ln(2^(-1022)) approx -708.40$ to zero to avoid slow subnormal scaling paths. Across the 36-unit band $x in (-744.44, -708.40)$, where IEEE-754 `exp(x)` remains positive and nonzero, flushing collapses both $softplus(x)$ and $sigma(x)$ to exact zero and erases likelihood gradients in extreme logistic or hierarchical tails.
+ *Exponential bijector curvature blow-up.* Standard ordered transforms ($x_0 = u_0$, $x_k = x_(k-1) + e^(u_k)$) map unconstrained coordinates through $exp$. Along ridges where data pin adjacent order statistics (such as ordinal regression cutpoints or ordered hidden Markov model means), the local Hessian scales as $e^(2 u_k)$, forcing leapfrog integrators to shrink step sizes exponentially or diverge.
+ *Second-derivative tail cancellation in AD.* Even when primal $ln Phi(x)$ and first derivative $r(x) = phi(x)/Phi(x)$ are computed accurately using scaled complementary error functions @cody1969rational, differentiating $r'(x) = -r(x)(x + r(x))$ directly suffers severe cancellation as $x -> -infinity$. Since $r(x) = -x - x^(-1) + O(x^(-3))$, the sum $x + r(x) = O(|x|^(-1))$ cancels leading digits and multiplying by $-r(x) approx |x|$ amplifies rounding errors by $O(x^2)$.
+ *Asymmetric precision gating and endpoint rounding in integrators.* Switching force precision based on the initial state $q_0$ of a leapfrog trajectory breaks time-reversibility whenever a trajectory crosses the precision threshold, violating HMC detailed balance @bourabee2018geometric. In parallel single-precision random number generation, scaling a 32-bit integer by $2^(-32)$ rounds upper values near $2^(32) - 1$ to $1.0$ in binary32, yielding $infinity$ under inverse-CDF transforms.

@tab:taxonomy summarizes these failure classes, their exact binary64 thresholds, and the stabilized replacements proved in Sections 3--5.

#figure(
  tab[
    #table(
      columns: (1.20fr, 1.30fr, 1.05fr, 1.45fr, 0.70fr),
      align: (left, left, left, left, center),
      table.hline(stroke: 1pt),
      table.header([*Failure Class*], [*Textbook Expression*], [*Binary64 Threshold*], [*Stabilized Replacement*], [*Result*]),
      table.hline(stroke: 0.5pt),
      [Squaring overflow], [$ln(1 + z^2 / nu)$], [$|z| > 1.34 times 10^(154)$], [$2 ln|z| - ln nu + ln(1 + (sqrt(nu) / abs(z))^2)$], [Thm 2],
      [Tail underflow], [$ln(ln(1 + e^x))$], [$x < -745$ ($e^x -> 0$)], [$x$ for $x < -37$; $ln x$ for $x > 37$], [Thm 1],
      [Link cancellation], [$1/2 + arctan(x)/pi$], [$x < -1$ (zero at $-10^(16)$)], [$arctan(-1/x)/pi$ for $x < -1$], [Thm 2],
      [SIMD subnormal flush], [SIMD $exp(-|x|)$ in $softplus$], [$x in (-744.4, -708.4)$], [IR-layer scalar $exp(x)$ fix-up for $x < -700$], [Thm 2],
      [Adjoint overflow], [$macron(b) <- macron(b) - g a / b^2$], [$|b| > 1.34 times 10^(154)$ or $< 10^(-154)$], [$t = g / b$; $macron(a) <- macron(a) + t$; $macron(b) <- macron(b) - t (a/b)$], [Thm 2],
      [Curvature explosion], [$x_k = x_(k-1) + e^(u_k)$], [$u_k >> 1$ ($e^(2u_k)$ Hessian)], [Mean-centered `OrderedSoftplus` ($<= 1/4$)], [Thm 3],
      [Cholesky cancellation], [$sqrt(1 - tanh^2 u)$], [$|u| > 19.1$ ($tanh -> 1$)], [$sech(u)$ prefix + division-free VJP], [Thm 4],
      [HVP tail cancellation], [$-r(x + r)$ for $(ln Phi)''$], [$|x| > 30$], [$-1 + x^(-2) - 6x^(-4) + 50x^(-6)$], [Prop 1],
      [Precision gate / RNG], [Init-gated $F$; $w dot 2^(-32)$], [Crossing $q = 0$; $w approx 2^(32)$], [Position-only $F$; $(2k+1)/2^(24)$], [Thm 5],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Taxonomy of IEEE-754 binary64 and binary32 failure modes in gradient-based probabilistic inference, their numerical onset thresholds, and the stabilized constructions established in this paper.],
) <tab:taxonomy>

== Herbie-guided synthesis and Lean 4 verification pipeline

Stabilizing a probabilistic kernel requires two kinds of assurance that no single tool provides alone: (1) *mathematical exactness* over $RR$, showing that every branch rewrite, bijector inverse, log-Jacobian, and AD derivative rule matches the target density with controlled asymptotic truncation error; and (2) *finite-precision accuracy*, checking that IEEE-754 rounding, subnormal thresholds, signed zeros, and non-finite inputs behave cleanly at runtime.

We decouple these concerns into the three-stage pipeline shown in @fig:pipeline and Algorithm 1. Stage 1 runs automated floating-point error discovery (Herbie @panchekha2015herbie plus high-precision sampling across extreme regimes $[-10^(150), 10^(150)]$ and subnormal bands $[-750, -700]$) to locate bit-loss regions and propose algebraically equivalent branch rewrites and crossovers. Stage 2 formalizes each rewrite in Lean 4 against Mathlib @demoura2021lean4 @mathlib2020lean, proving exact real-value equivalence on every branch domain, strict open-interval range invariants, first-derivative identity across branch boundaries, global curvature bounds, Fréchet Jacobian determinants, and quantitative asymptotic truncation bounds. Stage 3 audits the compiled binary64 implementation using three checks: (i) an exhaustive 23-value IEEE-754 edge-value differential matrix covering portable/AVX2+FMA vectorized kernels, scalar IR, forward-over-reverse HVP, and a reference interpreter (using mixed slices throughout, plus 8-wide homogeneous SIMD blocks for value-only unary kernels and `hypot`); (ii) 60-digit `mpmath` reference tables; and (iii) per-coordinate ULP resolution arbitration during runtime oracle certification.

#figure(
  {
    set text(size: 8.4pt)
    set par(justify: false)
    let stage1 = [
      *Stage 1: Automated Discovery*\
      Herbie error localization & regime splitting; high-precision tail sweeps over $[-10^(150), 10^(150)]$ and $[-750, -700]$.\
      _Output:_ Candidate branch rewrites & crossover thresholds.
    ]
    let stage2 = [
      *Stage 2: Lean 4 Proof ($RR$)*\
      Standard axioms only; zero `sorry`. Exact value, strict range, AD derivative, Fréchet Jacobian, curvature cap, and tail error bounds.\
      _Output:_ Machine-checked real-analytic certificate.
    ]
    let stage3 = [
      *Stage 3: IEEE-754 & Oracle Audit*\
      23-value IEEE-754 edge matrix (mixed & 8-wide SIMD), 60-digit `mpmath` reference tables, HVP parity, and per-coordinate ULP oracle arbitration.\
      _Output:_ Verified binary64 kernel contract.
    ]
    context if target() == "html" {
      table(
        columns: (1fr, 1fr, 1fr),
        stroke: 0.6pt + luma(180),
        inset: 8pt,
        stage1, stage2, stage3,
      )
    } else {
      grid(
        columns: (1fr, auto, 1fr, auto, 1fr),
        column-gutter: 6pt,
        align: horizon,
        rect(width: 100%, inset: 8pt, radius: 3pt, fill: rgb("#f3f6fb"), stroke: 0.8pt + rgb("#2c5282"), stage1),
        text(size: 13pt, weight: "bold", fill: rgb("#2c5282"))[$->$],
        rect(width: 100%, inset: 8pt, radius: 3pt, fill: rgb("#f2f9f5"), stroke: 0.8pt + rgb("#2f6f4e"), stage2),
        text(size: 13pt, weight: "bold", fill: rgb("#2f6f4e"))[$->$],
        rect(width: 100%, inset: 8pt, radius: 3pt, fill: rgb("#fdf7f0"), stroke: 0.8pt + rgb("#9c4221"), stage3),
      )
    }
  },
  caption: [Three-stage synthesis, mechanized proof, and high-precision auditing pipeline. Real-algebraic equivalence, derivative preservation, and asymptotic truncation bounds are proved symbolically in Lean 4; machine-level IEEE-754 rounding, subnormal survival, and edge semantics are audited via the 23-value edge matrix and 60-digit `mpmath` reference tables.],
) <fig:pipeline>

#algorithm(title: "Synthesis–Verification–Audit Pipeline for PPL Kernels")[
  *Input:* Target mathematical specification $f : Omega -> RR^m$ (log-density primitive, bijector, or AD rule), domain $Omega$, ULP tolerance $tau$.
  *Output:* Stabilized binary64 implementation with Lean 4 real-analytic proof and 60-digit `mpmath` audit receipt.
  + *Error localization:* Sample $f$ across bulk, extreme tails ($|x| in [10, 10^(150)]$), subnormal bands ($x in [-750, -700]$), and constraint boundaries; compare textbook binary64 evaluation against 60-digit `mpmath` reference values to locate overflow, underflow, and cancellation regimes.
  + *Rewrite synthesis:* Apply Herbie-guided algebraic refactoring, reciprocal scaling, log-space lifting, or asymptotic expansion to partition $Omega = union.big_r Omega_r$ with candidate branch formulas $f_r$ and crossovers.
  + *Mechanized proof in Lean 4:* Prove (i) exact equivalence $f_r (x) = f(x)$ on $Omega_r$ (or explicit truncation bound $|f_r (x) - f(x)| <= B_r (x)$ for asymptotic branches), (ii) strict open-range preservation, (iii) matching first (and where needed second) derivatives across AD tapes, and (iv) for bijectors, global invertibility, Fréchet Jacobian determinant, and curvature bounds. Audit all declarations against standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
  + *High-precision and AD contract audit:* Verify worst-case ULP/relative error $<= tau$ against 60-digit `mpmath` reference tables across dense grids, crossover neighborhoods, subnormal bands, and special values ($plus.minus 0$, $plus.minus infinity$, NaN); verify forward/reverse AD and HVP consistency.
]

#remark(title: "Per-coordinate ULP resolution arbitration for floating-point oracle certification")[
  When certifying a compiled density and gradient $(ell_C, g_C)$ against a reference oracle $(ell_O, g_O)$ at probe points $x in RR^D$, global norm tolerances allow a single large-magnitude gradient coordinate to mask a bug on a smaller coordinate. To prevent masking without triggering false rejections from binary64 rounding, our certification arbitrator separates *concrete contradictions* from *unresolved gradient probes* under directional Richardson checks. A log-density discrepancy counts as a contradiction only when it exceeds *both* the value tolerance $"LP_TOL" = 10^(-4)$ *and* the stencil rounding allowance $64 u |ell|$ (32 ULPs, where $u = 2^(-53)$ is binary64 unit roundoff); the arbitrator also flags directional slope contradictions. Pre-run certification may still excuse value or support rounding under its dedicated rounding rule, while post-run auditing admits no excuses. A gradient probe is excused only when log-densities trigger no value contradiction, directional arbitration remains unresolved, and every coordinate's excess gradient residual beyond its own per-coordinate ULP resolution bound,
  $ r_i = max(0, |g_(O, i) - g_(C, i)| - 16 u (1 + ln max(1, |g_i|)) |g_i|), wide |g_i| := max(|g_(O, i)|, |g_(C, i)|), $ <eq:ulp_arb>
  yields a reference-scale linearized log-density shift within $"LP_TOL"$. Contradiction checks take strict precedence over unresolved-probe excuses on both sides of every symmetric stencil.
]

#remark(title: "Explicit trust boundary between real proofs and floating-point execution")[
  Every theorem in Sections 3--5 is proved over the exact real numbers $RR$ (and $NN$ for bit-level uniform indexing in Theorem 5). A real-valued proof of $sech(u) > 0$ does not imply that binary64 `sech(u)` is nonzero for $|u| > 745$, where the true value falls below $2^(-1074)$ and underflows to zero. Separating real-analytic exactness (Stage 2) from IEEE-754 rounding and subnormal behavior (Stage 3) avoids both overclaiming and the brittleness of proving bit-exact rounding for composite probabilistic expressions.
]

= Machine-Checked Stabilized Log-Density, Link, and Reverse-Mode Kernels

We first establish sharp quantitative asymptotic bounds for `log_softplus` and then prove exact value, range, and derivative equivalence across our stabilized heavy-tail, link, log-space, subnormal, and reverse-mode division primitives. Throughout, let $softplus(x) := ln(1 + e^x)$ and $sigma(x) := (1 + e^(-x))^(-1)$.

== Sharp asymptotic tail bounds for `log_softplus`

Log-scale parameters mapped through softplus require evaluating $ln(softplus(x)) = ln(ln(1 + e^x))$, for example in log-density Jacobians and positive-parameter priors. Directly calling `softplus(x).ln()` underflows to `0.0.ln()` $= -infinity$ whenever $x < -745$ and overflows $e^x$ for large positive $x$ if `softplus` is not shifted. Asymptotically, $ln(softplus(x)) -> x$ as $x -> -infinity$ and $ln(softplus(x)) -> ln x$ as $x -> +infinity$. Choosing the branch cutoff $|x| > 37$ requires proving that the truncation error lies strictly below binary64 machine epsilon.

#theorem(title: "Sharp asymptotic tail bounds for log_softplus")[
  For every $x in RR$, let $softplus(x) = ln(1 + e^x)$. Then:
  (i) *Exact decomposition and ratio range:*
  $ ln(softplus(x)) = x + ln((ln(1 + e^x)) / e^x), wide 1 - e^x / 2 <= (ln(1 + e^x)) / e^x < 1. $ <eq:logsp_split>
  (ii) *Negative-tail bound:* Whenever $e^x < 2$ (in particular, for all $x <= 0$),
  $ ln(1 - e^x / 2) <= ln(softplus(x)) - x < 0. $ <eq:logsp_neg>
  At $x < -37$, $e^x / 2 < 4.27 times 10^(-17)$, so the absolute truncation error of returning $x$ is strictly less than $4.3 times 10^(-17)$ and the relative error $abs(ln(softplus(x)) - x) / abs(x)$ is strictly less than $1.2 times 10^(-18) < 0.01 epsilon_"mach"$.
  (iii) *Positive-tail bound:* For every $x > 0$,
  $ 0 < ln(softplus(x)) - ln x <= e^(-x) / x. $ <eq:logsp_pos>
  At $x > 37$, $e^(-x) / x < 2.31 times 10^(-18) < 2.4 times 10^(-18)$ (relative error $< 6.4 times 10^(-19)$), justifying returning $ln x$ in binary64.
]

#proof[
  For part (i), since $e^x > 0$ and $ln(1 + e^x) > 0$, the logarithm quotient rule gives $ln(softplus(x)) = ln(e^x dot ln(1 + e^x) / e^x) = x + ln(ln(1 + e^x) / e^x)$. To bound the ratio from above, strict concavity of $ln$ implies $ln(1 + t) < t$ for all $t > 0$, so $ln(1 + e^x) / e^x < 1$. For the lower bound, consider $f(u) := ln(1 + u) - (u - u^2 / 2)$ on $[0, infinity)$. Then $f(0) = 0$ and
  $ f'(u) = 1 / (1 + u) - (1 - u) = u^2 / (1 + u) >= 0 wide (u >= 0). $
  Hence $f$ is nondecreasing on $[0, infinity)$, so $t - t^2 / 2 <= ln(1 + t)$ for all $t >= 0$. Substituting $t = e^x > 0$ and dividing by $e^x$ yields $1 - e^x / 2 <= ln(1 + e^x) / e^x$.

  For part (ii), when $e^x < 2$ we have $0 < 1 - e^x / 2 <= ln(1 + e^x) / e^x < 1$. Taking logarithms preserves these inequalities and gives @eq:logsp_neg via @eq:logsp_split. For $x < -37$, $t := e^x / 2 < e^(-37) / 2 approx 4.2665 times 10^(-17)$, and since $-ln(1 - t) <= t / (1 - t)$ for $t in (0, 1)$, $|ln(softplus(x)) - x| <= -ln(1 - t) < 4.3 times 10^(-17)$. Dividing by $|x| > 37$ gives relative error $< 1.16 times 10^(-18) < 1.2 times 10^(-18)$.

  For part (iii), let $x > 0$. Using the shift identity $softplus(x) = x + ln(1 + e^(-x))$ and $ln(1 + e^(-x)) > 0$, we obtain $softplus(x) > x > 0$, so $ln(softplus(x)) - ln x > 0$. Applying $ln(1 + u) <= u$ twice (for $u > 0$) yields
  $ ln(softplus(x)) - ln x = ln(1 + (ln(1 + e^(-x))) / x) <= (ln(1 + e^(-x))) / x <= e^(-x) / x. $
  Because $u |-> e^(-u) / u$ is strictly decreasing on $(0, infinity)$, for all $x > 37$ we obtain $e^(-x) / x < e^(-37) / 37 approx 2.3062 times 10^(-18) < 2.4 times 10^(-18)$.
]

Evaluating `log_softplus(x)` as $x$ for $x < -37$, $ln x$ for $x > 37$, and $ln(softplus(x))$ on $[-37, 37]$ therefore stays finite across $(-infinity, +infinity)$ with zero subnormal underflow and sub-ULP mathematical truncation error at both cutoffs.

== Stabilized heavy-tail, link, log-space, subnormal, and division kernels

We now establish exact real-algebraic equivalences, strict range preservation, and exact derivative agreement across the remaining kernel families.

#theorem(title: "Exact value, range, and derivative equivalence for stabilized kernels")[
  The following stabilized kernel identities hold identically over $RR$ on their respective domains and preserve exact first derivatives across AD tapes:
  + *Cauchy and Student-$t$ reciprocal-scaled `log1p`:* For every $z != 0$ and $nu > 0$,
    $ ln(1 + z^2) = 2 ln|z| + ln(1 + (1 / abs(z))^2), $ <eq:cauchy_large>
    $ ln(1 + z^2 / nu) = ln(1 + (z / sqrt(nu))^2) = 2 ln|z| - ln nu + ln(1 + (sqrt(nu) / abs(z))^2). $ <eq:studentt_large>
    Forming $1 / abs(z)$ (respectively $sqrt(nu) / abs(z)$) *before* squaring eliminates intermediate $z^2$ overflow for all $|z| > 1.34 times 10^(154)$. The derivatives also agree identically for all $z != 0$:
    $ dif / (dif z) ln(1 + z^2 / nu) = ((2 z) / nu) / (1 + z^2 / nu) = (2 / z) / (1 + (sqrt(nu) / abs(z))^2). $ <eq:studentt_deriv>
  + *Negative-tail `cauchit_inv`:* Let $cauchitInv(x) := 1/2 + arctan(x)/pi$. For all $x < 0$,
    $ cauchitInv(x) = (arctan(-1/x)) / pi in (0, 1/2), $ <eq:cauchit_neg>
    and for all $x > 0$, $1 - cauchitInv(x) = arctan(1/x)/pi$. Across all $x in RR$, $cauchitInv(x) in (0, 1)$, and on $(-infinity, 0)$ the rewrite in @eq:cauchit_neg has exact derivative
    $ dif / (dif x) ((arctan(-1/x)) / pi) = 1 / (pi (1 + x^2)) = cauchitInv'(x). $ <eq:cauchit_deriv>
  + *Cancellation-free `log_sigmoid`:* For all $x in RR$,
    $ ln sigma(x) = -softplus(-x) = x - softplus(x), wide dif / (dif x) (-softplus(-x)) = sigma(-x) = 1 - sigma(x). $ <eq:log_sigmoid>
  + *Mächler-branched log-space Kumaraswamy inverse CDF and log-PDF tail:* Define $logDiffExp(a, b) := ln(e^a - e^b)$ for $b < a$. Both Mächler branches agree identically for all $b < a$:
    $ logDiffExp(a, b) = a + ln(-expm1(b - a)) = a + log1p(-e^(b - a)). $ <eq:maechler>
    For all $u in (0, 1)$ and $a, b > 0$, the Kumaraswamy inverse CDF @kumaraswamy1980generalized satisfies
    $ (1 - (1 - u)^(1/b))^(1/a) = exp((logDiffExp(0, ln(1 - u) / b)) / a) in (0, 1), $ <eq:kumar_icdf>
    and for all $y in (0, 1)$ and $a > 0$, its log-PDF tail satisfies $ln(1 - y^a) = logDiffExp(0, a ln y)$.
  + *Subnormal-preserving `softplus` and `sigmoid`:* For all $x in RR$,
    $ softplus(x) = max(x, 0) + log1p(e^(-|x|)), wide sigma(x) = cases( (1 + e^(-x))^(-1) & "if " x > 0, e^x / (1 + e^x) & "if " x <= 0, ) $ <eq:sp_sig_split>
    with nonpositive exponent $-|x| <= 0$. For $x < 0$, both $softplus(x)$ and $sigma(x)$ satisfy $0 < 1 - softplus(x)/e^x <= e^x / 2$ and $0 < 1 - sigma(x)/e^x <= e^x$. At $x < -700$, $e^x < 10^(-304)$, so routing $x < -700$ through an IR-layer scalar IEEE-754 `exp(x)` fix-up preserves subnormal outputs across $(-744.44, -708.40)$ that raw vectorized `vmath` `exp` flushes to zero; unguarded direct `vmath` calls, such as fused MLPs, still flush this subnormal band.
  + *Overflow-safe reverse-mode division adjoint:* For $q = a / b$ ($b != 0$) and incoming cotangent $g in RR$, defining $t := g / b$ yields
    $ macron(a) = t = g / b, wide macron(b) = -t dot q = -(g / b) dot (a / b) = -(g a) / b^2, $ <eq:div_adj>
    agreeing identically with the textbook quotient adjoint while avoiding intermediate $b^2$ overflow or underflow whenever $g / b$ and $a / b$ are finite.
  + *Exact $plus.minus infinity$/NaN-parity SIMD `log_add_exp` and `log1p`-shifted `log_sum_exp`:* For $a, b in RR$, setting $w = bb(1)_(a > b)$, $"hi" = max(a, b)$, $"lo" = min(a, b)$, and $e = exp("lo" - "hi")$ gives $logAddExp(a, b) = "hi" + log1p(e)$ with partials $partial_a = (1 + e)^(-1)$ if $a > b$ else $e / (1 + e)$ (and symmetrically for $partial_b$). In binary64, two explicit gates enforce exact IEEE-754 parity between portable scalar loops, AVX2+FMA vectorized loops, and scalar IR across all $plus.minus infinity$ and NaN combinations: setting $e = 0$ only when $"lo" = -infinity$ and $"hi"$ is not NaN, and setting the primal output to $+infinity$ when $"hi" = "lo" = +infinity$ while leaving partials NaN. For multi-term $logSumExp(x_1, dots, x_n)$ with maximal index $m_* = arg max_i x_i$ and $m = x_(m_*)$, excluding $m_*$ from the residual sum gives
    $ logSumExp(x_1, dots, x_n) = m + log1p(sum_(i != m_*) exp(x_i - m)), $ <eq:lse_ln1p>
    preventing $+1.0$ absorption in `ln(1 + s)` when secondary mixture weights are subnormal (e.g., $p = 10^(-308)$).
]

#proof[
  *(1)* For $z != 0$ and $nu > 0$, $(z / sqrt(nu))^2 = z^2 / nu$ and $(sqrt(nu) / abs(z))^2 = nu / z^2$. Factoring $1 + z^2 / nu = (z^2 / nu)(1 + nu / z^2)$ with both factors positive gives
  $ ln(1 + z^2 / nu) = ln(z^2) - ln nu + ln(1 + nu / z^2) = 2 ln|z| - ln nu + ln(1 + (sqrt(nu) / abs(z))^2), $
  and setting $nu = 1$ yields @eq:cauchy_large. Forming $t = sqrt(nu) \/ abs(z)$ before squaring avoids evaluating $z^2$ (unlike writing $nu \/ z^2$ directly, which still overflows $z^2$ when $|z| > 1.34 times 10^(154)$). Differentiating $ln(1 + z^2 \/ nu)$ directly and dividing numerator and denominator by $z^2 \/ nu > 0$ yields
  #math.equation(block: true, numbering: none)[$ ((2 z) \/ nu) / (1 + z^2 \/ nu) = (2 \/ z) / (1 + nu \/ z^2) = (2 \/ z) / (1 + (sqrt(nu) \/ abs(z))^2). $]
  Directly differentiating the right-hand side of @eq:studentt_large produces $2 \/ z - (2 nu \/ z^3) \/ (1 + nu \/ z^2) = (2 \/ z) \/ (1 + nu \/ z^2)$ (Appendix A).

  *(2)* For $x > 0$, $0 < arctan(x) < pi/2$, so $pi/2 - arctan(x) in (0, pi/2)$ and $tan(pi/2 - arctan(x)) = cot(arctan(x)) = 1/x$, giving $arctan(x) + arctan(1/x) = pi/2$. By oddness of $arctan$, for $x < 0$ we get $arctan(x) + arctan(1/x) = -pi/2$. Dividing by $pi$ and using $arctan(-1/x) = -arctan(1/x)$ yields $1/2 + arctan(x)/pi = arctan(-1/x)/pi$, which lies in $(0, 1/2)$ since $-1/x > 0$. By the chain rule,
  $ dif / (dif x) ((arctan(-1/x)) / pi) = 1 / pi dot 1 / (1 + (-1/x)^2) dot 1 / x^2 = 1 / (pi (1 + x^2)) = cauchitInv'(x). $

  *(3)* The shift identity $softplus(x) = ln(e^x (e^(-x) + 1)) = x + softplus(-x)$ rearranges to $-softplus(-x) = x - softplus(x)$, while $ln sigma(x) = ln((1 + e^(-x))^(-1)) = -softplus(-x)$. Differentiating gives $(-softplus(-x))' = e^(-x)/(1 + e^(-x)) = (1 + e^x)^(-1) = sigma(-x) = 1 - sigma(x)$.

  *(4)* For $b < a$, $b - a < 0$ implies $e^(b - a) < 1$ and $-expm1(b - a) = 1 - e^(b - a) > 0$. Factoring $e^a - e^b = e^a (1 - e^(b - a))$ gives $logDiffExp(a, b) = a + ln(-expm1(b - a)) = a + log1p(-e^(b - a))$, matching Mächler's @maechler2012accurately optimal crossover at $b - a = -ln 2$. For $u in (0, 1)$ and $a, b > 0$, $ln(1 - u)/b < 0$, so $(1 - u)^(1/b) = exp(ln(1 - u)/b) in (0, 1)$ and $1 - (1 - u)^(1/b) = exp(logDiffExp(0, ln(1 - u)/b)) in (0, 1)$; raising to $1/a > 0$ gives @eq:kumar_icdf strictly inside $(0, 1)$. Setting $y^a = exp(a ln y)$ similarly yields $ln(1 - y^a) = logDiffExp(0, a ln y)$.

  *(5)* For $x >= 0$, @eq:sp_sig_split reduces to $x + log1p(e^(-x)) = softplus(x)$; for $x < 0$, it reduces to $log1p(e^x) = softplus(x)$. From Theorem 1(i), $0 < 1 - softplus(x)/e^x <= e^x / 2$, and $1 - sigma(x)/e^x = 1 - (1 + e^x)^(-1) = e^x / (1 + e^x) < e^x$. At $x < -700$, $e^x < 9.9 times 10^(-305) << epsilon_"mach"$, so $exp(x)$ equals both $softplus(x)$ and $sigma(x)$ to full binary64 precision while avoiding SIMD subnormal flushing below $-708$.

  *(6)* Algebraic rearrangement gives $-(g/b)(a/b) = -g a / b^2$ for all $b != 0$.

  *(7)* For finite $a, b in RR$, factoring $e^a + e^b = e^("hi")(1 + e^("lo" - "hi"))$ gives $logAddExp(a, b) = "hi" + log1p(e)$, with partial derivatives $(1 + e)^(-1)$ and $e / (1 + e)$ summing to $1$. Similarly, factoring out $e^m$,
  #math.equation(block: true, numbering: none)[$ sum_(i=1)^n e^(x_i) = e^m (1 + sum_(i != m_*) e^(x_i - m)), $]
  yields @eq:lse_ln1p identically over $RR$, while isolating the $1$ inside `log1p` preserves full significand precision whenever $sum_(i != m_*) e^(x_i - m) << epsilon_"mach"$.
]

#figure(
  tab[
    #table(
      columns: (1.05fr, 1.50fr, 0.90fr, 1.55fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Kernel*], [*Stabilized Branch Formula*], [*Cutoff*], [*Proven Property & Verification*]),
      table.hline(stroke: 0.5pt),
      [`log_softplus`], [$x$ (neg), $ln x$ (pos), $ln(softplus(x))$ (mid)], [$|x| > 37$], [Symbolic bounds (Lean 4); $< 4.3 times 10^(-17)$ / $< 2.4 times 10^(-18)$ (analytic)],
      [`log1p_sq`], [$2 ln|z| + log1p((1 / abs(z))^2)$], [$|z| > 10^(50)$], [Exact value & deriv; avoids $z^2$ overflow (Lean 4)],
      [`log1p_sq_div`], [$2 ln|z| - ln nu + log1p((sqrt(nu) / abs(z))^2)$], [$|z| > 10^(50) sqrt(nu)$], [Exact value & deriv; avoids $z^2$ overflow (Lean 4)],
      [`cauchit_inv`], [$arctan(-1/x)/pi$], [$x < -1$], [Exact value, $(0, 1)$ range, exact deriv (Lean 4)],
      [`log_sigmoid`], [$-softplus(-x)$], [Global], [Exact $= x - softplus(x)$, deriv $sigma(-x)$ (Lean 4)],
      [`kumaraswamy_icdf`], [$exp(logDiffExp(0, ln(1 - u)/b)/a)$], [$d > -ln 2$], [Exact value, strict $(0, 1)$ range, Mächler split (Lean 4)],
      [`softplus`/`sigmoid`], [$max(x, 0) + log1p(e^(-|x|))$; IR scalar $e^x$ fix-up], [$x < -700$], [Nonpos. exponent; subnormal error $< e^x$ (Lean 4)],
      [`Div` reverse AD], [$t = g/b$; $macron(a) <- macron(a) + t$; $macron(b) <- macron(b) - t dot (a/b)$], [Global], [Exact $-g a / b^2$ without forming $b^2$ (analytic)],
      [`log_add_exp` SIMD], [$"hi" + log1p(e)$ with $plus.minus infinity$/NaN gates], [Global], [Value identity (Lean 4); partials (analytic); edge parity (audit)],
      [`log_sum_exp`], [$m + log1p(sum_(i != m_*) exp(x_i - m))$], [Global], [Argmax-excluded identity (analytic; general shift in Lean 4 SBI)],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Summary of stabilized scalar, vectorized, and reverse-mode kernels, branch cutoffs, and verified properties and their proof status.],
) <tab:kernels>

= Curvature-Bounded and Tail-Stable Constrained Bijectors

Gradient-based samplers evolve in unconstrained Euclidean space $RR^d$ and push draws forward through a smooth diffeomorphism $T : RR^d -> Theta$ onto a constrained parameter manifold $Theta$, adding the change-of-variables log-Jacobian $ln |det D T(u)|$ to the target log-density @stan2026reference @dillon2017tensorflow. Numerical instability in $T$ or its derivatives degrades sampling just as severely as instability in the likelihood.

== Mean-centered `OrderedSoftplus` bijector

Standard PPLs map unconstrained vectors $u in RR^(n+1)$ to strictly increasing vectors $x_0 < x_1 < dots < x_n$ via the exponential ordered transform `OrderedExp` @stan2026reference:
$ x_0 = u_0, wide x_k = x_(k-1) + exp(u_k) quad (k = 1, dots, n), wide ln|det D T_"exp" (u)| = sum_(k=1)^n u_k. $
This transform has two geometric pathologies. First, anchoring at $x_0 = u_0$ is asymmetric: perturbing $u_0$ shifts the entire vector uniformly while perturbing $u_1$ shifts $x_1, dots, x_n$ and leaves $x_0$ fixed. Second, and more damaging for HMC/NUTS, the increment map $u_k |-> e^(u_k)$ has unbounded first and second derivatives: when a likelihood pins an upper gap $x_k - x_(k-1) approx Delta >> 1$ (common in ordinal regression cutpoints, HMM ordered state means, and ordered mixture locations), a Gaussian-like penalty $-1/(2 s^2)(x_k - mu_k)^2$ pulls back to a curvature term scaling as $s^(-2) e^(2 u_k)$. Even moderate gaps ($Delta = 15$, $u_k approx 2.7$) amplify local curvature by a factor of $e^(5.4) approx 220$, and larger excursions trigger leapfrog divergences.

To eliminate both pathologies, we replace exponential gaps with softplus gaps and center the cumulative increments symmetrically around the mean $u_0$:
$ c_0 = 0, wide c_k = sum_(j=1)^k softplus(u_j) quad (1 <= k <= n), wide T(u)_k = u_0 + c_k - 1 / (n + 1) sum_(m=0)^n c_m. $ <eq:ord_softplus>

#theorem(title: "Mean-centered OrderedSoftplus bijection, unimodular Jacobian, and uniform curvature cap")[
  For every $n in NN$, let $T : RR^(n+1) -> RR^(n+1)$ be defined by @eq:ord_softplus. Then:
  + *Global $C^infinity$ bijection and mean preservation:* $T$ maps $RR^(n+1)$ bijectively onto the open cone $cal(O)_(n+1) = {x in RR^(n+1) : x_0 < x_1 < dots < x_n}$, satisfies $1/(n+1) sum_(k=0)^n T(u)_k = u_0$ and $T(u)_k - T(u)_(k-1) = softplus(u_k)$ for all $k >= 1$, and admits the explicit two-sided inverse $T^(-1) : cal(O)_(n+1) -> RR^(n+1)$ given by
    $ (T^(-1)(x))_0 &= 1 / (n + 1) sum_(m=0)^n x_m, \
      (T^(-1)(x))_j &= softplus^(-1)(x_j - x_(j-1)) = ln(e^(x_j - x_(j-1)) - 1) quad (j >= 1). $ <eq:ord_softplus_inv>
  + *Unimodular linear factorization:* $T(u) = C_"center" g(u)$, where $g(u)_0 = u_0$, $g(u)_j = softplus(u_j)$ for $j >= 1$, and $C_"center" in RR^((n+1) times (n+1))$ has entries
    $ (C_"center")_(i, j) = cases( 1 & "if " j = 0, bb(1)_(j <= i) - (n + 1 - j) / (n + 1) & "if " j >= 1, ) $ <eq:ord_center_mat>
    satisfying $det C_"center" = 1$.
  + *Exact Fréchet derivative and overflow-free log-Jacobian:* At every $u in RR^(n+1)$, $T$ is Fréchet differentiable with matrix representation $D T(u) = C_"center" diag(1, sigma(u_1), dots, sigma(u_n))$, determinant $det D T(u) = product_(j=1)^n sigma(u_j) > 0$, and exact log-absolute-determinant
    $ ln |det D T(u)| = -sum_(j=1)^n softplus(-u_j). $ <eq:ord_softplus_logjac>
  + *Global 1-Lipschitz increments and uniform curvature cap:* Each increment map satisfies $0 < softplus'(u_j) = sigma(u_j) < 1$ (globally 1-Lipschitz) and
    $ 0 < softplus''(u_j) = sigma(u_j)(1 - sigma(u_j)) <= 1 / 4 wide forall u_j in RR. $ <eq:ord_curvature_cap>
]

#proof[
  *(1)* Because $softplus(u_j) > 0$ for all $u_j in RR$ and the mean-centering shift is independent of $k$, $T(u)_k - T(u)_(k-1) = c_k - c_(k-1) = softplus(u_k) > 0$, so $T(u) in cal(O)_(n+1)$. Summing @eq:ord_softplus over $k = 0, dots, n$ cancels $sum_k c_k$ against $(n+1) dot (sum_m c_m) \/ (n+1)$, leaving $(n+1) u_0$, hence the mean is $u_0$. Because $softplus(softplus^(-1)(d)) = d$ for $d > 0$ and $softplus^(-1)(softplus(u)) = u$ for $u in RR$, direct substitution verifies $T^(-1)(T(u)) = u$. Conversely, for $x in cal(O)_(n+1)$ with mean $macron(x) := 1/(n+1) sum_(m=0)^n x_m$, induction on $k$ gives $c_k (T^(-1)(x)) = x_k - x_0$, so $sum_m c_m = (sum_m x_m) - (n+1) x_0$ and $T(T^(-1)(x))_k = macron(x) + (x_k - x_0) - (macron(x) - x_0) = x_k$.

  *(2)* Swapping the order of summation in $sum_(m=0)^n c_m$ shows that each $softplus(u_j)$ ($j >= 1$) appears in $c_m$ for the $n + 1 - j$ indices $m in {j, dots, n}$, so $sum_(m=0)^n c_m = sum_(j=1)^n (n + 1 - j) softplus(u_j)$. Substituting into @eq:ord_softplus yields $T(u) = C_"center" g(u)$. To compute $det C_"center"$, let $E in RR^((n+1) times (n+1))$ be the unit lower-triangular first-difference matrix with row $0$ equal to $e_0^top$ and row $i >= 1$ equal to $e_i^top - e_(i-1)^top$. Clearly $det E = 1$. For $i >= 1$,
  $ (E C_"center")_(i, j) = (C_"center")_(i, j) - (C_"center")_(i-1, j) = cases( 0 & "if " j = 0, bb(1)_(j = i) & "if " j >= 1, ) $
  while row $0$ has $(E C_"center")_(0, 0) = 1$. Thus $E C_"center"$ is upper triangular with every diagonal entry equal to $1$, so $det(E C_"center") = 1$. By multiplicativity of determinants, $det C_"center" = det(E C_"center") / (det E) = 1$.

  *(3)* Since $g$ is componentwise differentiable with derivative $diag(1, sigma(u_1), dots, sigma(u_n))$ and $C_"center"$ is constant, the chain rule gives Fréchet derivative $D T(u) = C_"center" diag(1, sigma(u_1), dots, sigma(u_n))$. Therefore $det D T(u) = det C_"center" dot product_(j=1)^n sigma(u_j) = product_(j=1)^n sigma(u_j) > 0$. Applying $ln sigma(u_j) = -softplus(-u_j)$ (Theorem 2(3)) gives @eq:ord_softplus_logjac.

  *(4)* For every $u in RR$, $0 < sigma(u) < 1$ implies $softplus$ is globally 1-Lipschitz, and differentiating $sigma(u) = (1 + e^(-u))^(-1)$ gives $softplus''(u) = sigma(u)(1 - sigma(u))$. Completing the square yields $1/4 - sigma(u)(1 - sigma(u)) = (sigma(u) - 1/2)^2 >= 0$, proving @eq:ord_curvature_cap.
]

In floating-point evaluation, the inverse in @eq:ord_softplus_inv avoids overflow in $e^(Delta_j)$ by branching at $Delta_j > 20$: it computes $Delta_j + log1p(-e^(-Delta_j))$ for $Delta_j > 20$ and $ln(expm1(Delta_j))$ for $Delta_j <= 20$. The reverse-mode VJP accumulates the total cotangent sum $S = sum_(k=0)^n g_k$ and suffix sums $S_j = sum_(k=j)^n g_k$ with Neumaier compensated summation to prevent cancellation across large opposing cotangents, setting $macron(u)_0 = S$ and
$ macron(u)_j = (S_j - (n + 1 - j) / (n + 1) S) sigma(u_j) + alpha_"jac" dot sigma(-u_j) quad (j = 1, dots, n), $
where $alpha_"jac"$ is the Jacobian weight (typically $1$ for posterior sampling and $0$ for pure forward transforms). Compared with `OrderedExp`, where the pullback curvature grows as $e^(2 u_k) -> infinity$ for large gaps, `OrderedSoftplus` approaches an affine map ($sigma(u_j) -> 1$, $sigma'(u_j) -> 0$) for large gaps, preserving constant local Hessian geometry across arbitrarily wide cutpoint spacings.

== DAG-derived dependent triangular bijectors and multi-dimensional tail stability

Many econometric and statistical models impose parameter constraints whose bounds depend on earlier parameters, such as the GARCH(1,1) stationarity triangle $alpha in (0, 1), beta in (0, 1 - alpha)$, or live on structured manifolds such as correlation Cholesky factors, probability simplices, bounded intervals, and zero-sum contrast subspaces @stan2026reference @lewandowski2009generating @lancaster1965helmert @egozcue2003isometric.

#definition(title: "DAG topological dependence")[
  A bound function $g : RR^n -> RR$ *depends only on strictly earlier coordinates* than index $i in {0, dots, n - 1}$, written $"DependsOnlyOnEarlier"(i, g)$, if for all $u, v in RR^n$, $(forall k < i, u_k = v_k) => g(u) = g(v)$.
]

#theorem(title: "DAG-derived dependent triangular bijectors and multi-dimensional tail stability")[
  *(a) First-principles DAG triangularity.* Let $"lo"_i, "hi"_i : RR^n -> RR$ ($i = 0, dots, n - 1$) be Fréchet differentiable at $u in RR^n$ with $"lo"_i (u) < "hi"_i (u)$, and suppose $"DependsOnlyOnEarlier"(i, "lo"_i)$ and $"DependsOnlyOnEarlier"(i, "hi"_i)$ hold for every $i$. Define $F : RR^n -> RR^n$ by
  $ F(u)_i := "lo"_i (u) + ("hi"_i (u) - "lo"_i (u)) sigma(u_i). $ <eq:dep_interval>
  Then the Fréchet Jacobian matrix $J(u) = D F(u)$ is *provably lower triangular* ($J_(i,j)(u) = 0$ for all $i < j$) with strictly positive diagonal $J_(i,i)(u) = ("hi"_i (u) - "lo"_i (u)) sigma(u_i)(1 - sigma(u_i))$, yielding the exact tail-stable log-Jacobian
  $ ln |det D F(u)| = sum_(i=0)^(n-1) (ln("hi"_i (u) - "lo"_i (u)) - softplus(-u_i) - softplus(u_i)). $ <eq:dep_interval_logjac>
  In particular, for GARCH(1,1) stationarity $F_"GARCH" (u_0, u_1) = (sigma(u_0), (1 - sigma(u_0)) sigma(u_1))$, every $u in RR^2$ maps strictly into ${alpha > 0, beta > 0, alpha + beta < 1}$ with $det J = alpha(1 - alpha)^2 s(1 - s)$ ($alpha = sigma(u_0)$, $s = sigma(u_1)$) and
  $ ln |det D F_"GARCH" (u)| = -softplus(-u_0) - 2 softplus(u_0) - softplus(-u_1) - softplus(u_1). $ <eq:garch_logjac>

  *(b) Tail-stable multi-dimensional bijectors.* Over $RR$, the following stabilized formulations compute the exact constrained maps, inverses, and log-Jacobians without extreme-tail subtraction or diagonal division:
  + *`CholCorr` (LKJ correlation Cholesky factor):* Using $sech(u) := 2 e^(-|u|)/(1 + e^(-2|u|)) = sqrt(1 - tanh^2 u)$ and $logSech(u) := ln 2 - |u| - log1p(e^(-2|u|)) = ln sech(u)$, row $r >= 1$ is assembled from prefix products $s_c := product_(m < c) sech(u_(r,m))$ as $L_(r,c) = tanh(u_(r,c)) s_c$ ($c < r$) and $L_(r,r) = s_r > 0$. Every row has exact unit Euclidean norm $sum_(c < r) L_(r,c)^2 + L_(r,r)^2 = 1$, log-Jacobian contribution $(2 + r - 1 - c) logSech(u_(r,c))$, and division-free reverse-mode VJP step
    $ macron(u)_(r,c) = g_(r,c) s_c sech^2(u_(r,c)) - b_(c+1) s_c tanh(u_(r,c)) sech(u_(r,c)) - alpha_"jac" (2 + r - 1 - c) tanh(u_(r,c)), $ <eq:chol_vjp>
    where $b_(c+1)$ is the running cotangent of $s_(c+1)$ updated by $b_c = b_(c+1) sech(u_(r,c)) + g_(r,c) tanh(u_(r,c))$.
  + *Log-space stick-breaking `Simplex`:* For $u in RR^(K-1)$ with centered logits $z_k = u_k - ln(K - 1 - k)$, defining $ell_("stick", k) := -softplus(-z_k)$ and $ell_("rem", k) := sum_(j < k) (-softplus(z_j))$ yields strictly positive entries
    #math.equation(block: true, numbering: none)[$ x_k = exp(ell_("rem", k) + ell_("stick", k)) quad (k < K - 1), wide x_(K-1) = exp(sum_(j=0)^(K-2)(-softplus(z_j))), $]
    summing identically to $1$, subtraction-free log-difference inverse $z_k = ln x_k - ln(sum_(m > k) x_m)$, and collapsed log-Jacobian
    $ ln|det J_"simplex" (u)| = sum_(k=0)^(K-2) (ell_("stick", k) + (K - 1 - k)(-softplus(z_k))). $ <eq:simplex_logjac>
  + *Symmetric nearer-bound `Interval`:* For $a < b$, $a + (b - a) sigma(u) = b - (b - a) sigma(-u) in (a, b)$ measures offsets from the nearer endpoint, with log-Jacobian $ln(b - a) - softplus(-u) - softplus(u)$ and exact log-difference inverse $ln(x - a) - ln(b - x) = u$.
  + *Orthonormal Helmert `ZeroSum`:* Let $H_n in RR^(n times (n-1))$ have column $j$ ($0 <= j < n - 1$) equal to $((j+1)(j+2))^(-1\/2)$ in rows $0, dots, j$, $-(j+1)((j+1)(j+2))^(-1\/2)$ in row $j + 1$, and $0$ below @lancaster1965helmert. For every $u in RR^(n-1)$,
    #math.equation(block: true, numbering: none)[$ sum_(i=0)^(n-1) (H_n u)_i = 0, wide ||H_n u||_2^2 = ||u||_2^2, wide H_n^top H_n = I_(n-1), wide H_n^top (H_n u) = u, $]
    so the manifold volume factor is $det(H_n^top H_n)^(1\/2) = 1$ and $ln|det J_"zero_sum"| = 0$.
]

#proof[
  *(a)* Fix $i$ and any $j >= i$, and let $g$ satisfy $"DependsOnlyOnEarlier"(i, g)$ with Fréchet derivative $L$ at $u$. Consider the line $gamma(t) = u + t e_j$. For every $k < i$, $k < j$ implies $gamma(t)_k = u_k$, so $g(gamma(t)) = g(u)$ is constant in $t$. Differentiating at $t = 0$ yields $L(e_j) = (g compose gamma)'(0) = 0$. Differentiating @eq:dep_interval by the product and chain rules gives
  $ (D F(u) v)_i = D "lo"_i (u) v + sigma(u_i)(D "hi"_i (u) v - D "lo"_i (u) v) + ("hi"_i (u) - "lo"_i (u)) sigma(u_i)(1 - sigma(u_i)) v_i. $
  Evaluating at $v = e_j$ for $j > i$ zeroes both $D "lo"_i (u) e_j$ and $D "hi"_i (u) e_j$ as well as $(e_j)_i = 0$, proving $J_(i,j)(u) = 0$ (lower triangularity). Evaluating at $v = e_i$ zeroes $D "lo"_i (u) e_i$ and $D "hi"_i (u) e_i$, leaving $J_(i,i)(u) = ("hi"_i (u) - "lo"_i (u)) sigma(u_i)(1 - sigma(u_i)) > 0$. Since the determinant of a lower-triangular matrix is the product of its diagonal entries, taking logs and applying $ln sigma(u_i) = -softplus(-u_i)$ and $ln(1 - sigma(u_i)) = -softplus(u_i)$ gives @eq:dep_interval_logjac. Instantiating $"lo"_0 = 0, "hi"_0 = 1, "lo"_1 = 0, "hi"_1 (u) = 1 - sigma(u_0)$ yields @eq:garch_logjac and strict membership in the stationarity triangle.

  *(b)* We prove the core identities here and defer induction details for `ZeroSum` and index collapses to Appendix B. For `CholCorr`, $sech(u) = 2 e^(-|u|) \/ (1 + e^(-2|u|)) = 2 \/ (e^(|u|) + e^(-|u|)) = (cosh u)^(-1) > 0$, whence $sech^2(u) = 1 - tanh^2(u)$, $sqrt(1 - tanh^2 u) = sech(u)$, and $2 logSech(u) = ln(1 - tanh^2 u)$. The product identity
  #math.equation(block: true, numbering: none)[$ sum_(c < r) tanh^2(u_(r,c)) product_(m < c) (1 - tanh^2 u_(r,m)) + product_(m < r) (1 - tanh^2 u_(r,m)) = 1 $]
  establishes exact unit row norm. Differentiating $g_(r,c) (tanh(u) s_c) + b_(c+1)(s_c sech(u))$ with $tanh'(u) = sech^2(u)$ and $sech'(u) = -tanh(u) sech(u)$ proves @eq:chol_vjp without ever dividing by $s_c$ or $L_(r,r)$. For `Simplex`, $exp(ell_("stick", k)) = sigma(z_k)$ and $exp(-softplus(z_k)) = 1 - sigma(z_k)$, so the same ordered product identity proves $sum_(k=0)^(K-1) x_k = 1$, and $ell_("stick", k) - (-softplus(z_k)) = z_k$ verifies the log-difference inverse. For `Interval`, $1 - sigma(u) = sigma(-u)$ immediately gives $a + (b - a) sigma(u) = b - (b - a) sigma(-u)$, and $ln(x - a) - ln(b - x) = ln sigma(u) - ln sigma(-u) = u$. For `ZeroSum`, induction on $n$ proves $sum_i (H_n u)_i = 0$ and $||H_n u||_2^2 = ||u||_2^2$; polarization of the quadratic isometry gives $H_n^top H_n = I_(n-1)$ (Appendix B).
]

Two binary64 details complement Theorem 4(b). First, in `CholCorr`, $logSech(u) = ln 2 - |u| - log1p(e^(-2|u|))$ cancels near $u = 0$, so for $|u| < 0.5$ we switch to the algebraically equal $1/2 log1p(-tanh^2 u)$. For the `CholCorr` inverse, because $tanh(20)$ rounds to $1$, we sweep backward with the tail norm $t_c = hypot(t_(c+1), L_(r,c))$ (starting at $t_r = L_(r,r)$) and recover $u_(r,c) = asinh(L_(r,c) / t_(c+1))$; if $L_(r,c) / t_(c+1)$ overflows when $t_(c+1)$ is subnormal ($|u| in [710.5, 745.1]$), we switch to $sign(L_(r,c))(ln 2 + ln|L_(r,c)| - ln t_(c+1))$. Second, the `ZeroSum` inverse checks $sum_i x_i = 0$ with Neumaier compensated summation scaled by $4 n epsilon_"mach" max_i |x_i|$ so rounding noise does not reject large zero-sum vectors.

#figure(
  tab[
    #table(
      columns: (1.05fr, 1.15fr, 1.45fr, 1.35fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Bijector*], [*Target Domain*], [*Stabilized Log-Jacobian*], [*Eliminated Pathology*]),
      table.hline(stroke: 0.5pt),
      [`OrderedSoftplus`], [$x_0 < dots < x_n$], [$-sum_(j=1)^n softplus(-u_j)$], [$e^(2u)$ Hessian explosion; asymmetry],
      [DAG Dependent], [$x_i in ("lo"_i (u_(<i)), "hi"_i (u_(<i)))$], [$sum_i (ln w_i - softplus(-u_i) - softplus(u_i))$], [Assumed triangularity; tail overflow],
      [`CholCorr`], [Unit-row lower Cholesky], [$sum_(c < r) (2 + r - 1 - c) logSech(u_(r,c))$], [$1 - tanh^2 u = 0$; $1/L_(r,r)$ VJP div.],
      [`Simplex`], [$Delta^(K-1)$ ($x_k > 0, sum x_k = 1$)], [$sum_(k=0)^(K-2) (ell_("stick",k) - (K-1-k) softplus(z_k))$], [$1 - "stick"$ cancellation; `stick/(1-stick)`],
      [`Interval`], [$(a, b)$], [$ln(b - a) - softplus(-u) - softplus(u)$], [Upper-bound rounding to $b$],
      [`ZeroSum`], [${x in RR^n : sum x_i = 0}$], [$0$ (orthonormal Helmert)], [Non-isometric distortion; singular $J$],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Comparison of stabilized constrained parameter bijectors verified in Theorems 3 and 4.],
) <tab:bijectors>

= Exact Second-Order Automatic Differentiation and Integrator Arithmetic

Modern Bayesian workflows increasingly require exact Hessian-vector products $H(theta) v = nabla^2 tilde(ell)(theta) v$ for curvature-aware preconditioning, funnel diagnostics, and Newton/trust-region updates. Finite-difference HVPs $(nabla tilde(ell)(theta + h v) - nabla tilde(ell)(theta - h v)) \/ (2 h)$ lose half the available significand digits to truncation and roundoff trade-offs and break down near steep tails or constraint boundaries. We formulate a tail-stabilized forward-over-reverse HVP pass @pearlmutter1994fast @griewank2008evaluating and verify the arithmetic invariants of geometric HMC integrators.

== Coupled forward-over-reverse AD HVP with tail stabilization

Let an unconstrained parameter vector $theta in RR^D$ map through smooth coordinate transforms $x_c = tau_c (theta_c)$ (identity on unconstrained coordinates) into a straight-line scalar/array program $P$ computing the constrained log-density $ell(x)$, with total unconstrained objective
$ tilde(ell)(theta) = ell(tau(theta)) + sum_c lambda_c (theta_c), wide lambda_c (theta_c) := ln |tau'_c (theta_c)|. $ <eq:unconstrained_obj>
Given a direction $v in RR^D$, the forward-over-reverse pass propagates primal-tangent pairs $(a_i, dot(a)_i)$ forward and coupled adjoint-tangent pairs $(macron(a)_i, dot(macron(a))_i)$ backward in $O("tape ops")$ (Algorithm 2).

#proposition(title: "Coupled forward-over-reverse exact AD HVP with constrained pullback and tail asymptotics")[
  For any smooth program $P$ composed of unary, binary, bilinear matrix, `Hypot`, `Recurrence`, `LogSumExpRows`, and piecewise-smooth `CondBranch` operations evaluated away from branch switching hyperplanes:
  + *Exact constrained-transform HVP pullback:* Seeding slots $x_c = tau_c (theta_c)$ and $dot(x)_c = tau'_c (theta_c) v_c$ in the forward sweep and running the coupled reverse sweep to obtain $(macron(a)_c, dot(macron(a))_c) = (partial_c ell(x), (dif / (dif t))|_(t=0) partial_c ell(tau(theta + t v)))$ recovers the exact directional Hessian-vector product $(nabla^2 tilde(ell)(theta) v)_c$ as
    $ h_c = dot(macron(a))_c x'_c + macron(a)_c x''_c v_c + (ln |x'_c|)'' v_c, $ <eq:hvp_pullback>
    where for lower/upper exponential bounds $(ln |x'_c|)'' = 0$, and for bounded intervals $x_c = "lo" + w sigma(theta_c)$ (writing $s = sigma(theta_c)$, $s_- = sigma(-theta_c)$), $x'_c = w s s_-$, $x''_c = x'_c (s_- - s)$, and $(ln |x'_c|)'' = -2 s s_-$.
  + *Normal log-CDF and log-CCDF second derivatives with Mills' ratio asymptotics:* Let $f(x) = ln Phi(x)$ with $r(x) = phi(x)/Phi(x) > 0$, and $g(x) = ln(1 - Phi(x)) = ln Phi(-x)$ with $r_"ccdf" (x) = -phi(x)/(1 - Phi(x)) < 0$. Both satisfy the unified exact second-derivative identity
    $ f''(x) = -r(x)(x + r(x)), wide g''(x) = -r_"ccdf" (x)(x + r_"ccdf" (x)). $ <eq:normal_d2>
    In the deep tails ($x -> -infinity$ for $f$, $x -> +infinity$ for $g$), differentiating the reciprocal Mills' ratio expansion @mills1926table yields the exact asymptotic series
    $ f''(x) = g''(-x) ~ -1 + 1 / x^2 - 6 / x^4 + 50 / x^6 - 518 / x^8 + 6354 / x^(10) - dots $ <eq:mills_d2>
    Truncating @eq:mills_d2 after the $+50 / x^6$ term for $x < -30$ (respectively $x > 30$ for $g$) gives asymptotic truncation error $approx 7.8 times 10^(-10)$ (strictly below $7.9 times 10^(-10)$) at $|x| = 30$ and $< 5.2 times 10^(-14)$ ($5.17 times 10^(-14)$) for $|x| >= 100$. At $|x| = 30$, direct evaluation of $-r(x + r)$ remains more accurate ($approx 2.6 times 10^(-13)$, within 2 ULP), with break-even between the three-term series and direct evaluation near $|x| approx 60$--$70$; the conservative $|x| > 30$ threshold keeps tail evaluation overflow-free across extreme excursions.
  + *Exact softmax Hessian weights:* For $y = logAddExp(a, b)$ with softmax weights $(p_a, p_b) = (sigma(a - b), sigma(b - a))$, the Hessian block is $w mat(1, -1; -1, 1)$ with $w = p_a p_b$. For row-wise $y_r = logSumExp(x_(r, dot))$ with cached softmax weights $w_(r, j) = exp(x_(r, j) - y_r)$ and forward tangent $dot(y)_r = sum_j w_(r, j) dot(x)_(r, j)$, the coupled reverse update
    $ macron(x)_(r, j) <- macron(x)_(r, j) + g_r w_(r, j), wide dot(macron(x))_(r, j) <- dot(macron(x))_(r, j) + dot(g)_r w_(r, j) + g_r w_(r, j)(dot(x)_(r, j) - dot(y)_r) $ <eq:lse_hvp>
    computes the exact directional Hessian contribution in $O("row length")$ without materializing $diag(w_r) - w_r w_r^top$.
  + *Conditional-branch tangent frames and fallback safety:* Storing the active branch predicate and an isolated sub-program tangent scratch frame per `CondBranch` (or per SIMD lane in `CondBranchBatch`) during the forward pass enables exact reverse-pass replay of the taken branch alone. Whenever the primal log-density $tilde(ell)(theta)$ is finite but second-order propagation produces a non-finite entry (e.g., subnormal scale underflow in $x''$), returning an explicit `Unavailable` status instead of `OutsideSupport` ($-infinity$) prevents samplers from mistaking second-order underflow for a support violation.
  + *Quotient stability, branch-free finite-value guards, and HVP multiplication order:* Three binary64 hardening rules prevent silent `NaN` masking and underflow in second-order AD:
    - *(a) Overflow-safe `Div` HVP partials:* For $q = a / b$, computing $f_a = 1/b$, $f_b = -(q / b)$, $f_(a b) = -(1/b)^2$, and $f_(b b) = -2 (f_b / b)$ avoids forming $a dot (1/b)$ and $2 q / b^2$, eliminating intermediate $b^(-2)$ overflow and spurious `NaN`s at small $|b|$.
    - *(b) Branch-free finite-value domain guard:* Defining $"assert_finite"(v) := "assert_pos_finite"(|v| + 1)$ yields primal $0.0$ with identically zero first and second derivatives on every finite binary64 value including $plus.minus "DBL_MAX"$ (since $|plus.minus "DBL_MAX"| + 1 = "DBL_MAX"$ remains finite in binary64), while emitting `NaN` on $plus.minus infinity$ and `NaN`. Attaching $"assert_finite"$ to `Div` and `Inv` outputs, non-constant `Tanh` inputs, and arithmetic comparison operands prevents bounded downstream operations (such as $tanh(10^(308) / (-0.5))$ or $tanh("inv"(-10^(-310)))$) from masking non-finite domain faults. Keeping $2 sigma(2 x) - 1$ as atomic `Tanh` ensures subnormal inputs such as $tanh(10^(-308))$ never cancel to $0.0$.
    - *(c) Narrowly scoped `AssertPosFinite` HVP tangents and left-associated multiplication:* In the forward HVP sweep, `AssertPosFinite`$(v)$ emits primal $0.0$ whenever $v > 0$ and $v$ is finite, paired with tangent $0.0$ if $dot(v)$ is not `NaN` and tangent `NaN` if $dot(v)$ is `NaN`; if $v <= 0$ or $v$ is non-finite, it emits `NaN` for both primal and tangent. Thus a valid positive finite primal with a `NaN` upstream tangent keeps primal $0.0$ and sets only the tangent to `NaN`. In the reverse sweep, `AssertPosFinite` skips accumulation whenever $v > 0$, $v$ is finite, and $dot(v)$ is not `NaN`, and propagates `NaN` otherwise. A finite primal whose upstream tangent overflows to $plus.minus infinity$ (e.g., `Inv` at $x = 10^(-308)$) therefore produces a $0.0$ tangent instead of $0.0 times (-infinity) = "NaN"$, while indeterminate `NaN` tangents remain `NaN`. Outside this guard, unary second-order accumulation uses left-associated $(g dot d_2) dot dot(a)$ order instead of $g dot (d_2 dot dot(a))$, preventing premature subnormal underflow of $d_2 dot dot(a)$ (for example, $e^(-500) dot 10^(-150)$ flushing to $0.0$ before scaling by $g = 10^(217)$).
]

#proof[
  *(1)* By the chain rule applied to @eq:unconstrained_obj, the unconstrained gradient component is $partial_(theta_c) tilde(ell)(theta) = macron(a)_c x'_c (theta_c) + lambda'_c (theta_c)$. Differentiating along $theta(t) = theta + t v$ at $t = 0$ applies the product rule to $macron(a)_c (theta(t)) x'_c (theta_c + t v_c)$ and adds $lambda''_c (theta_c) v_c$, yielding @eq:hvp_pullback directly. For `Lower` ($x = "lo" + e^theta$) and `Upper` ($x = "hi" - e^theta$), $lambda(theta) = theta$, so $lambda''(theta) = 0$. For `Bounded` ($x = "lo" + w s$), $x' = w s s_-$, $x'' = w (s s_-)(s_- - s) = x'(s_- - s)$, and $lambda(theta) = ln w - softplus(-theta) - softplus(theta)$, whose derivatives are $lambda'(theta) = s_- - s$ and $lambda''(theta) = -2 s s_-$.

  *(2)* Since $phi'(x) = -x phi(x)$ and $Phi'(x) = phi(x)$, differentiating $r = phi / Phi$ gives
  $ r'(x) = (phi'(x) Phi(x) - phi(x)^2) / Phi(x)^2 = -x r(x) - r(x)^2 = -r(x)(x + r(x)). $
  For $g(x) = ln Phi(-x)$, we have $g'(x) = -r(-x) = r_"ccdf" (x)$ and
  #math.equation(block: true, numbering: none)[$ g''(x) = r'(-x) = -r(-x)(-x + r(-x)) = -r_"ccdf" (x)(x + r_"ccdf" (x)). $]
  For the asymptotic expansion, write $y = -x > 0$ so $r(x) = R(y) = 1 \/ M(y)$, where Mills' ratio $M(y) = (1 - Phi(y)) \/ phi(y)$ admits the expansion @mills1926table @abramowitz1964handbook
  #math.equation(block: true, numbering: none)[$ M(y) ~ y^(-1)(1 - y^(-2) + 3 y^(-4) - 15 y^(-6) + 105 y^(-8) - 945 y^(-10) + dots). $]
  Formal series inversion (carried out term-by-term in Appendix A) gives
  $ R(y) ~ y + y^(-1) - 2 y^(-3) + 10 y^(-5) - 74 y^(-7) + 706 y^(-9) - dots $
  Differentiating $f''(x) = -R'(y)$ yields @eq:mills_d2. At $|x| = 30$, the leading omitted terms are
  #math.equation(block: true, numbering: none)[$ -518 / 30^8 + 6354 / 30^(10) approx -7.895 times 10^(-10) + 0.108 times 10^(-10) approx -7.79 times 10^(-10), $]
  whose magnitude is below $7.9 times 10^(-10)$.

  *(3)* For $y_r = logSumExp(x_(r, dot))$, $partial_(x_(r,j)) y_r = w_(r,j)$ and $dot(w)_(r,j) = w_(r,j)(dot(x)_(r,j) - dot(y)_r)$ because $w_(r,j) = exp(x_(r,j) - y_r)$. Differentiating the reverse-mode rule $macron(x)_(r,j) <- macron(x)_(r,j) + g_r w_(r,j)$ by the product rule yields @eq:lse_hvp. Specializing to two entries $(a, b)$ gives $dot(p)_a = p_a (dot(a) - (p_a dot(a) + p_b dot(b))) = p_a p_b (dot(a) - dot(b))$, establishing the $2 times 2$ Hessian block $w mat(1, -1; -1, 1)$.

  *(4)* Away from a branch switching hyperplane, the predicate outcome is locally constant on an open neighborhood of $theta$, so the active branch's directional derivative and Hessian coincide with those of the taken sub-program on the captured slice.

  *(5)* For (a), algebraic identity gives $-2 (f_b / b) = -2 (-(a \/ b) \/ b) / b = (2 a) / b^3 = partial_(b b)(a / b)$ for all $b != 0$. For (b), any finite $v in RR$ satisfies $|v| + 1 >= 1 > 0$, so $"assert_finite"(v)$ is identically $0$ on an open neighborhood of $v$ with zero first and second derivatives; in binary64, $|plus.minus "DBL_MAX"| + 1 = "DBL_MAX"$ remains finite while $|plus.minus infinity| + 1 = +infinity$ and $|"NaN"| + 1 = "NaN"$ fail the finiteness predicate. For (c), because `AssertPosFinite` is locally constant $0$ on $(0, infinity)$, its directional derivative is $0$ whenever $v in (0, infinity)$ and the incoming tangent is not `NaN`. Over $RR$, associativity gives $(g dot d_2) dot dot(a) = g dot (d_2 dot dot(a))$, while left-association prevents intermediate underflow in binary64 when $|g| >> 1$ and $|d_2|, |dot(a)| << 1$.
]

#block(breakable: false)[
#algorithm(title: "Coupled Forward-over-Reverse HVP Sweep")[
  *Input:* Tape $P$, unconstrained point $theta in RR^D$, direction $v in RR^D$, coordinate transforms ${(c, tau_c)}$.
  *Output:* $(tilde(ell)(theta), H(theta) v)$ or `OutsideSupport` / `Unavailable`.
  + *Seed transforms:* Initialize $a_c = tau_c (theta_c)$, $dot(a)_c = tau'_c (theta_c) v_c$, cache $(x'_c, x''_c, lambda''_c)$, and accumulate $L_"jac" = sum_c lambda_c (theta_c)$.
  + *Forward tangent pass:* Sweep operations forward, computing $(a_i, dot(a)_i)$ using stabilized first derivatives (handling `AssertPosFinite` via the finite-primal / non-`NaN`-tangent guard, atomic `Tanh`, softmax weights for `LogSumExpRows`, and `BranchHvpFrame` for active `CondBranch` lanes).
  + *Objective check:* Evaluate $tilde(ell) = ell + L_"jac"$. Return `OutsideSupport` if $tilde(ell) = -infinity$ or `Unavailable` if an unsupported nonlinear array map is encountered.
  + *Reverse adjoint-tangent pass:* Seed $macron(a)_"out" = 1$, $dot(macron(a))_"out" = 0$. Sweep operations in reverse, updating $(macron(a)_i, dot(macron(a))_i)$ with stabilized second derivatives (using @eq:mills_d2 for $|x| > 30$ on normal log-CDF/CCDF, @eq:lse_hvp for `LogSumExpRows`, overflow-safe `Div` and `Hypot` partials, left-associated $(g dot d_2) dot dot(a)$ unary accumulation, narrow `AssertPosFinite` guard, and active branch frame replay).
  + *Constrained pullback & finiteness contract:* For each transformed coordinate $c$, apply @eq:hvp_pullback. If all output entries are finite, return $(tilde(ell), h)$; otherwise return `Unavailable` (never `OutsideSupport`).
]
]

== Position-only leapfrog reversibility and 23-bit midpoint uniforms

Vectorized and GPU-accelerated HMC samplers frequently combine mixed-precision force evaluations (evaluating gradients in binary32 in benign regions and binary64 in stiff regions) with single-precision uniform draws for Metropolis acceptance or inverse-CDF initialization @hairer2006geometric @bourabee2018geometric. Both optimizations admit subtle bugs that silently corrupt detailed balance or produce infinite quantiles unless governed by exact structural invariants.

Let $R(q, p) := (q, -p)$ be momentum negation on $RR^d times RR^d$. Given any deterministic position-only force $F : RR^d -> RR^d$, diagonal inverse mass $M^(-1) in RR^d$, and step size $epsilon in RR$, define the kick and drift shears
$ K_h (q, p) := (q, p + h F(q)), wide D_epsilon (q, p) := (q + epsilon (M^(-1) dot.o p), p), $
the velocity-Verlet step $Phi := K_(epsilon/2) compose D_epsilon compose K_(epsilon/2)$, and the $L$-step rollout $Phi^L$.

#theorem(title: "Position-only leapfrog reversibility, Lebesgue preservation, and 23-bit midpoint uniforms")[
  + *Exact reversibility without smoothness:* For *any* deterministic position-only force $F : RR^d -> RR^d$ (requiring neither continuity nor differentiability, including per-particle mixed-precision force maps chosen solely from the current knot $q$) and every $L in NN$,
    $ R compose Phi^L compose R compose Phi^L = id_(RR^d times RR^d). $ <eq:leapfrog_rev>
  + *Exact Lebesgue preservation:* If $F$ is measurable, then $K_h$, $D_epsilon$, $Phi$, and $Phi^L$ each preserve product Lebesgue measure $lambda_d times.o lambda_d$ on $RR^d times RR^d$.
  + *Counterexample for initial-state precision gating:* Selecting between two forces $F_1, F_2$ based on the *initial* position $q_0$ of a step or rollout breaks reversibility and detailed balance. Concretely, on $d = 1$ with $M^(-1) = 1$, $epsilon = 1$, $F_1 (q) equiv 0$, $F_2 (q) equiv 2$, and
    $ Phi_"gate" (q, p) := cases( Phi_(F_1) (q, p) & "if " q <= 0, Phi_(F_2) (q, p) & "if " q > 0, ) $
    evaluating at $s_0 = (0, 1)$ gives $R(Phi_"gate" (R(Phi_"gate" (0, 1)))) = (1, -1) != (0, 1)$.
  + *Exact 23-bit binary32 midpoint open-interval uniform:* For any unsigned 32-bit word $w in NN$, let $k := floor((w med "mod" med 2^(32)) / 2^9) in {0, dots, 2^(23) - 1}$ and define
    $ U(w) := (k + 1/2) / 2^(23) = (2 k + 1) / 2^(24). $ <eq:midpoint_u32>
    Then $2 k + 1 <= 2^(24) - 1$ is an exact 24-bit odd integer, so $U(w)$ is *exact in IEEE-754 binary32* (24-bit significand precision) with zero rounding to $0$ or $1$, satisfying $0 < U(w) <= 1 - 2^(-24) < 1$ for every $w in NN$.
]

#proof[
  *(1)* Expanding $Phi(q, p) = (q', p')$ gives $p_(1\/2) = p + (epsilon\/2) F(q)$, $q' = q + epsilon (M^(-1) dot.o p_(1\/2))$, and $p' = p_(1\/2) + (epsilon\/2) F(q')$. Applying $R$ yields $(q', -p')$. The first half-kick of the reverse step adds $(epsilon\/2) F(q')$ to $-p'$, recovering $-p_(1\/2)$ identically because $F$ depends only on $q'$. The reverse drift maps $q' |-> q' + epsilon (M^(-1) dot.o (-p_(1\/2))) = q$, and the final half-kick maps $-p_(1\/2) |-> -p_(1\/2) + (epsilon\/2) F(q) = -p$. Applying $R$ restores $(q, p)$, proving $R compose Phi compose R compose Phi = id$. Induction on $L$ using $Phi^(L+1) = Phi^L compose Phi$ and $R compose R = id$ yields @eq:leapfrog_rev:
  $ R compose Phi^(L+1) compose R compose Phi^(L+1) = R compose Phi^L compose (Phi compose R compose Phi) compose Phi^L = R compose Phi^L compose R compose Phi^L = id. $

  *(2)* For any Borel set $S subset.eq RR^d times RR^d$, Tonelli's theorem gives $(lambda_d times.o lambda_d)(K_h^(-1)(S)) = integral_(RR^d) lambda_d ({p : (q, p + h F(q)) in S}) dif q = integral_(RR^d) lambda_d ({p : (q, p) in S}) dif q = (lambda_d times.o lambda_d)(S)$ by translation invariance of $lambda_d$ on each fiber $q$. Symmetrically, integrating over $q$ first shows $D_epsilon$ preserves $lambda_d times.o lambda_d$. Composition preserves measure, so $Phi$ and $Phi^L$ are measure-preserving.

  *(3)* At $s_0 = (0, 1)$, $q_0 = 0 <= 0$ selects $F_1 equiv 0$, so $Phi_"gate" (0, 1) = (1, 1)$ and $R(1, 1) = (1, -1)$. Now $q' = 1 > 0$ selects $F_2 equiv 2$, giving $p_(1\/2) = -1 + (1/2)(2) = 0$, $q'' = 1 + 1 dot 0 = 1$, and $p'' = 0 + (1/2)(2) = 1$, so $Phi_"gate" (1, -1) = (1, 1)$ and $R(1, 1) = (1, -1) != (0, 1)$.

  *(4)* Since $w med "mod" med 2^(32) < 2^(32)$, $k < 2^(32) / 2^9 = 2^(23)$, so $0 <= k <= 2^(23) - 1$ and $1 <= 2k + 1 <= 2^(24) - 1$. Algebraically $(k + 1\/2) \/ 2^(23) = (2k + 1) \/ 2^(24)$, which is strictly positive and at most $(2^(24) - 1) \/ 2^(24) = 1 - 2^(-24) < 1$. Because every positive integer $< 2^(24)$ fits exactly in the 24-bit significand of IEEE-754 binary32 and scaling by $2^(-24)$ is exact in the normal exponent range, binary32 represents $U(w)$ with zero rounding error.
]

= Related Work

This work draws on four research areas: automated floating-point rewrite synthesis and formal FP verification, numerical stabilization of probabilistic special functions, constrained parameter bijectors in PPLs, and higher-order automatic differentiation with geometric integrators.

*Automated FP synthesis and formal FP verification.* Goldberg @goldberg1991what and Higham @higham2002accuracy codify classical IEEE-754 error analysis, while GNU MPFR @fousse2007mpfr provides correctly rounded arbitrary-precision ground truth. Herbie @panchekha2015herbie synthesizes accurate scalar rewrites via sampled error localization and regime splitting, but does not produce mechanized proofs or verify derivative agreement across AD tapes. Rosa @darulova2014sound and Daisy @darulova2018daisy compile real-valued expressions with sound affine-arithmetic/SMT error bounds, and FPTaylor @solovyev2015rigorous @solovyev2018rigorous computes sound worst-case round-off bounds using symbolic Taylor expansions; these tools bound forward rounding on fixed bounded domains instead of synthesizing extreme-tail probabilistic branches ($[-10^(150), 10^(150)]$, subnormals $[-750, -700]$) or curvature-bounded bijectors. In Coq, Flocq @boldo2011flocq formalizes floating-point formats and rounding, Gappa @dedinechin2011certifying certifies elementary-function implementations, and VCFloat @ramananandro2016unified, VCFloat2 @appel2024vcfloat2, and LAProof @kellison2023laproof verify C floating-point programs and dense linear algebra. Within verified PPLs, ProbCompCert @tassarotti2023verified verifies density compilation for a scalar Stan subset in Coq without addressing extreme-tail special functions, manifold bijectors, or second-order AD.

*Probabilistic special functions and log-space kernels.* Mächler's CRAN vignette @maechler2012accurately establishes the optimal $a_0 = ln 2$ crossover for $ln(1 - e^(-|a|))$ between `expm1` and `log1p`, which we formalize and apply to Kumaraswamy inverse CDFs and log-PDF tails @kumaraswamy1980generalized. Blanchard, Higham, and Higham @blanchard2021accurately analyze backward and forward rounding errors for shifted `log-sum-exp` and `softmax`, complementing our exact softmax Hessian-vector product weights. Accurate normal CDF and quantile evaluation builds on Mills' ratio @mills1926table, Abramowitz and Stegun @abramowitz1964handbook, Cody's rational Chebyshev approximations for `erfcx` @cody1969rational, Marsaglia @marsaglia2004evaluating, and Wichura's Algorithm AS 241 @wichura1988algorithm. Stan Math @carpenter2015stanmath provides C++ special functions and reverse-mode rules, but without mechanized proofs or uniform-curvature ordered bijectors.

*Constrained parameter bijectors.* Standard PPL bijectors are codified in the Stan Reference Manual @stan2026reference, TensorFlow Distributions @dillon2017tensorflow, and NumPyro @phan2019numpyro. Correlation Cholesky parameterizations follow Lewandowski, Kurowicka, and Joe @lewandowski2009generating, and orthogonal sum-to-zero contrasts use Helmert matrices @lancaster1965helmert and isometric logratio transforms @egozcue2003isometric (adopted in Stan v2.36+ @stan2026reference). While `OrderedExp` remains the default across Stan, TFP, and NumPyro, our mean-centered `OrderedSoftplus` removes both endpoint asymmetry and unbounded $e^(2u)$ Hessian blow-up, and our DAG theorem derives lower-triangularity directly from topological ordering instead of assuming it.

*Second-order AD and geometric integrators.* Fast exact HVPs originate with Pearlmutter's R-operator @pearlmutter1994fast, are developed by Griewank and Walther @griewank2008evaluating, and are surveyed by Baydin et al. @baydin2018automatic, with semantic correctness formalized via diffeologies by Huot, Staton, and Vákár @huot2020correctness. Production frameworks including JAX @bradbury2018jax, PyTorch @paszke2019pytorch, and Enzyme @moses2020enzyme compose higher-order AD mechanically from primitive rules, exposing silent tail cancellation when composite primitives lack asymptotic second derivatives. Our leapfrog reversibility and measure-preservation proofs follow the geometric numerical integration framework of Hairer, Lubich, and Wanner @hairer2006geometric, Neal @neal2011mcmc, and Bou-Rabee and Sanz-Serna @bourabee2018geometric, showing explicitly why initial-state precision gating violates detailed balance. @tab:related compares these systems directly.

#figure(
  tab[
    #table(
      columns: (1.15fr, 0.85fr, 1.35fr, 1.65fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*System / Line of Work*], [*Venue & Year*], [*Primary Scope*], [*Key Gap Addressed Here*]),
      table.hline(stroke: 0.5pt),
      [Herbie @panchekha2015herbie], [PLDI 2015], [Automated scalar FP rewrite synthesis via sampling], [No formal proofs, AD derivative consistency, or manifold bijectors],
      [Rosa / Daisy @darulova2014sound @darulova2018daisy], [POPL 2014 / TACAS 2018], [Static affine/SMT round-off bounds & codegen], [Bounded scalar domains; no extreme tails, subnormals, or AD HVPs],
      [FPTaylor @solovyev2015rigorous @solovyev2018rigorous], [FM 2015 / TOPLAS 2018], [Symbolic-Taylor worst-case round-off bounds], [Certifies fixed expressions; no bijectors or Mills' ratio HVP tails],
      [Flocq / Gappa @boldo2011flocq @dedinechin2011certifying], [ARITH 2011 / IEEE TC 2011], [Coq FP semantics & elementary-function proofs], [Low-level scalar bit bounds; no composite PPL kernels or AD],
      [VCFloat2 / LAProof @appel2024vcfloat2 @kellison2023laproof], [CPP 2024 / ARITH 2023], [Modular Coq error proofs for C & linear algebra], [Imperative C/BLAS focus; no Herbie synthesis, bijectors, or HVPs],
      [Stan Math / TFP / JAX / NumPyro @carpenter2015stanmath @dillon2017tensorflow @bradbury2018jax @phan2019numpyro], [2015--2026], [Production PPL math, bijectors, and AD stacks], [Unmechanized branches; unbounded `OrderedExp`; fragile tail HVPs],
      [*This Work*], [---], [Herbie + Lean 4 + 60-digit `mpmath` & IEEE-754 audit across kernels, bijectors, HVPs, integrators], [Real-analytic proofs, curvature-capped `OrderedSoftplus`, tail-stable HVPs, reversible mixed-precision leapfrog],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Comparison against automated floating-point tools, formal verification libraries, and production probabilistic programming stacks.],
) <tab:related>

= Empirical Evaluation and Numerical Auditing

Theorems 1--5 and Proposition 1 establish exact mathematical guarantees over $RR$ and sharp analytical truncation bounds. Evaluating practical impact also requires testing binary64 edge behavior across execution backends and measuring end-to-end MCMC reliability and throughput on statistical models that exercise these kernels and bijectors. We report two completed verification suites: the exhaustive 23-value IEEE-754 edge-value differential matrix and a 32-model (1,152-run) cross-library MCMC benchmark. Section 7.3 outlines the remaining planned standalone microbenchmarks.

== Exhaustive 23-value IEEE-754 edge-value matrix and differential audit

Every vectorized kernel, scalar IR primitive, forward-over-reverse HVP rule, and lowered model operator is audited against a deterministic 23-value IEEE-754 binary64 edge grid:
$ cal(G)_(23) = brace.l & 0.0, -0.0, plus.minus 10^(-308), plus.minus 10^(-160), plus.minus 10^(-6), plus.minus 0.5, plus.minus 1.0, \
                       & plus.minus 30.0, plus.minus 40.0, plus.minus 1000.0, plus.minus 10^(160), +infinity, -infinity, "NaN" brace.r, $
augmented with targeted subnormal regressions at $-10^(-310)$ and dedicated $-730$ subnormal tests for IR-layer `softplus` and `sigmoid`. The matrix runs across three verification layers:
+ *Vectorized portable vs. AVX2+FMA parity:* Vectorized kernels are evaluated on $cal(G)_(23)$ as mixed slices. For value-only unary kernels and `hypot`, 8-wide homogeneous SIMD blocks ($[x; 8]$) also force AVX2 $2 times 4$ vector execution on every individual edge value, while `softplus`, `sigmoid`, gradient kernels, `log_add_exp`, and `log_sum_exp` are tested via mixed slices. The harness checks agreement between AVX2+FMA, portable scalar loops, and reference special functions under a relative tolerance of $10^(-13)$ (fast vs. portable) and $10^(-12)$ (vs. reference), an absolute floor of $10^(-305)$, and signed-zero preservation where defined.
+ *Scalar IR and forward-over-reverse HVP parity:* All 27 unary and 8 binary IR operations are checked across $cal(G)_(23)$ (and $cal(G)_(23) times cal(G)_(23)$ for binary ops) across vectorized math, scalar IR evaluation, first derivatives, and forward-over-reverse HVP sweeps. Regression assertions verify `Div` HVP overflow avoidance, atomic `Tanh` non-cancellation at $10^(-308)$, narrow `AssertPosFinite` HVP tangent handling under overflowing upstream tangents, and left-associated $(g dot d_2) dot dot(a)$ multiplication order at extreme scales ($g = 10^(217)$, $e^(-500)$, $dot(a) = 10^(-150)$). Second-order HVP checks are restricted to finite smooth domain points where the primal value and first derivatives are finite: `x > 0` for `Ln`, `Sqrt`, `Lgamma`, and `AssertPosFinite`; `x != 0` for `Abs`, `Recip`, and `PowI(-2 | -1)`; `x > -1` for `Ln1p`; `b != 0` for `Div`; `a > b` for `LogDiffExp`; and `a != b` for `Max`/`Min`. End-to-end `CompiledDensity::log_density_hvp` parity is checked wherever second derivatives are finite, and central finite-difference cross-checks are restricted to $|x| <= 10^4$, $|x| >= 10^(-6)$ or $x = 0$, and a $2 h$ unary or $4 h$ binary margin away from domain boundaries and kinks.
+ *End-to-end reference interpreter parity:* All 26 unary and 7 binary model operations are lowered through both unoptimized and optimized compilation pipelines and compared against a direct reference interpreter across $cal(G)_(23)$ (and pairs) under a subnormal-floor tolerance of $10^(-320) + 10^(-10) dot "scale"$, alongside central finite-difference HVP cross-checks (skipping non-smooth kinks `abs(0)`, `relu(0)`, `cauchit_inv(-1)` and extreme cancellation points) and runtime per-coordinate ULP oracle arbitration (@eq:ulp_arb). The harness asserts two documented lowering exclusions: `MapOp::Erfcx` and `MapOp::LogBesselI0` are unsupported in `CompiledDensity` lowering and excluded from the unary compiled-vs-reference bind matrix, and dynamic `MapOp::Pow` ($a^b$, lowered as $exp(b ln a)$) is restricted to $a > 0$ on finite inputs.

All matrix assertions pass with zero discrepancies under these domain qualifications. They confirm exact $plus.minus infinity$/NaN parity on `log_add_exp`, subnormal preservation on `tanh` at $10^(-308)$ and on IR-layer `softplus` and `sigmoid`, `+1.0`-cancellation avoidance on `log_sum_exp`, and non-masking finiteness guards on `Div`, `Inv`, `Tanh`, and comparisons. Subnormal survival for IR-layer `softplus` and `sigmoid` comes from the IR-layer scalar `exp(x)` fix-up and is verified by dedicated $-730$ subnormal tests rather than $cal(G)_(23)$; unguarded direct `vmath` calls, such as fused MLPs, still flush `exp(-708.2..-744)` to zero. At the low-level kernel implementation layer (`numenomics-kernels`), 24 MIR verification units (covering schedule, envelope, slot-pool, and SoA indexing invariants including `midpoint_uniform23_numerator`), 29 seeded mutants (all rejected by the verifier), and 19 kernel Miri tests (checking undefined-behavior freedom) complement these numerical audits.

== End-to-end 32-model MCMC benchmark suite

To evaluate how stabilized kernels, curvature-bounded bijectors, and exact second-order AD perform inside full Bayesian inference, we benchmarked 32 models across 7 splits (including a 9-model, 36-cell strict holdout split kept outside tuning) on an AMD Ryzen 9 5900X host (4 threads per cell, sequential uncontended shards, 4 chains $times$ [1,000 warmup + 1,000 post-warmup] = 4,000 draws, 4 fixed seeds per model, 1,800~s timeout). This yields 128 cells per method (1,152 metered CPU runs across 9 methods), plus 104 zero-C++ native-compiled runs across all 26 native-DSL models. We report completion rate (`OK`), accuracy tiers (`Standard+` and `Precision`), diagnostic reliability (`RelOK`, zero-flag rate), flagged runs, silent failures, median total execution wall time, and median true split-reference bias-adjusted ESS per second (`Med BESS/s`, computed as split-reference Bias-ESS divided by total execution wall time, i.e., warmup plus sampling).

@tab:exp_agg summarizes aggregate performance across all 32 models and the 26-model native-DSL subset. On the full 32-model suite, our verified white-box backend achieves 128/128 completion, 100.0% reliability, 99.2% diagnostic cleanliness, 0 flagged runs, and 0 silent failures at 0.37~s median wall time and 848.7 median true split-reference BESS/s ($4.0 times$ faster in BESS/s than Stanli at 211.9, $4.5 times$ faster than NumPyro at 186.6, and $9.6 times$ faster than CmdStan diag-e at 88.6). On the 9-model strict holdout split (36 cells), it reaches 36/36 OK, 100.0% Standard+, 94.4% Precision, 100.0% reliability, 0 flagged runs, and 0 silent failures, with 0.50~s median wall time and 272.3 median true split-reference BESS/s (compared with 307.9 for Stanli, 287.2 for NumPyro, 121.5 for CmdStan diag-e, and 117.7 for nutpie). On the 26 native-DSL models, the zero-C++ native backend compiles in 0.029~s median time (vs. 14.6--17.6~s for C++-compiled backends) while sustaining 104/104 OK, 88.5% Standard+, 84.6% Precision, 0 silent failures, and 676.9 median true split-reference BESS/s.

#figure(
  tab[
    #table(
      columns: (1.72fr, 0.62fr, 0.60fr, 0.56fr, 0.62fr, 0.48fr, 0.48fr, 0.62fr, 0.78fr),
      align: (left, right, right, right, right, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Backend (Scope)*], [*OK*], [*Std+*], [*Prec*], [*RelOK*], [*Flag*], [*SilF*], [*Wall (s)*], [*BESS/s*]),
      table.hline(stroke: 0.5pt),
      [Verified White-Box (32)], [128/128], [90.6%], [85.9%], [100.0%], [0], [0], [0.37], [848.7],
      [Verified Black-Box (32)], [128/128], [89.1%], [79.7%], [96.1%], [5], [0], [1.03], [287.8],
      [Stanli (32)], [127/128], [71.9%], [53.1%], [79.7%], [24], [2], [0.99], [211.9],
      [NumPyro (32)], [128/128], [72.7%], [60.2%], [80.5%], [23], [2], [0.89], [186.6],
      [CmdStan diag-e (32)], [127/128], [74.2%], [59.4%], [81.2%], [22], [2], [2.66], [88.6],
      [nutpie (32)], [128/128], [68.0%], [58.6%], [70.3%], [38], [0], [2.37], [78.7],
      [CmdStan dense-e (32)], [123/128], [67.2%], [53.9%], [76.6%], [25], [5], [6.05], [57.0],
      [walnutpie (32)], [128/128], [28.9%], [17.2%], [27.3%], [92], [1], [1.25], [3.5],
      [BlackJAX SMC (32)], [116/128], [50.0%], [40.6%], [59.4%], [27], [25], [54.86], [3.1],
      table.hline(stroke: 0.5pt),
      [Verified Native (26, zero-#box[C++])], [104/104], [88.5%], [84.6%], [98.1%], [2], [0], [0.42], [676.9],
      [Verified White-Box (26)], [104/104], [88.5%], [84.6%], [100.0%], [0], [0], [0.37], [848.7],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Aggregate end-to-end MCMC scoreboard across 32 statistical models (128 cells/method, 4 seeds/model) and the 26-model native-DSL subset (104 cells/method). Wall time and true split-reference bias-adjusted ESS/s (`BESS/s`, divided by total warmup + sampling wall time) are medians over completed models (31/32 models for `cmdstan_dense_e` because BYM2 timed out, and 29/32 models for `blackjax_smc`).],
) <tab:exp_agg>

@tab:exp_stress isolates nine models from the suite that exercise stabilized log-density kernels, constrained bijectors, and second-order AD: GARCH(1,1) stationarity (DAG-dependent triangular bijector, Theorem 4), multivariate LKJ correlation (`CholCorr`, Theorem 4), ordinal cutpoints, HMM regime switching, hierarchical multinomial, two multivariate Student-$t$ targets, and two hierarchical funnels (tail kernels and HVP). Three model-level qualifications apply to this mapping. First, the ordinal cutpoint and HMM models use hand-coded `exp` ordered gaps alongside `log_sigmoid` and `log_sum_exp` instead of `OrderedSoftplus` (a dedicated `OrderedSoftplus` ablation is planned in Section 7.3). Second, the hierarchical multinomial model uses `categorical_logit` on unconstrained reals, exercising `log_sum_exp` and softmax normalization instead of stick-breaking `Simplex`. Third, the multivariate Student-$t$ models evaluate `(quad / nu).ln_1p()` and `log_add_exp` instead of scalar `log1p_sq_div`. Across all nine stress models, the verified white-box backend achieves 4/4 `Standard+` (and 4/4 `Precision`) with zero flagged runs and zero silent failures, including `friends_hmm_regime` (4/4 Precision at 0.76~s and 649.9 BESS/s vs. 0/4 across CmdStan and NumPyro) and `exact_funnel_10d` (4/4 Precision at 0.020~s and 61,422.1 BESS/s on Verified Native vs. 0/4 across baselines).

#figure(
  tab[
    #table(
      columns: (1.35fr, 1.25fr, 0.90fr, 0.95fr, 0.90fr, 0.90fr),
      align: (left, left, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Model*], [*Exercised Component*], [*Verified WB*], [*Verified Native*], [*CmdStan diag-e*], [*NumPyro*]),
      table.hline(stroke: 0.5pt),
      [Ordinal cutpoints ($J = 5, K = 4$)], [`log_sigmoid` / `exp` gaps], [4/4 P; 2,657.0], [---], [3/4 P; 622.1], [2/4 P; 1,368.0],
      [HMM regime switching], [`log_sum_exp` / `exp` gaps], [4/4 P; 649.9], [4/4 P; 324.3], [0/4 P; 0.0], [0/4 P; 0.0],
      [GARCH(1,1) volatility], [DAG triangular (Thm~4)], [4/4 P; 9,802.4], [3/4 P; 4,457.0], [4/4 P; 1,758.2], [4/4 P; 4,753.5],
      [MV regression LKJ], [`CholCorr` (Thm~4)], [4/4 P; 27.8], [3/4 P; 163.2], [2/4 P; 12.9], [3/4 P; 100.8],
      [Hierarchical multinomial], [`log_sum_exp` / softmax], [4/4 P; 78.9], [4/4 P; 345.9], [4/4 P; 40.2], [4/4 P; 228.5],
      [Student-$t$ 4D], [`log1p` (MV Student-$t$)], [4/4 P; 42,678.9], [4/4 P; 59,845.2], [0/4 P; 6,976.8], [1/4 P; 5,181.1],
      [Student-$t$ mixture 10D], [`log1p` / `log_add_exp`], [4/4 P; 18,440.4], [4/4 P; 37,536.6], [1/4 P; 801.3], [0/4 P; 831.2],
      [Neal's funnel 10D], [Tail kernels + HVP], [4/4 P; 49,972.0], [4/4 P; 61,422.1], [0/4 P; 291.5], [0/4 P; 696.7],
      [Eight schools (centered)], [Tail kernels + HVP], [4/4 P; 22,083.2], [4/4 P; 31,361.1], [1/4 P; 595.2], [0/4 P; 942.5],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Per-model results (Precision passes out of 4 seeds; true split-reference Bias-ESS/s) on nine models stressing stabilized kernels, bijectors, and HVP. Both Verified White-Box (`WB`) and zero-C++ `Verified Native` are listed explicitly without switching backends across rows (--- denotes the Stan-only ordinal model outside the 26-model native-DSL subset; `WB` achieves 4/4 Precision on all nine models).],
) <tab:exp_stress>

== Planned standalone cross-library microbenchmarks

While the 23-value IEEE-754 edge matrix and 32-model end-to-end MCMC suite verify runtime parity and full-sampler impact, two isolated microbenchmarks remain planned as standalone experiments: (1) a direct 256-bit GNU MPFR worst-case ULP sweep comparing individual scalar kernels (`log_softplus`, `log1p_sq`, `log1p_sq_div`, `cauchit_inv`, `kumaraswamy_icdf`, and `NormalLcdf`/`NormalLccdf` second derivatives at $|x| in [30, 100]$) head-to-head against Stan Math, JAX float64, and PyTorch float64; and (2) a single-variable NUTS ablation holding the sampler fixed while swapping only `OrderedExp` for mean-centered `OrderedSoftplus` on wide-gap ordinal cutpoints and weakly identified HMMs.

= Mechanized Formalization, Scope Boundaries, and Discussion

*Mechanized formalization and artifact availability.* The core real-algebraic identities, strict open-range invariants, symbolic tail bounds, kernel derivatives, unimodular centering and Fréchet Jacobian determinants, DAG lower-triangularity derivations, multi-dimensional bijector weight and sum identities, leapfrog reversibility and Lebesgue measure-preservation proofs, the initial-state precision-gating counterexample, and the 23-bit binary32 midpoint representability proofs in Theorems 1--5 are machine-checked in Lean 4 against Mathlib @demoura2021lean4 @mathlib2020lean. They reside within a 4,490-declaration Lean 4 proof base under attribute-aware counting (4,483 line-leading): the core library on Lean 4.37.0 contains `4,375` declarations (`3,510` theorems and `865` lemmas, including `7` same-line `@[simp]`-prefixed declarations; `4,368` line-leading), and the overlap verification library on Lean 4.24.0 contains `115` declarations (`97` theorems and `18` lemmas). Exactly `167` declarations (`166` theorems and `1` lemma across `FpRewrite`, `NumericalKernels`, `OrderedSoftplus`, `DependentBijector`, `BijectorStability`, and `SoaReversibility`; invariant under both line-leading and attribute-aware counting) directly formalize the numerical kernels, smooth bijectors, and geometric integrator arithmetic of this paper.

Six results are proved analytically or evaluated numerically in the manuscript rather than mechanized among those 167 Lean declarations: (i) the reverse-mode division adjoint in Theorem 2(6); (ii) argmax-excluded `log_sum_exp` (Lean mechanizes a general shift lemma in the SBI module) and `log_add_exp` partial derivatives in Theorem 2(7); (iii) the decimal bound evaluations $4.3 times 10^(-17)$ and $2.4 times 10^(-18)$ in Theorem 1 (Lean mechanizes the symbolic bounds); (iv) global $C^infinity$ regularity in Theorem 3(1) (Lean mechanizes the Fréchet derivative); (v) equality with $ln |det J|$ in Theorem 4(b) (Lean mechanizes the underlying weight and sum identities); and (vi) the coupled forward-over-reverse HVP derivations in Proposition 1. An automated axiom audit confirms that every exported theorem depends solely on Lean 4’s three standard logical axioms (`propext`, `Classical.choice`, and `Quot.sound`), with zero custom axioms and zero `sorry` placeholders across `lean/src` and `overlap` (excluding statement-only challenge stubs in `lean/challenges`). At the Rust kernel layer (`numenomics-kernels`), 24 MIR verification units, 29 rejected seeded mutants, and 19 Miri tests complement these proofs.

*Scope boundaries and limitations.* Three explicit boundaries define the scope of our guarantees:
+ *Real semantics vs. machine rounding.* Our Lean 4 proofs establish exact identities and truncation inequalities over $RR$. IEEE-754 rounding errors, subnormal flush thresholds, signed-zero propagation, and NaN/Inf contracts are verified numerically via the 23-value IEEE-754 edge matrix, 60-digit `mpmath` reference tables, and per-coordinate ULP oracle arbitration instead of formalizing bit-level rounding in a floating-point library such as Flocq @boldo2011flocq. Bridging Lean 4 real-analytic proofs with mechanized IEEE-754 round-off bounds (in the style of FPTaylor @solovyev2018rigorous or VCFloat2 @appel2024vcfloat2) is a natural next step.
+ *Asymptotic HVP truncation and unsupported higher-order ops.* The three-term Mills' ratio expansion in @eq:mills_d2 achieves $approx 7.8 times 10^(-10)$ accuracy at the $|x| = 30$ crossover, which suffices for HMC preconditioning and local curvature diagnostics but falls short of full 53-bit precision right at the cutoff. Adding two terms ($-518/x^8 + 6354/x^(10)$) at $|x| = 30$ alone yields $1.66 times 10^(-13)$, shifting the crossover to $|x| = 40$ with three terms alone yields $7.84 times 10^(-11)$, and combining both (five terms with crossover $|x| = 40$) reduces truncation error to $approx 5.3 times 10^(-15)$ when needed. Our coupled forward-over-reverse HVP covers scalar operations, linear/bilinear matrix maps, `LogSumExpRows`, `Hypot`, `Recurrence`, and `CondBranch`, and falls back cleanly to finite differences on higher-order matrix factorizations (Cholesky, eigendecomposition), triangular solves, HMM forward maps, fused dense MLPs, and adaptive ODE solvers.
+ *Isolated cross-library microbenchmarks.* End-to-end MCMC accuracy and throughput across 32 models (1,152 runs) and exhaustive 23-value IEEE-754 differential parity are verified, whereas isolated per-function 256-bit MPFR ULP head-to-heads against Stan Math, JAX, and PyTorch and single-variable `OrderedExp`-vs-`OrderedSoftplus` ablations remain planned standalone microbenchmarks (Section 7.3).

*Conclusion.* Floating-point failures in probabilistic programming span special functions, manifold bijectors, second-order automatic differentiation, and geometric integrators. Combining automated error discovery with Lean 4 real-analytic proofs, 60-digit `mpmath` reference tables, and exhaustive IEEE-754 differential auditing yields kernels, bijectors, and HVP passes with machine-checked mathematical invariants and explicit finite-precision bounds.

#heading(level: 1, numbering: none)[Appendix A: Auxiliary Kernel Proofs and Mills' Ratio Expansion]

#heading(level: 2, numbering: none)[A.1 Term-by-term derivation of the normal log-CDF second-derivative series]

Let $y = -x > 0$ so that $f(x) = ln Phi(-y)$ and $r(x) = phi(y) \/ (1 - Phi(y)) = 1 \/ M(y)$, where Mills' ratio $M(y) = (1 - Phi(y)) \/ phi(y)$ admits the classical asymptotic expansion obtained by repeated integration by parts @mills1926table @abramowitz1964handbook:
$ y M(y) ~ 1 - t + 3 t^2 - 15 t^3 + 105 t^4 - 945 t^5 + dots, wide t := 1 / y^2. $
Write the reciprocal power series $R(y) / y = (y M(y))^(-1) ~ 1 + sum_(k >= 1) a_k t^k$. Equating coefficients of $t^k$ in $(1 - t + 3 t^2 - 15 t^3 + 105 t^4 - 945 t^5 + dots)(1 + a_1 t + a_2 t^2 + dots) = 1$ yields:
- $t^1$: $a_1 - 1 = 0 => a_1 = 1$;
- $t^2$: $a_2 - a_1 + 3 = 0 => a_2 = -2$;
- $t^3$: $a_3 - a_2 + 3 a_1 - 15 = 0 => a_3 = 10$;
- $t^4$: $a_4 - a_3 + 3 a_2 - 15 a_1 + 105 = 0 => a_4 = -74$;
- $t^5$: $a_5 - a_4 + 3 a_3 - 15 a_2 + 105 a_1 - 945 = 0 => a_5 = 706$.

Thus $R(y) ~ y + y^(-1) - 2 y^(-3) + 10 y^(-5) - 74 y^(-7) + 706 y^(-9) - dots$. Since $f'(x) = R(-x)$, differentiating with respect to $x$ gives $f''(x) = -R'(y)$:
$ f''(x) &~ -(1 - y^(-2) + 6 y^(-4) - 50 y^(-6) + 518 y^(-8) - 6354 y^(-10) + dots) \
         &= -1 + 1/x^2 - 6/x^4 + 50/x^6 - 518/x^8 + 6354/x^(10) - dots $
Because $y = -x$ enters only through even powers, $g(x) = ln(1 - Phi(x)) = ln Phi(-x)$ obeys the identical series $g''(x) = f''(-x)$ for $x > 0$. Evaluating the omitted tail at $|x| = 30$ gives $-518 / 30^8 + 6354 / 30^(10) = -7.8951 times 10^(-10) + 0.1076 times 10^(-10) = -7.7875 times 10^(-10)$, confirming magnitude $approx 7.8 times 10^(-10)$ (and $5.17 times 10^(-14) < 5.2 times 10^(-14)$ at $|x| = 100$).

#heading(level: 2, numbering: none)[A.2 Direct derivative check for reciprocal-scaled Student-$t$ `log1p`]

For $z != 0$ and $nu > 0$, differentiate $h(z) := 2 ln|z| - ln nu + ln(1 + nu / z^2)$ directly:
$ h'(z) = 2 / z + ((-2 nu) / z^3) / (1 + nu / z^2) = (2 (1 + nu / z^2) - (2 nu) / z^2) / (z (1 + nu / z^2)) = (2 / z) / (1 + nu / z^2). $
Writing $nu / z^2 = (sqrt(nu) / abs(z))^2$ matches @eq:studentt_deriv without forming $z^2$ in the denominator.

#heading(level: 1, numbering: none)[Appendix B: Multi-Dimensional Bijector Proofs]

#heading(level: 2, numbering: none)[B.1 Orthonormal Helmert `ZeroSum` induction and polarization]

Let $H_n in RR^(n times (n-1))$ be the Helmert matrix from Theorem 4(b), and write $s_j := u_j / sqrt((j+1)(j+2))$ for $0 <= j < n - 1$. Directly from the definition of $H_n$, the first entry is $(H_n u)_0 = sum_(j=0)^(n-2) s_j$, and each subsequent entry $i + 1$ ($0 <= i < n - 1$) is
$ (H_n u)_(i+1) = (sum_(j > i) s_j) - (i + 1) s_i. $
Appending one coordinate $u_(m)$ ($n = m + 2$) shifts every prefix entry $i <= m$ by $+s_m$ and sets the final entry to $-(m + 1) s_m$:
$ (H_(m+2) u)_i = (H_(m+1) u_(<m))_i + s_m quad (0 <= i <= m), wide (H_(m+2) u)_(m+1) = -(m + 1) s_m. $

*Zero-sum property by induction on $m$:* For $m = 0$ ($n = 1$), the empty sum is $0$. For the inductive step, summing over $i = 0, dots, m + 1$ yields
$ sum_(i=0)^(m+1) (H_(m+2) u)_i = (sum_(i=0)^m (H_(m+1) u_(<m))_i) + (m + 1) s_m - (m + 1) s_m = 0. $

*Euclidean isometry by induction on $m$:* For $m = 0$, both sides are $0$. For the inductive step, expanding squares and invoking the zero-sum property $sum_(i=0)^m (H_(m+1) u_(<m))_i = 0$ cancels the cross term identically:
$ sum_(i=0)^(m+1) (H_(m+2) u)_i^2 &= sum_(i=0)^m ((H_(m+1) u_(<m))_i^2 + 2 s_m (H_(m+1) u_(<m))_i + s_m^2) + (m + 1)^2 s_m^2 \
&= sum_(j=0)^(m-1) u_j^2 + (m + 1)(m + 2) s_m^2 = sum_(j=0)^m u_j^2, $
since $(m + 1)(m + 2) s_m^2 = u_m^2$.

*Orthonormality by polarization:* For all $u, v in RR^(n-1)$, expanding $||H_n (u + v)||_2^2 = ||u + v||_2^2$ and subtracting $||H_n u||_2^2 = ||u||_2^2$ and $||H_n v||_2^2 = ||v||_2^2$ yields $(H_n u)^top (H_n v) = u^top v$. Setting $u = e_i$, $v = e_j$ gives $(H_n^top H_n)_(i, j) = delta_(i, j)$, i.e., $H_n^top H_n = I_(n-1)$. Consequently $H_n^top (H_n u) = u$ and $ln sqrt(det(H_n^top H_n)) = ln 1 = 0$.

#heading(level: 2, numbering: none)[B.2 Log-space `Simplex` Jacobian collapse]

For $K >= 2$ and $0 <= k <= K - 2$, each coordinate's stick-breaking Jacobian term is $ell_("rem", k) + ell_("stick", k) + ell_("1-stick", k)$, where $ell_("1-stick", j) := -softplus(z_j)$ and $ell_("rem", k) = sum_(j < k) ell_("1-stick", j)$. Summing over $k = 0, dots, K - 2$ and exchanging summation order counts how many indices $k > j$ lie in ${0, dots, K - 2}$, which is $(K - 2) - j$:
$ sum_(k=0)^(K-2) ell_("rem", k) = sum_(j=0)^(K-2) (K - 2 - j) ell_("1-stick", j). $
Adding the diagonal $ell_("1-stick", j)$ term increments the integer weight from $K - 2 - j$ to $K - 1 - j$, establishing @eq:simplex_logjac directly.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
Automated coding, literature-search, formalization, and review tools assisted with theorem proving, literature verification, and drafting of this manuscript. The author bears full responsibility for all mathematical proofs, scientific claims, and verification conclusions.
