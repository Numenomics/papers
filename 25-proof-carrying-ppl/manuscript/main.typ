#import "../../shared/typst/paper.typ": *

#let RR = math.bb("R")
#let NN = math.bb("N")
#let ZZ = math.bb("Z")
#let EE = math.bb("E")
#let ENN = $RR_(>= 0)^infinity$
#let ind = math.bold("1")
#let diag = math.op("diag")
#let tr = math.op("tr")
#let bind = math.op(".bind")
#let map = math.op(".map")
#let detk = math.op("det")
#let id = math.op("id")
#let withDensity = math.op(".withDensity")
#let margLogZ = math.op("marginalLogZ")
#let logQuad = math.op("LogQuad")
#let logQuadMv = math.op("LogQuadMv")
#let log1p = math.op("log1p")
#let expm1 = math.op("expm1")
#let log1pExp = math.op("log1pExp")
#let sigmoid = math.op("sigmoid")
#let logit = math.op("logit")
#let logDiffExp = math.op("logDiffExp")
#let logMix = math.op("logMix")
#let cloglogInv = math.op("cloglogInv")
#let fs = math.italic("fs")
#let gs = math.italic("gs")
#let tab(body) = {
  set text(size: 8.2pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 3.5pt))
  body
}

#show: paper.with(
  title: "Proof-Carrying Compilation for Probabilistic Programming",
  subtitle: "Exact Measure-Preserving Structural Passes with Minimal-TCB Certificate Replay",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Modern probabilistic programming compilers apply structural transformations (floating-point stabilization, discrete dynamic-programming marginalization, conjugate Gaussian elimination, and hierarchical non-centering) before handing a target density to a posterior sampler. A subtle defect in any pass, such as dropping a Jacobian factor, leaking an eliminated variable into a support bound, or multiplying a missing observation by a non-finite placeholder, silently alters the posterior distribution and model evidence without tripping runtime diagnostics. We introduce a proof-carrying compiler architecture for probabilistic programming grounded in exact unnormalized-measure soundness: every rewrite maps a measure $mu$ on space $X$ to a reduced measure $nu$ on space $Y$ together with a Markov kernel $K : Y arrow.r.squiggly X$ satisfying $nu bind K = mu$. Because this relation equates unnormalized measures identically, every certified pass preserves both posterior expectations and exact marginal evidence, and passes compose sequentially through Markov-kernel composition. Preceded by a static Pass 0 enforcing order-preserving subsequence dimension broadcasting and exhaustive Boolean typing, we formalize eight constrained-frame structural passes in Lean 4: expression-level floating-point stabilization, exact hidden Markov model forward marginalization with leave-one-out deletion identities, univariate and multivariate centered and non-centered block-diagonal quadratic elimination, multi-observation masked affine-Gaussian elimination with $0 dot "NaN"$-safe pre-read branching, and automatic hierarchical non-centering. Alongside these passes, we prove cylindrical support-exhaustiveness and exact normalization-provenance theorems with explicit counterexamples. The formalization sits within a 4,490-theorem/lemma Lean 4 corpus (4,375 core on Lean 4.37.0 and 115 overlap on Lean 4.24.0, including 7 same-line `@[simp]` declarations; 4,483 line-leading), with zero `sorry` placeholders across the core and overlap libraries (excluding statement-only challenge stubs) and zero custom axioms. To keep the optimizing compiler untrusted, each pass emits a canonical SHA-256-sealed structural certificate checked by a small, memory-safe, zero-`unsafe` replay verifier with a decoupled linear-time Farkas arithmetic proof checker for precision positivity. Below the certified IR, lowering implements branch-isolated short-circuiting, lane-sliced vectorization, and branch-free domain/overflow witness guards. We validate lowering through two-layer differential verification: Layer 1 performs grammar-directed AST/DAG fuzzing with primal-to-gradient central finite-difference checks and structural linearity guards, and Layer 2 sweeps a 23-value IEEE-754 edge-value matrix checking finite/non-finite primal parity, compiled-gradient HVP finite differences, and IR-level scalar first-derivative agreement with explicit exclusions. A three-tier assumption ledger tracks trust boundaries across compilations. We evaluate the zero-C++ proof-carrying native pipeline across 26 native benchmark models (104 runs; 3 of 26 models trigger certified Passes 1/3/4/5, while the remaining 23 execute lowering and/or `Tested` Pass 6 bijectors). It compiles in 29 ms median, finishes end-to-end in 0.42 s median, and achieves 88.5% Standard+ accuracy, 84.6% Precision, 98.1% reliability, zero silent failures, and 676.9 median true split-reference Bias-ESS/s (313.7 median Bias-ESS).
  ],
  keywords: (
    "probabilistic programming",
    "proof-carrying code",
    "verified compilation",
    "Markov kernels",
    "exact marginalization",
    "Farkas certificates",
    "trusted computing base",
  ),
  bib-path: "/25-proof-carrying-ppl/manuscript/references.bib",
)

= Introduction

Probabilistic programming languages (PPLs) separate statistical modeling from inference. Users write a declarative model describing priors, latent variables, and likelihoods, while a compiler lowers that model into an executable log-density and gradient oracle for Hamiltonian Monte Carlo, variational inference, or sequential Monte Carlo. To make inference tractable on hierarchical, sequential, or missing-data models, modern PPL compilers perform structural transformations before sampling: they stabilize floating-point expressions, sum out discrete hidden Markov chains via dynamic programming @rabiner1989tutorial @scott2002bayesian, integrate out conditionally Gaussian latent blocks @rue2005gaussian @murray2018delayed @obermeyer2019tensor @lai2023marginalized, and automatically non-center hierarchical priors to flatten funnel geometry @papaspiliopoulos2007general @gorinova2020automatic.

These passes routinely reduce sampling dimension by an order of magnitude and repair pathological curvature, yet they also create a silent failure surface. Unlike a syntax error or a runtime crash, an unsound structural rewrite produces a finite, smooth log-density for the wrong target measure. Dropping a log-Jacobian term, integrating out a latent variable that still appears inside another variable's support bound, multiplying a masked `NaN` placeholder by zero, or dividing by a hierarchical scale parameter at the funnel neck $tau = 0$ can alter posterior expectations and marginal likelihoods while every convergence diagnostic ($hat(R)$, effective sample size, energy transitions) looks healthy.

Two standard approaches exist for compiler assurance, and both leave a gap for structural probabilistic compilation:
+ *Full compiler verification* proves the entire optimizing compiler correct inside an interactive theorem prover, following CompCert @leroy2009formal and CakeML @kumar2014cakeml @tan2019cakeml. In probabilistic programming, ProbCompCert @tassarotti2023verified pioneered Coq verification of density compilation for a scalar subset of Stan, and Zar @bagnall2023zar verified compilation of discrete `cpGCL` programs with loops into coin-flipping samplers. Yet verifying complex pattern-matching optimizers, heuristic graph matchers, and multivariate linear-algebra planners end-to-end carries steep proof-maintenance cost and couples semantic assurance to every optimization heuristic.
+ *Post-hoc numerical auditing* compares compiled and uncompiled log-densities at finitely many test points. Sampling finite probes catches gross algebraic mistakes on visited regions, but cannot rule out bugs supported on unvisited tails, measure-zero singularities such as $tau = 0$, invalid support-bound dependencies, or normalization-constant shifts that cancel in Metropolis--Hastings ratios yet corrupt Bayes factors and model evidence.

We adapt *proof-carrying code* @necula1997pcc and *translation validation* @pnueli1998translation @necula2000translation @tristan2008formal @tristan2010simple to probabilistic programming. The compiler optimizer remains untrusted and free to use arbitrary pattern matching, graph search, and numerical heuristics. Whenever it transforms a constrained-frame density intermediate representation (IR), it emits a compact, canonical, SHA-256-sealed *rewrite certificate* witnessing the structural transformation and its arithmetic side conditions. Before the compiled target executes, a small, deterministic, memory-safe *replay verifier* checks each certificate against the pre- and post-rewrite IRs. The verifier contains zero `unsafe` code, no floating-point heuristics, no external cryptographic or JSON libraries, and no embedded SMT solver; it depends only on a companion model/IR crate for IR definitions, content hashing, and pure-Rust FIPS 180-4 SHA-256.

The semantic foundation of this architecture is *exact unnormalized-measure soundness*. Instead of proving density equivalence only up to an unknown normalizing constant, every certified pass witnesses a measure $nu$ on reduced space $Y$ and a Markov kernel $K : Y arrow.r.squiggly X$ such that pushing $nu$ back through $K$ recovers the original unnormalized measure $mu$ identically:
$ nu bind K = mu. $ <eq:sound_intro>
Equating unnormalized measures directly has three consequences. First, every certified pass preserves total mass ($nu(Y) = mu(X)$), which yields exact marginal evidence for Bayes factors and leave-one-out predictive scoring. Second, any measurable expectation under $mu$ equals the corresponding expectation under $nu$ composed with conditional reconstruction $K$, so sampling $y ~ nu$ and drawing $x ~ K(y, dot)$ yields exact draws from $mu / mu(X)$. Third, certified passes compose sequentially by Markov-kernel composition ($K_1 compose_k K_2$) without re-proving end-to-end interactions.

*Contributions.* This paper makes four technical contributions:
+ *Static type/broadcast discipline and compositional unnormalized-measure semantics (Section 2).* We define a constrained-frame additive log-density IR with explicit execution stages, dimension kinds, coordinate frames, and a Pass 0 static discipline enforcing order-preserving subsequence dimension broadcasting and exhaustive Boolean typing across type-checking, lowering, and reference evaluation. We establish exact unnormalized-measure soundness (Definition 1, Theorem 1) covering total-mass preservation, posterior expectation invariance, sequential composition, and deterministic pushforward lifting.
+ *Eight certified constrained-frame structural passes (Section 3, Theorems 2--8).* We formalize and prove exact unnormalized-measure soundness for eight passes in Lean 4 @demoura2021lean4 over Mathlib's Markov-kernel library @mathlib2020lean @degenne2025kernels. They cover: (Pass 1) ten expression-level floating-point stabilization rules with strict $(0, 1)$ domain and bitwise equality-taint guards; (Pass 3) exact HMM forward marginalization with forward-filtering backward-sampling (FFBS) reconstruction and single-sweep deletion leave-one-out (LOO) identities; (Pass 4a) centered 1D block-diagonal quadratic elimination with West's online sufficient-statistics recurrence @west1979updating and Farkas precision positivity; (Pass 4b) centered multivariate $K$-dimensional Cholesky and cancellation-free augmented-QR elimination via Haar change of variables; (Pass 4c--4d) 1D and multivariate non-centered quadratic elimination valid identically at the funnel neck $tau = 0$ and for rank-deficient scale matrices; (Pass 4e) multi-observation masked affine-Gaussian elimination with $0 dot "NaN"$-safe pre-read branching and observational invariance of missing entries; and (Pass 5) automatic hierarchical Gaussian non-centering under arbitrary measurable likelihoods.
+ *Support exhaustiveness, normalization provenance, and necessary counterexamples (Section 4, Theorems 9--10).* We prove that syntactic non-reference of eliminated variables in support bounds induces cylindrical support factorization lifting Passes 3--5 onto restricted domains, paired with a GARCH-style dependent-support counterexample ($beta < 1 - alpha$). We also prove that DAG-ordered, uniquely prior-covered, modifier-free, support-matched models integrate to exact total mass $1$, paired with three concrete counterexamples (truncated support mismatch, duplicate priors, and raw potential shifts).
+ *Minimal-TCB certificate replay, sound lowering, two-layer differential verification, and empirical evaluation (Sections 5--6).* We specify the canonical SHA-256 certificate wire format, the global verification contract, an $O("nodes")$ overflow-checked Farkas linear-arithmetic proof checker, branch-isolated short-circuiting and lane-sliced lowering with branch-free domain/overflow witness guards, and a three-tier assumption ledger (`Proved` / `Tested` / `Assumed`). The Lean 4 proof corpus contains 4,490 machine-checked theorems and lemmas (4,375 core on Lean 4.37.0 and 115 overlap on Lean 4.24.0, including 7 same-line `@[simp]` declarations; 4,483 line-leading), with zero `sorry` across the core and overlap libraries (excluding statement-only challenge stubs) and zero custom axioms, including 299 axiom-audited compiler declarations. The safe replay verifier totals 5,847 non-comment lines of Rust, plus an 8,448-raw-line companion model/IR dependency closure housing pure-Rust FIPS 180-4 SHA-256 (358 raw lines), density content hashing, and IR types. We validate lowering through two-layer differential verification (Layer 1 grammar-directed AST/DAG fuzzing with primal-to-gradient central finite-difference checks and structural linearity guards; Layer 2 a 23-value IEEE-754 edge-value matrix checking finite/non-finite primal parity, compiled-gradient HVP finite differences, and IR-level scalar first-derivative agreement with explicit exclusions) and adversarial fault-injection tests. Across 26 native benchmark models (3 of 26 triggering certified Passes 1/3/4/5 and 23 executing lowering and/or `Tested` Pass 6 bijectors), the native pipeline achieves 29 ms median compile time, 0.42 s median end-to-end total time, 88.5% Standard+, 84.6% Precision, 98.1% reliability, 0 silent failures, and 676.9 median true split-reference Bias-ESS/s.

Section 7 situates this architecture against verified PPL compilers, symbolic marginalizers, and proof-carrying verification systems. Section 8 discusses limitations and artifact availability. Complete algebraic, measure-theoretic, and wire-format derivations appear in Appendices A--C.

= Additive Log-Density IR and Exact Unnormalized-Measure Soundness

Structural passes operate on a typed, first-order probabilistic intermediate representation whose denotation is an unnormalized measure over a constrained parameter space. Keeping rewrites strictly in the constrained frame separates algebraic and measure-theoretic simplification from unconstrained bijector Jacobians.

== Core IR syntax and semantic invariants

A constrained-frame density specification tracks four static metadata domains:
- *Execution stages* $"Stage" ::= "Static" | "Data" | "Param" | "Draw"$, totally ordered $"Static" < "Data" < "Param" < "Draw"$. Stage discipline ensures that missingness masks and plate index maps verified as $"Data"$ never depend on latent parameters.
- *Dimension kinds* $"DimKind" ::= "Set" | "Seq" | "Nested"$, distinguishing unordered plates (exchangeable blocks in Gaussian elimination), sequential time axes (Markov chains in HMM marginalization), and nested ragged scopes.
- *Coordinate frames* $"Frame" ::= "Constrained" | "Unconstrained"$. Every structural rewrite certified in this paper transforms a `Density<Constrained>` into a `Density<Constrained>` carrying zero bijector Jacobians. Unconstrained support bijectors and their log-determinant Jacobians are attached strictly later in a separate lowering stage.
- *Verification evidence tiers* $"Evidence" ::= "Proved" | "Tested" | "Assumed"$, tagging every compiler decision so downstream receipts distinguish machine-checked rewrites from empirically tested lowerings and unproved front-end importers.

At the semantic level, let $(X, Sigma_X)$ be a measurable space representing the constrained state variables. A *log-density factor* on $X$ is a pair $f = ("fn"_f, h_f)$ where $"fn"_f : X -> RR$ is measurable. A *density specification* is a pair $cal(D) = chevron.l "base", fs chevron.r$ consisting of a reference measure $"base"$ on $X$ (typically Lebesgue measure restricted to declared supports, or counting measure on discrete coordinates) and a finite list of measurable log-factors $fs = [f_1, dots, f_m]$.

Given $cal(D) = chevron.l "base", fs chevron.r$, define its total log-density and Radon--Nikodym density valued in $ENN = [0, infinity]$ by
$ L_cal(D)(x) := sum_(f in fs) "fn"_f (x), wide rho_cal(D)(x) := "ofReal"(exp(L_cal(D)(x))). $ <eq:density_def>
Because finite sums of measurable real functions are measurable and $"ofReal" compose exp : RR -> ENN$ is continuous (hence measurable), $rho_cal(D)$ is measurable for every specification $cal(D)$.

#definition(title: "Denotational semantics of the additive log-density IR")[
  The denotation of $cal(D) = chevron.l "base", fs chevron.r$ is the unnormalized measure on $(X, Sigma_X)$ obtained by tilting $"base"$ with $rho_cal(D)$:
  $ bracket.l.stroked chevron.l "base", fs chevron.r bracket.r.stroked := "base" withDensity (x |-> "ofReal"(exp(sum_(f in fs) "fn"_f (x)))). $ <eq:denote>
  Explicitly, for every measurable set $A in Sigma_X$, $bracket.l.stroked cal(D) bracket.r.stroked(A) = integral_A "ofReal"(exp(L_cal(D)(x))) dif "base"(x)$.
]

#proposition(title: "Algebraic laws of additive density specifications")[
  For any measurable space $(X, Sigma_X)$, base measure $"base"$, lists of measurable log-factors $fs, gs$, and constant $c in RR$:
  + *Empty factor list:* $bracket.l.stroked chevron.l "base", [] chevron.r bracket.r.stroked = "base"$.
  + *Sequential factoring:* $bracket.l.stroked chevron.l "base", fs "++" gs chevron.r bracket.r.stroked = bracket.l.stroked chevron.l bracket.l.stroked chevron.l "base", fs chevron.r bracket.r.stroked, gs chevron.r bracket.r.stroked$.
  + *Permutation invariance:* if $fs$ is a permutation of $gs$, then $bracket.l.stroked chevron.l "base", fs chevron.r bracket.r.stroked = bracket.l.stroked chevron.l "base", gs chevron.r bracket.r.stroked$.
  + *Constant scaling:* prepending the constant log-factor $x |-> c$ scales the denoted measure by $"ofReal"(exp(c))$:
    $ bracket.l.stroked chevron.l "base", [c] "++" fs chevron.r bracket.r.stroked = "ofReal"(exp(c)) dot bracket.l.stroked chevron.l "base", fs chevron.r bracket.r.stroked. $ <eq:const_scale>
]

#proof[
  (1) The empty sum is $0$ and $"ofReal"(exp(0)) = 1$, so $"base" withDensity(1) = "base"$.
  (2) By $exp(a + b) = exp(a) exp(b)$ and non-negativity of $exp$, $rho_(chevron.l "base", fs "++" gs chevron.r)(x) = rho_(chevron.l "base", fs chevron.r)(x) dot rho_(chevron.l "base", gs chevron.r)(x)$, so $"withDensity"_("mul")$ yields sequential composition.
  (3) Addition on $RR$ is commutative and associative, so permuting $fs$ preserves $L_cal(D)(x)$ pointwise for every $x in X$.
  (4) For any measurable $A in Sigma_X$, $integral_A "ofReal"(exp(c + L_fs (x))) dif "base"(x) = "ofReal"(exp(c)) integral_A rho_fs (x) dif "base"(x)$ by homogeneity of the Lebesgue integral.
]

== Pass 0: Static type and order-preserving broadcast discipline

Before any structural transformation runs, Pass 0 statically validates every model expression, initializer, missingness mask, and emitted quantity against two strict well-formedness invariants shared identically across type-checking, executable density lowering, and the reference interpreter:
+ *Order-preserving subsequence dimension broadcasting.* Every tensor expression carries an ordered list of typed dimension identifiers (`DimId`). Combining two dimension lists $d_1, d_2$ succeeds if and only if: (a) $d_1 = d_2$, (b) either list is scalar (`[]`), or (c) both lists have distinct axes and one is a strict order-preserving subsequence of the other (returning the superset layout). Extending to $n$-ary operations requires every operand to be scalar, identical to, or an order-preserving subsequence of a single maximal-rank operand. Transposed equal-length axes (e.g., $[A, B]$ vs. $[B, A]$), out-of-order subset broadcasts (e.g., $[B, A]$ vs. $[A, B, C]$), repeated-axis mismatches (e.g., $[N, N]$ vs. $[N]$), and implicit outer products between distinct dimensions are rejected statically. Enforcing identical subsequence semantics across Pass 0, lowering, and reference evaluation eliminates silent axis-permutation bugs in plated hierarchical models.
+ *Exhaustive Boolean type enforcement.* The type system distinguishes `Bool` from numeric types (`Real`, `Int`, and bounded `Index`) across every elementwise operator (`MapOp`), deterministic variable initializer, missingness mask (`| mi`), conditional guard (`select`), and emitted quantity. Logical operators (`&&`, `||`, `!`), missingness masks, and `select` conditions require `Bool` operands, and `select` branches must agree on whether they are `Bool` or numeric. Arithmetic operators reject `Bool` arguments, and deterministic initializers and emits must match their declared `Bool` or numeric type without implicit coercion.

== Exact unnormalized-measure soundness

Let $(X, Sigma_X)$ and $(Y, Sigma_Y)$ be measurable spaces. A *Markov kernel* $K : Y arrow.r.squiggly X$ assigns to each $y in Y$ a probability measure $K(y, dot)$ on $(X, Sigma_X)$ (so $K(y, X) = 1$ for all $y in Y$) such that $y |-> K(y, A)$ is measurable for every $A in Sigma_X$. Given a measure $nu$ on $Y$, its *bind* (semidirect pushforward) along $K$ is the measure $nu bind K$ on $X$ defined by
$ (nu bind K)(A) := integral_Y K(y, A) dif nu(y) quad (A in Sigma_X). $ <eq:bind_def>

#definition(title: "Exact unnormalized-measure soundness")[
  Given a source measure $mu$ on $(X, Sigma_X)$, a *sound rewrite* from $X$ to $Y$ is a triple $(nu, K, pi)$ consisting of a reduced measure $nu$ on $(Y, Sigma_Y)$, a Markov kernel $K : Y arrow.r.squiggly X$, and a proof $pi$ that
  $ nu bind K = mu. $ <eq:sound_rewrite>
]

Intuitively, $nu$ is the target measure seen by the sampler after eliminating or reparameterizing latent variables, and $K$ is the exact conditional reconstruction kernel that transports a draw $y in Y$ back to a joint draw $x in X$. @eq:sound_rewrite is strictly stronger than posterior equivalence up to an additive log-constant: it equates the unnormalized measures on every measurable set, including the whole space.

#theorem(title: "Evidence preservation, posterior invariance, composition, and deterministic lifting")[
  Let $(X, Sigma_X)$, $(Y, Sigma_Y)$, and $(Z, Sigma_Z)$ be measurable spaces.
  + *Exact marginal evidence preservation:* For any sound rewrite $(nu, K, pi)$ of $mu$ from $X$ to $Y$,
    $ nu(Y) = mu(X). $ <eq:preserves_univ>
  + *Posterior expectation invariance:* For every measurable $g : X -> ENN$,
    $ integral_X g(x) dif mu(x) = integral_Y (integral_X g(x) K(y, dif x)) dif nu(y). $ <eq:post_expect>
    Therefore, whenever $0 < mu(X) < infinity$, sampling $y ~ nu / nu(Y)$ and $x | y ~ K(y, dot)$ produces exact draws from the normalized posterior $mu / mu(X)$.
  + *Sequential composition:* If $r_1 = (nu_1, K_1, pi_1)$ is a sound rewrite of $mu$ from $X$ to $Y$ and $r_2 = (nu_2, K_2, pi_2)$ is a sound rewrite of $nu_1$ from $Y$ to $Z$, then $(nu_2, K_1 compose_k K_2, pi_(12))$ is a sound rewrite of $mu$ from $X$ to $Z$, where $(K_1 compose_k K_2)(z, A) := integral_Y K_1 (y, A) K_2 (z, dif y)$.
  + *Deterministic pushforward lifting:* If $f : Y -> X$ is measurable and $nu map f = mu$, then $(nu, detk(f), pi_f)$ is a sound rewrite of $mu$, where $detk(f)(y) = delta_(f(y))$.
  + *Identity and factor permutation:* For any measure $mu$, $(mu, id, pi_"refl")$ is a sound rewrite; permuting factors of $chevron.l "base", fs chevron.r$ yields a sound rewrite via $K = id$.
]

#proof[
  (1) Because $K$ is a Markov kernel, $K(y, X) = 1$ for every $y in Y$. Evaluating @eq:sound_rewrite on $A = X$ gives
  $ nu(Y) = integral_Y 1 dif nu(y) = integral_Y K(y, X) dif nu(y) = (nu bind K)(X) = mu(X). $
  (2) By standard monotone convergence from indicator functions $g = ind_A$, integrating $g$ against $nu bind K$ yields $integral_X g dif (nu bind K) = integral_Y (integral_X g(x) K(y, dif x)) dif nu(y)$, which equals $integral_X g dif mu$ by @eq:sound_rewrite. Dividing by $nu(Y) = mu(X) in (0, infinity)$ yields exact equality of posterior expectations (proved analytically here; parts (1) and (3)--(5) are mechanized in Lean 4, Section 8.2).
  (3) The composition $K_1 compose_k K_2$ of two Markov kernels is Markov because $(K_1 compose_k K_2)(z, X) = integral_Y K_1 (y, X) K_2 (z, dif y) = integral_Y 1 K_2 (z, dif y) = 1$. For any measurable $A in Sigma_X$, Fubini--Tonelli for kernels gives
  $ (nu_2 bind (K_1 compose_k K_2))(A) &= integral_Z (integral_Y K_1 (y, A) K_2 (z, dif y)) dif nu_2 (z) \
    &= integral_Y K_1 (y, A) dif (nu_2 bind K_2)(y) = ((nu_2 bind K_2) bind K_1)(A). $
  Substituting $nu_2 bind K_2 = nu_1$ and $nu_1 bind K_1 = mu$ yields $nu_2 bind (K_1 compose_k K_2) = mu$.
  (4) For any measurable $A in Sigma_X$, $(nu bind detk(f))(A) = integral_Y delta_(f(y))(A) dif nu(y) = integral_Y ind_(f^(-1)(A))(y) dif nu(y) = nu(f^(-1)(A)) = (nu map f)(A) = mu(A)$.
  (5) Follows from (4) with $f = id$ and Proposition 1(3).
]

Theorem 1 allows our compiler pipeline to verify each structural pass locally in isolation: chaining eight passes $P_1, P_3, P_(4a), dots, P_5$ composes their reconstruction kernels $K_1 compose_k dots compose_k K_r$ automatically while keeping exact total mass intact.

= Eight Certified Constrained-Frame Structural Rewrites

@tab:passes summarizes the eight constrained-frame compiler passes formalized under Definition 1. Pass 1 stabilizes scalar expressions in place; Pass 3 eliminates discrete Markov state sequences; Passes 4a--4e eliminate centered, non-centered, multivariate, and masked multi-observation conditionally Gaussian plates; and Pass 5 non-centers arbitrary hierarchical Gaussian priors regardless of likelihood conjugacy. Sufficient-statistic aggregation (`pass2:sufficient_stats`) is emitted as a reporting label attached to certified Pass 4 Gaussian eliminations, not as a standalone pass.

#figure(
  tab(
    table(
      columns: (auto, 1.3fr, 1.1fr, 1.4fr, auto),
      align: (left, left, left, left, center),
      table.hline(stroke: 1pt),
      table.header([*Pass*], [*Transformation*], [*Space Map*], [*Kernel $K$ & Key Side Condition*], [*Thm.*]),
      table.hline(stroke: 0.5pt),
      [1], [Expression FP stabilization (10 rules)], [$X -> X$], [$id$; strict $(0,1)$ for `logMix`; no bitwise `Eq`/`Ne` taint], [Thm. 2],
      [3], [HMM forward marginalization + LOO], [$Theta times S^T -> Theta$], [Discrete posterior (FFBS); finite path sum], [Thm. 3],
      [4a], [Centered 1D block-diag `LogQuad`], [$Theta times RR^G -> Theta$], [$product_g cal(N)(b_g / P_g, P_g^(-1))$; Farkas $P_g > 0$; West online], [Thm. 4],
      [4b], [Centered MV $K$-D `LogQuad` + QR], [$Theta times (RR^K)^G -> Theta$], [$product_g cal(N)(m_g, (L_g L_g^top)^(-1))$; $det L_g != 0$; Haar cov.], [Thm. 5],
      [4c], [Non-centered 1D `LogQuad`], [$Theta times RR^G -> Theta$], [$product_g cal(N)(b_g / P_g, P_g^(-1))$; $P_z >= 1$ for all $tau in RR$], [Thm. 6],
      [4d], [Non-centered MV $K$-D `LogQuad`], [$Theta times (RR^K)^G -> Theta$], [$product_g cal(N)(m_g, (U_g^top U_g)^(-1))$; $P_z succ.eq I_K$ for all $L_0$], [Thm. 6],
      [4e], [Multi-obs masked affine `LogQuad`], [$Theta times RR^G -> Theta$], [$product_g cal(N)(eta_g / Lambda_g, Lambda_g^(-1))$; $"Data"$ mask; pre-read branch], [Thm. 7],
      [5], [Hierarchical Gaussian non-centering], [$Theta times RR^G -> Theta times RR^G$], [$detk((theta, z) |-> (theta, mu + sigma dot.o z))$; $sigma > 0$; any $L$], [Thm. 8],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [The eight certified constrained-frame structural passes. Every pass satisfies exact unnormalized-measure soundness ($nu bind K = mu$) in Lean 4 and emits a replay-verifiable structural certificate.],
) <tab:passes>

== Pass 1: Expression-level floating-point stabilization

Textbook formulas such as $log(1 + exp(x))$ or $log(exp(a) + exp(b))$ overflow IEEE-754 binary64 arithmetic for moderate arguments ($x > 710$) and lose precision to catastrophic cancellation near zero. Pass 1 rewrites unstable subexpressions into real-equivalent stabilized operators before lowering to numerical kernels, while enforcing two subtle safety invariants: domain equivalence for `logMix` and signed-zero isolation from bitwise equality checks.

#theorem(title: "Pass 1: Expression-level floating-point stabilization")[
  Let $cal(D) = chevron.l "base", fs_1 "++" [f] "++" fs_2 chevron.r$ be a density specification on $(X, Sigma_X)$, and let $g$ be a measurable log-factor satisfying $"fn"_f (x) = "fn"_g (x)$ for all $x in X$. Then replacing $f$ with $g$ induces a sound rewrite $(bracket.l.stroked chevron.l "base", fs_1 "++" [g] "++" fs_2 chevron.r bracket.r.stroked, id, pi)$. In particular, all ten scalar identities in @tab:fp_rules hold identically over $RR$ on their stated domains, and the branch exponents satisfy:
  + for $log1pExp(x) = "if" x > 0 "then" x + log1p(exp(-x)) "else" log1p(exp(x))$, the exponential argument is always $<= 0$;
  + for $log(exp(a) + exp(b)) = "if" b < a "then" a + log1pExp(b - a) "else" b + log1pExp(a - b)$, the shifted difference is always $<= 0$;
  + for $logMix(p, a, b)$ with $0 < p < 1$, letting $u = log p + a$, $v = log1p(-p) + b$, and $m = max(u, v)$, both shifted exponents satisfy $u - m <= 0$ and $v - m <= 0$.
]

#figure(
  tab(
    table(
      columns: (auto, 1.4fr, 1.6fr, 1.0fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Rule*], [*Unstable LHS*], [*Stabilized RHS*], [*Domain / Guard*]),
      table.hline(stroke: 0.5pt),
      [`LogOneAdd`], [$log(1 + x)$ or $log(x + 1)$], [$log1p(x)$], [Identical ($x > -1$)],
      [`ExpSubOne`], [$exp(x) - 1$ or $exp(x) + (-1)$], [$expm1(x)$], [Identical ($x in RR$)],
      [`LogOneAddExp`], [$log(1 + exp(x))$ or $log1p(exp(x))$], [$log1pExp(x)$], [Identical ($x in RR$)],
      [`LogSigmoid`], [$log(sigmoid(x))$], [$-log1pExp(-x)$], [Identical ($x in RR$)],
      [`LogOneSubSigmoid`], [$log(1 - sigmoid(x))$], [$-log1pExp(x)$], [Identical ($x in RR$)],
      [`LogAddExpSelect`], [$log(exp(a) + exp(b))$], [$"select"(a > b, a + log1pExp(b - a), b + log1pExp(a - b))$], [Identical ($a, b in RR$)],
      [`LogDiffExp`], [$log(exp(a) - exp(b))$], [$logDiffExp(a, b)$], [Identical ($b < a$)],
      [`LogDivOneSub`], [$log(x / (1 - x))$], [$logit(x)$], [Identical ($0 < x < 1$)],
      [`CloglogInv`], [$1 - exp(-exp(x))$], [$cloglogInv(x) = -expm1(-exp(x))$], [Identical ($x in RR$)],
      [`LogMix`], [$log(p exp(a) + (1 - p) exp(b))$], [$logMix(p, a, b)$], [Strict $0 < p < 1$ proved],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [The ten syntactic stabilization rules certified by Pass 1. Both operands of commutative additions and multiplications may appear in either order. Except for `LogMix`, both sides share identical real domains.],
) <tab:fp_rules>

#proof[
  If $"fn"_f (x) = "fn"_g (x)$ for all $x in X$, then $L_cal(D)(x) = L_(cal(D)')(x)$ pointwise, so $bracket.l.stroked cal(D) bracket.r.stroked = bracket.l.stroked cal(D)' bracket.r.stroked$ and Theorem 1(5) supplies the identity kernel. For `LogAddExpSelect`, factoring $exp(a) + exp(b) = exp(a)(1 + exp(b - a))$ yields $log(exp(a) + exp(b)) = a + log1pExp(b - a)$, and branching on $b < a$ guarantees the exponent is non-positive. For `LogOneSubSigmoid`, $1 - (1 + exp(-x))^(-1) = (1 + exp(x))^(-1) = sigmoid(-x)$, whose logarithm is $-log1pExp(x)$. For `LogDiffExp` with $b < a$, $exp(a) - exp(b) = exp(a)(-expm1(b - a))$ with $-expm1(b - a) > 0$, giving $a + log(-expm1(b - a)) = a + log1p(-exp(b - a))$. For `LogMix` with $0 < p < 1$, $exp(u) = p exp(a)$ and $exp(v) = (1 - p) exp(b)$, so factoring $exp(m)$ gives $m + log(exp(u - m) + exp(v - m))$ with $u - m <= 0$ and $v - m <= 0$. Remaining identities follow by definition and algebra (Appendix A.1).
]

*Strict $(0, 1)$ domain proof and signed-zero equality-taint exclusion.* Two implementation guards bridge real equivalence to floating-point safety in the replay checker. First, `LogMix` requires a syntactic proof of $0 < p < 1$, because for $p > 1$ the unstabilized expression $p exp(a) + (1 - p) exp(b)$ can remain positive while $log(1 - p)$ inside `logMix` is undefined. The checker accepts $p$ only when it traces acyclically to a literal in $(0, 1)$, a `sigmoid` output, or a *state variable* declared with support $(0, 1)$; it rejects unchecked data inputs and variables shadowed by a `Scan` loop carry. Second, reference semantics compares floating-point operands of `Eq`/`Ne` by IEEE-754 bit pattern. Real-equivalent identities that alter signed zero, such as $log(1 + (-0.0)) = +0.0$ versus $log1p(-0.0) = -0.0$ or $exp(-0.0) - 1 = +0.0$ versus $expm1(-0.0) = -0.0$, could therefore flip a branch. The checker runs a backward taint pass from all `Eq`/`Ne` operands (propagating through deterministic initializers and `Scan` carries, and conservatively tainting all expressions when an opaque call coexists with equality) and rejects any stabilization site inside the tainted set.

== Pass 3: Exact HMM forward marginalization, FFBS reconstruction, and deletion LOO

Continuous gradient-based samplers cannot differentiate through discrete latent states. Consider a discrete hidden Markov model over a sequence of length $T = n + 1$ with finite state space $cal(S) = {0, dots, S - 1}$ ($S >= 1$). Given continuous parameters $theta in Theta$, initial weights $pi(theta) : cal(S) -> ENN$, transition matrix $A(theta) : cal(S) times cal(S) -> ENN$, and emission weights $e(theta) : {0, dots, n} times cal(S) -> ENN$, the unnormalized joint weight of a state path $z : {0, dots, n} -> cal(S)$ is
$ w(theta, z) := pi(theta, z_0) e(theta, 0, z_0) product_(t=0)^(n-1) A(theta, z_t, z_(t+1)) e(theta, t + 1, z_(t+1)). $ <eq:hmm_joint>
Define the forward dynamic-programming recursion $alpha_t (theta, s)$ by
$ alpha_0 (theta, s) = pi(theta, s) e(theta, 0, s), wide alpha_(t+1) (theta, s') = (sum_(s in cal(S)) alpha_t (theta, s) A(theta, s, s')) e(theta, t + 1, s'). $ <eq:hmm_fwd>
Let $Z(theta) := sum_(s in cal(S)) alpha_n (theta, s)$ denote the forward marginal weight, and define the normalized conditional path probability (with a deterministic fallback to a fixed default path $z_"def"$ on the locus $Z(theta) = 0$ so the kernel is strictly Markov everywhere) by
$ P(z | theta) := cases(ind_(z = z_"def") & "if" sum_(z') w(theta, z') = 0, w(theta, z) / (sum_(z') w(theta, z')) & "otherwise.") $ <eq:disc_post>
For deletion leave-one-out predictive scoring at time $k in {0, dots, n}$, define the $k$-deleted emission table $e^(-k)_t (s) := 1$ if $t = k$ and $e_t (s)$ otherwise (retaining all Markov transitions across step $k$), with forward marginal $Z(y_(-k); theta)$.

#theorem(title: "Pass 3: Exact HMM forward marginalization, reconstruction, and deletion LOO")[
  Assume $pi, A, e$ are measurable in $theta$ and $Z(theta) < infinity$ for all $theta in Theta$. Let $mu_Theta$ be any measure on $Theta$, and equip $cal(Z) = cal(S)^(n+1)$ with counting measure $"count"$.
  + *Exact forward DP equivalence:* For every $t <= n$ and $s in cal(S)$, $alpha_t (theta, s) = sum_(z : z_t = s) w_(0..t)(theta, z)$, hence $Z(theta) = sum_(s in cal(S)) alpha_n (theta, s) = sum_(z in cal(Z)) w(theta, z)$.
  + *Unnormalized-measure soundness:* Eliminating $z$ from $(mu_Theta times "count") withDensity(w)$ yields a sound rewrite $(nu, K, pi_"hmm")$ with reduced measure $nu = mu_Theta withDensity(Z)$ and discrete posterior Markov kernel
    $ K(theta) = sum_(z in cal(Z)) P(z | theta) delta_((theta, z)). $ <eq:hmm_kernel>
    At runtime, the one-step snoc factorization
    #math.equation(block: true, numbering: none)[$ w(theta, (z_"prev", s_"last")) = w_(0..n-1)(theta, z_"prev") A(theta, z_(n-1), s_"last") e(theta, n, s_"last") $]
    implements exact sampling from $K(theta)$ via forward-filtering backward-sampling (FFBS) @scott2002bayesian, requiring an $O(T S^2)$ forward pass followed by $O(T S)$ backward sampling.
  + *Single-sweep deletion LOO identity:* For any $k in {0, dots, n}$ with $0 < Z(y_(-k); theta) < infinity$,
    $ w(theta, z) = w_(-k)(theta, z) dot e(theta, k, z_k), wide (Z(y; theta)) / (Z(y_(-k); theta)) = sum_(z in cal(Z)) P(z | y_(-k), theta) e(theta, k, z_k). $ <eq:hmm_loo>
    Grouping paths by state $z_k = s$ shows that a single forward-backward sweep computes $Z(y_(-k); theta) = sum_s alpha_k^"pred" (s) beta_k (s)$ and $Z(y; theta) = sum_s alpha_k^"pred" (s) e_k (s) beta_k (s)$ simultaneously for all $k$, where $alpha_k^"pred" (s) beta_k (s) = sum_(z : z_k = s) w_(-k)(theta, z)$ (Lean 4 mechanizes the grouped path-sum identity `hmm_deletion_state_marginal`, while the explicit backward $beta$-recursion factorization is an analytic manuscript step; Section 8.2).
]

#proof[
  (1) By induction on $n$. For $n = 0$, paths have length $1$ and $alpha_0 (s) = pi(s) e(0, s)$. For $n + 1$, splitting $z in cal(S)^(n+2)$ via the bijection $z arrow.l.r (z_"init", z_(n+1))$ and applying the one-step factorization $w(z_"init", s') = w_(0..n)(z_"init") A(z_n, s') e(n+1, s')$ gives
  $ sum_(z : z_(n+1) = s') w(z) = (sum_(s in cal(S)) (sum_(z_"init" : z_n = s) w_(0..n)(z_"init")) A(s, s')) e(n+1, s') = alpha_(n+1)(s'). $
  Summing over $s' in cal(S)$ yields $Z(theta) = sum_z w(theta, z)$.
  (2) Because $Z(theta) < infinity$, $sum_z P(z | theta) = 1$ in both branches of @eq:disc_post, so $K$ is Markov; measurability holds because $cal(Z)$ is finite and ${theta : Z(theta) = 0}$ is measurable. In both cases, $Z(theta) P(z | theta) = w(theta, z)$ (if $Z(theta) = 0$, every non-negative summand $w(theta, z) = 0$). For any measurable $B subset.eq Theta times cal(Z)$,
  $ (nu bind K)(B) = integral_Theta Z(theta) sum_(z in cal(Z)) P(z | theta) ind_B (theta, z) dif mu_Theta (theta) = integral_Theta sum_(z in cal(Z)) w(theta, z) ind_B (theta, z) dif mu_Theta (theta), $
  which equals $((mu_Theta times "count") withDensity(w))(B)$ by Tonelli's theorem.
  (3) Separating factor $k$ from @eq:hmm_joint yields $w(theta, z) = w_(-k)(theta, z) e(theta, k, z_k)$. Dividing $sum_z w(theta, z)$ by $Z(y_(-k); theta) in (0, infinity)$ gives @eq:hmm_loo. Partitioning the sum by $z_k = s$ yields the forward-backward state-marginal identity.
]

== Pass 4a: Centered 1D block-diagonal quadratic elimination and West's recurrence

A univariate quadratic log-density form $q = logQuad(P, b, c)$ evaluates to
$ q(x) := -1/2 P x^2 + b x + c, $ <eq:logquad_eval>
with closed-form marginal log-normalizer (for precision $P > 0$)
$ margLogZ(q) := b^2 / (2 P) + 1/2 log(2 pi) - 1/2 log P + c. $ <eq:logquad_marg>
Gaussian factors in location-scale form satisfy $-((x - mu)^2)/(2 sigma^2) - log sigma - 1/2 log(2 pi) = logQuad(sigma^(-2), mu sigma^(-2), -mu^2/(2 sigma^2) - log sigma - 1/2 log(2 pi))(x)$ for $sigma > 0$, and pointwise addition sums $(P, b, c)$ componentwise. Completing the square gives $q(x) = -1/2 P (x - b/P)^2 + b^2/(2 P) + c$, hence the exact density factorization
$ exp(q(x)) = exp(margLogZ(q)) dot cal(N)(x | b/P, P^(-1)). $ <eq:logquad_fact>

To avoid catastrophic cancellation when aggregating $n$ heteroscedastic observations $y_i ~ cal(N)(alpha, s_i^2)$ ($s_i > 0$) with weights $w_i = s_i^(-2)$, total weight $W = sum_i w_i$, weighted mean $macron(y) = (sum_i w_i y_i) / W$, within-group scatter $S = sum_i w_i (y_i - macron(y))^2$, and $D = sum_i log s_i$, we pair the prior $alpha ~ cal(N)(mu, tau^2)$ ($tau > 0$) with West's single-pass online recurrence @west1979updating: starting from $(W_0, m_0, S_0) = (0, 0, 0)$, each observation $(w_k, y_k)$ updates
$ W_(k+1) = W_k + w_k, wide r_k = w_k / W_(k+1), wide delta_k = y_k - m_k, \
  m_(k+1) = m_k + r_k delta_k, wide S_(k+1) = S_k + W_k r_k delta_k^2. $ <eq:west>

#theorem(title: "Pass 4a: Centered 1D block-diagonal elimination and West's recurrence")[
  + *Block-diagonal plate soundness:* Let $mu_Theta$ be a measure on $Theta$, and let $P_g, b_g, c_g : Theta -> RR$ ($g in {0, dots, G - 1}$) be measurable with $P_g (theta) > 0$ for all $g, theta$. Writing $q_g (theta) = logQuad(P_g (theta), b_g (theta), c_g (theta))$, eliminating the plate $alpha in RR^G$ from $(mu_Theta times "Leb"_(RR^G)) withDensity((theta, alpha) |-> exp(sum_g q_g (theta)(alpha_g)))$ yields a sound rewrite $(nu, K, pi_"4a")$ where
    $ nu &= mu_Theta withDensity(theta |-> exp(sum_(g=0)^(G-1) margLogZ(q_g (theta)))), \
      K(theta) &= delta_theta times product_(g=0)^(G-1) cal(N)((b_g (theta)) / (P_g (theta)), P_g (theta)^(-1)). $ <eq:p4a_sound>
  + *Centered sufficient-statistics marginal and observation-anchored moments:* Combining $alpha ~ cal(N)(mu, tau^2)$ with $y_i ~ cal(N)(alpha, s_i^2)$ ($i = 1, dots, n$) yields
    $ margLogZ(q) = -n/2 log(2 pi) - D - 1/2 log(1 + tau^2 W) - 1/2 (S + (W (macron(y) - mu)^2) / (1 + tau^2 W)), $ <eq:p4a_centered>
    which equals $0$ identically when $n = 0$. Conditional moments satisfy $b/P = macron(y) + (mu - macron(y))/(1 + tau^2 W)$ and $P^(-1) = tau^2 / (1 + tau^2 W)$.
  + *Exactness and permutation invariance of West's recurrence:* For every $n in NN$, $w_i > 0$, and $y_i in RR$, West's recurrence @eq:west produces exact batch statistics $(W_n, m_n, S_n) = (W, macron(y), S)$ and is invariant under any permutation of the observation-weight pairs.
]

#proof[
  (1) By @eq:logquad_fact and induction on $G$ using Fubini--Tonelli on product Lebesgue measure, for every $theta in Theta$ and measurable $h : RR^G -> ENN$,
  $ exp(sum_g margLogZ(q_g (theta))) &integral_(RR^G) h(alpha) dif (product_g cal(N)(b_g/P_g, P_g^(-1)))(alpha) \
    &= integral_(RR^G) h(alpha) exp(sum_g q_g (theta)(alpha_g)) dif alpha. $
  Applying this to $h(alpha) = ind_B (theta, alpha)$ and integrating over $theta$ with respect to $mu_Theta$ proves $nu bind K = mu$.
  (2)--(3) The scatter-shift identity $sum_i w_i (y_i - a)^2 = S + W (macron(y) - a)^2$ gives @eq:p4a_centered via $log(tau^(-2) + W) = log(1 + tau^2 W) - 2 log tau$ and proves West's recurrence inductively (Appendix A.2).
]

For homoscedastic group counts $n_g >= 0$, the replay verifier establishes strict positivity $P_g = 1/tau^2 + n_g / sigma^2 > 0$ by replaying an explicit 25-word Farkas certificate (Section 5.2), never trusting the optimizer's precision check.

== Pass 4b: Centered multivariate $K$-D Cholesky and augmented-QR elimination

Hierarchical varying-intercept and varying-slope models couple a $K$-dimensional latent vector $x_g in RR^K$ per group through a symmetric positive-definite precision $P_g = L_g L_g^top succ 0$. Define the multivariate quadratic form $q = logQuadMv(P, b, c)$ by
$ q(x) := -1/2 x^top P x + b^top x + c, $ <eq:lqmv_eval>
and, given an invertible Cholesky factor $L in RR^(K times K)$ with $P = L L^top$ and posterior mean $m = P^(-1) b = L^(-top) L^(-1) b$,
$ margLogZ(q; L, m) := 1/2 b^top m + K/2 log(2 pi) - log |det L| + c. $ <eq:lqmv_marg>

#theorem(title: "Pass 4b: Multivariate Cholesky and cancellation-free augmented-QR elimination")[
  + *Haar change-of-variables integration and plate soundness:* Let $L_g, L_g^(-1) : Theta -> RR^(K times K)$, $b_g : Theta -> RR^K$, and $c_g : Theta -> RR$ ($g = 0, dots, G - 1$) be entrywise measurable with $L_g^(-1)(theta) L_g (theta) = L_g (theta) L_g^(-1)(theta) = I_K$ everywhere. Setting $P_g = L_g L_g^top$ and $m_g = L_g^(-top) L_g^(-1) b_g$, eliminating $x in (RR^K)^G$ yields a sound rewrite $(nu, K_"mv", pi_"4b")$ with
    $ nu = mu_Theta withDensity(theta |-> exp(sum_(g=0)^(G-1) margLogZ(q_g (theta); L_g (theta), m_g (theta)))) $ <eq:p4b_nu>
    and product multivariate Gaussian conditional kernel $K_"mv" (theta) = delta_theta times product_g "Law"(m_g (theta) + L_g^(-top)(theta) zeta_g)$ for $zeta_g ~ cal(N)(0, I_K)$.
  + *Shared-prior hoisting and centered residual marginal:* For group regressions $y_g ~ cal(N)(X_g alpha_g, sigma^2 I)$ with shared prior $alpha_g ~ cal(N)(mu, P_0^(-1))$ ($P_0 = P_0^top$, covariance factor $L_0$), setting $r_g = y_g - X_g mu$, $delta_g = m_g - mu$, and $e_g = r_g - X_g delta_g$ avoids expanding raw second moments:
    $ margLogZ(q_g; L_g, m_g) = -1/2 ((norm(e_g)_2^2) / sigma^2 + delta_g^top P_0 delta_g) + c_g + K/2 log(2 pi) - log |det L_g|, $ <eq:p4b_res>
    and summing prior quadratic forms hoists to a single trace contraction $sum_g d_g^top P_0 d_g = tr(P_0 sum_g d_g d_g^top)$.
  + *Cancellation-free augmented-QR elimination:* Let $Q in RR^((K+N) times (K+N))$ be an orthogonal block matrix ($Q Q^top = Q^top Q = I_(K+N)$) partitioned as
    #math.equation(block: true, numbering: none)[$ Q = mat(Q_(11), Q_(12); Q_(21), Q_(22)), wide Q^top mat(I_K; B) = mat(U; 0), wide Q^top mat(0; r) = mat(c; rho) $]
    for $B in RR^(N times K)$ and $r in RR^N$. Then $U^top U = I_K + B^top B$, and the unique solution $z$ to $U z = c$ satisfies $(I_K + B^top B) z = B^top r$, $z = -Q_(12) rho$, $r - B z = Q_(22) rho$, and
    $ ||r - B z||_2^2 + ||z||_2^2 = ||rho||_2^2, $ <eq:qr_energy>
    computing both the residual energy and the Cholesky factor without forming $B^top B$ or subtracting large quadratic forms when $||B|| >> 1$.
]

#proof[
  (1) By symmetry of $P = L L^top$ and $P m = b$, completing the square gives $q(x) = -1/2 (x - m)^top P (x - m) + 1/2 b^top m + c$. Under the affine change of variables $x = m + L^(-top) z$, the Haar-measure scaling factor on $RR^K$ is $|det(L^(-top))| = |det L|^(-1)$ and $(x - m)^top P (x - m) = ||z||_2^2$. For any measurable $h : RR^K -> ENN$,
  $ integral_(RR^K) h(x) exp(q(x)) dif x = exp(1/2 b^top m + c) |det L|^(-1) integral_(RR^K) h(m + L^(-top) z) exp(-1/2 ||z||_2^2) dif z. $
  Multiplying and dividing by $(2 pi)^(K/2)$ recognizes the standard Gaussian integral over $z ~ cal(N)(0, I_K)$ and produces the factor $exp(margLogZ(q; L, m))$. Inducting over $g = 0, dots, G - 1$ as in Theorem 4 yields $nu bind K_"mv" = mu$.
  (2)--(3) Block expansion of $Q Q^top = I$ gives $Q_(11) U = I_K$, $Q_(21) U = B$, $Q_(11) c + Q_(12) rho = 0$, and $Q_(21) c + Q_(22) rho = r$, from which $z = Q_(11) c = -Q_(12) rho$, $r - B z = Q_(22) rho$, and $||Q_(22) rho||_2^2 + ||Q_(12) rho||_2^2 = rho^top (Q_(22)^top Q_(22) + Q_(12)^top Q_(12)) rho = ||rho||_2^2$ follow directly (full proof in Appendix A.3).
]

== Passes 4c & 4d: Non-centered 1D and multivariate elimination without scale invertibility

Models are frequently written directly in non-centered coordinates to avoid hierarchical funnels: $z_g ~ cal(N)(0, 1)$ with $y_i ~ cal(N)(mu + tau z_(g(i)), s_i^2)$ in 1D, or $z_g ~ cal(N)(0, I_K)$ with $y_i ~ cal(N)(X_i^top (mu + L_0 z_(g(i))), s_i^2)$ in $K$ dimensions. Naive centered elimination would invert $tau$ or $L_0$, dividing by zero at the funnel neck $tau = 0$ or whenever $L_0$ is rank-deficient. Integrating directly in standardized $z$-space avoids this singularity.

For group $g$ with observation index set $I_g = {i : g(i) = g}$, weights $w_i = s_i^(-2)$, and design scatter $A_g = sum_(i in I_g) w_i X_i X_i^top$, define the standardized $z$-space quadratic form
$ P_(z, g) := I_K + L_0^top A_g L_0, wide b_(z, g) := L_0^top (sum_(i in I_g) w_i (y_i - X_i^top mu) X_i), $ <eq:nc_mv_params>
$ c_(z, g) := -1/2 sum_(i in I_g) w_i (y_i - X_i^top mu)^2 - sum_(i in I_g) log s_i - (|I_g| + K)/2 log(2 pi). $ <eq:nc_mv_const>
In 1D ($K = 1$, $X_i = 1$, $L_0 = tau$), this specializes to $P_(z, g) = 1 + tau^2 W_g$ and $b_(z, g) = tau sum_(i in I_g) w_i (y_i - mu)$.

#theorem(title: "Passes 4c & 4d: Scale-singularity-free non-centered elimination")[
  Let $mu : Theta -> RR^K$, $L_0 : Theta -> RR^(K times K)$ (arbitrary measurable; neither positive nor invertible), and $s_i : Theta -> RR_(> 0)$ be measurable.
  + *Unconditional positive definiteness:* For every $L_0 in RR^(K times K)$ (including $L_0 = 0$ or rank-deficient $L_0$) and every $v in RR^K$, $P_(z, g)$ is symmetric and satisfies
    $ v^top P_(z, g) v = ||v||_2^2 + sum_(i in I_g) w_i (X_i^top L_0 v)^2 >= ||v||_2^2. $ <eq:nc_posdef>
    In particular, $P_(z, g) succ.eq I_K$ (and $P_(z, g) >= 1 > 0$ in 1D) without any positivity side condition on $tau$ or $L_0$.
  + *Exact sound rewrite and cancellation-free QR marginal:* Pointwise in $z$, the standardized prior $sum_g log cal(N)(z_g | 0, I_K)$ plus likelihood $sum_i log cal(N)(y_i | X_i^top (mu + L_0 z_(g(i))), s_i^2)$ equals $sum_g q_(z, g)(z_g)$. Factoring $P_(z, g) = U_g^top U_g$ (with measurable inverse $U_g^(-1)$) yields a sound rewrite $(nu, K_"nc", pi_"4cd")$ for both 1D (Pass 4c) and multivariate $K$-D (Pass 4d) plates. Writing $B_(i, j) = (X_i^top L_(0, dot j)) / s_i$ and $r_i = (y_i - X_i^top mu) / s_i$ for $i in I_g$, the marginal log-normalizer takes the cancellation-free residual form
    $ margLogZ(q_(z, g); U_g^top, m_(z, g)) &= -(|I_g|)/2 log(2 pi) - sum_(i in I_g) log s_i - log |det U_g| \
      &quad - 1/2 (||r_g - B_g m_(z, g)||_2^2 + ||m_(z, g)||_2^2). $ <eq:nc_res_marg>
  + *Exact equivalence with centered conditionals when $L_0$ is invertible:* In 1D, for all $tau in RR$, pushing $z_g | y ~ cal(N)(tau W_g (macron(y)_g - mu)/(1 + tau^2 W_g), (1 + tau^2 W_g)^(-1))$ forward along $z |-> mu + tau z$ yields $cal(N)(mu + (tau^2 W_g)/(1 + tau^2 W_g)(macron(y)_g - mu), tau^2/(1 + tau^2 W_g))$, matching the centered conditional for $tau > 0$ and collapsing to $delta_mu$ at $tau = 0$; the marginal log-density matches @eq:p4a_centered identically with zero Jacobian shift. In $K$ dimensions, whenever $L_0$ has inverse $L_0^(-1)$ and $P_0 = L_0^(-top) L_0^(-1)$, the pushed-forward mean $m_beta = mu + L_0 m_z$ and covariance $L_0 P_z^(-1) L_0^top$ satisfy exact centered normal equations
    $ (P_0 + A_g)(mu + L_0 m_(z, g)) = P_0 mu + sum_(i in I_g) w_i y_i X_i, wide (P_0 + A_g)(L_0 P_(z, g)^(-1) L_0^top) = I_K. $ <eq:nc_mv_equiv>
]

#proof[
  Expanding $-(y_i - X_i^top (mu + L_0 z_g))^2 / (2 s_i^2)$ and grouping by $g = g(i)$ establishes the exact pointwise quadratic identity with parameters @eq:nc_mv_params and @eq:nc_mv_const. Symmetry and the spectral lower bound @eq:nc_posdef follow immediately because $w_i > 0$ and $(X_i^top L_0 v)^2 >= 0$. Soundness follows by instantiating Theorem 5 with $L_g = U_g^top$ (since $L_g L_g^top = U_g^top U_g = P_(z, g)$) and Theorem 4 in 1D. For @eq:nc_res_marg, expanding $||r_g - B_g m_z||_2^2 + ||m_z||_2^2 = ||r_g||_2^2 - 2 r_g^top B_g m_z + m_z^top (I_K + B_g^top B_g) m_z = ||r_g||_2^2 - b_z^top m_z$ matches $margLogZ(q_(z, g); U_g^top, m_z)$. For @eq:nc_mv_equiv, left-multiplying $(I_K + L_0^top A_g L_0) m_z = L_0^top (sum w_i y_i X_i - A_g mu)$ by $L_0^(-top)$ and substituting $P_0 L_0 = L_0^(-top)$ yields both identities (details in Appendix A.4).
]

== Pass 4e: Multi-observation masked affine-Gaussian elimination

Applied longitudinal and measurement-error models routinely couple one latent plate $alpha_g ~ cal(N)(mu_g (theta), tau_g (theta)^2)$ ($tau_g > 0$) to $M >= 1$ distinct observation equations with arbitrary affine slopes $s_(m, i) in RR$ (including sign flips and zero slopes), offsets $c_(m, i) in RR$, and data-stage missingness masks $y_(m, i) ~ cal(N)(c_(m, i) + s_(m, i) alpha_(g_m (i)), sigma_(m, i)^2) | "mi"("missing"_(m, i))$.

A classic numerical hazard arises when missing responses are encoded as `NaN` in the data array: multiplying by a $0$/$1$ indicator produces `0.0 * NaN = NaN` in IEEE-754 arithmetic, poisoning the entire log-density. We therefore define the masked log-density by *branching on the mask before reading $y$*:
$ ell_"mask" ("missing", y, c, s, alpha, sigma) := cases(0 & "if missing = true", log cal(N)(y | c + s alpha, sigma^2) & "if missing = false.") $ <eq:masked_lpdf>
Over $RR$, this equals $w("missing") dot log cal(N)(y | c + s alpha, sigma^2)$ where $w("true") = 0$ and $w("false") = 1$, while never touching $y$ on masked entries. For each group $g$, collecting all $M$ observation factors routed to $g$ produces natural parameters
$ Lambda_g := 1 / tau_g^2 + sum_(m=0)^(M-1) sum_(i : g_m (i) = g) cases(0 & "if missing"_(m, i), s_(m, i)^2 / sigma_(m, i)^2 & "otherwise"), $ <eq:mo_prec>
$ eta_g := mu_g / tau_g^2 + sum_(m=0)^(M-1) sum_(i : g_m (i) = g) cases(0 & "if missing"_(m, i), s_(m, i) (y_(m, i) - c_(m, i)) / sigma_(m, i)^2 & "otherwise"), $ <eq:mo_lin>
and corresponding constant offset $c_(0, g)$ summing the prior offset and unmasked observation constants.

#theorem(title: "Pass 4e: Multi-observation masked affine-Gaussian elimination")[
  Let $mu_g, tau_g, c_(m, i), s_(m, i), sigma_(m, i)$ be measurable in $theta$ with $tau_g (theta) > 0$ and $sigma_(m, i)(theta) > 0$, let $g_m : {0, dots, N_m - 1} -> {0, dots, G - 1}$ be data-stage index maps, and let $"missing"_(m, i) in {"true", "false"}$ be data-stage Boolean masks.
  + *Strict precision floor:* For arbitrary slopes $s_(m, i) in RR$ (including $s_(m, i) = 0$) and arbitrary missingness patterns (including all observations missing), $Lambda_g (theta) >= tau_g (theta)^(-2) > 0$.
  + *Observational invariance of missing entries:* Replacing $y_(m, i)$ by any value $y'_(m, i)$ wherever $"missing"_(m, i) = "true"$ leaves $Lambda_g$, $eta_g$, $c_(0, g)$, $margLogZ(q_g)$, and conditional moments identically unchanged.
  + *All-missing prior reduction:* If $"missing"_(m, i) = "true"$ for every $(m, i)$ routed to group $g$, then $margLogZ(q_g) = 0$ (exact unit prior integral) and the conditional distribution equals the exact prior $cal(N)(mu_g, tau_g^2)$.
  + *Exact sound rewrite:* Eliminating $alpha in RR^G$ across all $M$ observation factors yields a sound rewrite $(nu, K_"mo", pi_"4e")$ with $nu = mu_Theta withDensity(theta |-> exp(sum_g margLogZ(q_g (theta))))$ and conditional product Gaussian kernel $alpha_g | theta ~ cal(N)((eta_g (theta)) / (Lambda_g (theta)), Lambda_g (theta)^(-1))$, satisfying the exact pointwise Lebesgue marginal integral over $RR^G$.
]

#proof[
  (1) Every unmasked summand $s_(m, i)^2 / sigma_(m, i)^2 >= 0$, so $Lambda_g >= tau_g^(-2) > 0$.
  (2) By @eq:masked_lpdf, @eq:mo_prec, and @eq:mo_lin, masked indices execute the constant $0$ branch and never read $y_(m, i)$.
  (3) When every term for group $g$ is masked, $q_g$ reduces identically to the prior $logQuad(tau_g^(-2), mu_g \/ tau_g^2, -1/2 tau_g^(-2) mu_g^2 - log tau_g - 1/2 log(2 pi))$, whose $margLogZ$ simplifies to $0$ using $log(tau_g^(-2)) = -2 log tau_g$, and whose moments satisfy $eta_g \/ Lambda_g = mu_g$, $Lambda_g^(-1) = tau_g^2$.
  (4) Partitioning each factor $m$'s observation sum by $g_m (i) = g$ and swapping the finite sums over $m$ and $g$ yields $sum_g log cal(N)(alpha_g | mu_g, tau_g^2) + sum_(m, i) ell_"mask" = sum_g q_g (alpha_g)$ pointwise; applying Theorem 4 to $(Lambda_g, eta_g, c_(0, g))$ establishes $nu bind K_"mo" = mu$, and Theorem 1(1) applied to $mu_Theta = delta_(\(\))$ yields the pointwise Lebesgue integral identity.
]

*LHS-only `| mi` finiteness guard.* At lowering time, a data variable is exempted from upfront finiteness validation (allowing `NaN` placeholders at masked indices) *if and only if* every occurrence of that variable across the entire model is as the left-hand observed value (or gather source thereof) of a `| mi`-masked distribution factor. Any data variable appearing in offsets, slopes, scales, index maps, deterministic initializers, or support bounds must remain finite everywhere.

== Pass 5: Automatic hierarchical Gaussian non-centering

When likelihoods are non-conjugate (such as Bernoulli-logit or Poisson-log generalized linear models), analytic elimination does not apply, yet centered hierarchical priors $theta_g ~ cal(N)(mu(theta_"pa"), sigma(theta_"pa")^2)$ still create narrow scale funnels as $sigma -> 0$ @papaspiliopoulos2007general. Pass 5 automatically replaces the centered block with standardized variables $z_g ~ cal(N)(0, 1)$ and deterministic affine reconstruction $theta_g = mu + sigma z_g$.

#theorem(title: "Pass 5: Automatic hierarchical Gaussian non-centering under arbitrary likelihoods")[
  Let $(Theta, Sigma_Theta)$ carry an $s$-finite measure $mu_Theta$, let $mu, sigma : Theta -> RR$ be measurable with $sigma(theta) > 0$ for all $theta in Theta$, and let $L : Theta times RR^G -> ENN$ be *any* measurable likelihood density (not restricted to Gaussian or conjugate families). Let $k_"cent" (theta) = product_(g=0)^(G-1) cal(N)(mu(theta), sigma(theta)^2)$ and $nu_0 = product_(g=0)^(G-1) cal(N)(0, 1)$, and define the deterministic reconstruction map
  $ f(theta, z) := (theta, (mu(theta) + sigma(theta) z_g)_(g=0)^(G-1)). $ <eq:nc_map>
  Then:
  + *Exact Jacobian cancellation:* For every $mu, z in RR$ and $sigma > 0$,
    $ (-((mu + sigma z - mu)^2) / (2 sigma^2) - log sigma - 1/2 log(2 pi)) + log sigma = -z^2 / 2 - 1/2 log(2 pi). $ <eq:nc_jac>
  + *Unnormalized-measure soundness:* Replacing the centered hierarchical posterior $(mu_Theta times.o k_"cent") withDensity(L)$ with the non-centered measure $nu = (mu_Theta times nu_0) withDensity(L compose f)$ and deterministic Markov kernel $K = detk(f)$ is a sound rewrite: $nu bind detk(f) = (mu_Theta times.o k_"cent") withDensity(L)$.
]

#proof[
  @eq:nc_jac is immediate by cancellation of $sigma^2$ and $log sigma$. For measure soundness, pushing $cal(N)(0, 1)$ forward along $z |-> mu + sigma z$ yields $cal(N)(mu, sigma^2)$, so pushing the product $nu_0$ forward coordinatewise yields $k_"cent" (theta)$ for each fixed $theta in Theta$. By Tonelli's theorem on $mu_Theta times nu_0$, $(mu_Theta times nu_0) map f = mu_Theta times.o k_"cent"$. For any measurable $A subset.eq Theta times RR^G$,
  $ (nu map f)(A) &= integral_(f^(-1)(A)) L(f(p)) dif (mu_Theta times nu_0)(p) \
    &= integral_A L(q) dif ((mu_Theta times nu_0) map f)(q) = ((mu_Theta times.o k_"cent") withDensity(L))(A), $
  and Theorem 1(4) lifts this pushforward equality to a sound rewrite via $K = detk(f)$.
]

= Support Exhaustiveness, Normalization Provenance, and Counterexamples

The theorems in Section 3 assume that eliminated or reparameterized coordinates integrate over their full unconstrained fibers $RR$ or $cal(S)^T$ independently of other parameters' support constraints, and that the base model's prior normalization is accurately tracked. We now formalize both boundary conditions and prove that relaxing any single admission requirement breaks soundness via concrete counterexamples.

== Cylindrical support factorization and dependent-support failure

In models with parameter-dependent constraints, such as GARCH(1, 1) stationarity ($alpha in (0, 1)$ and $beta in (0, 1 - alpha)$), eliminating $alpha$ naively without checking $beta$'s support bound destroys measure equivalence.

Let $cal(I)$ index the variables of a model on $Theta times Z$. A *support specification* pairs each variable's semantic support predicate $"inVarSupport"_i : Theta times Z -> "Prop"$ with a syntactic checker predicate $"boundsRefSnd"_i in {"true", "false"}$ that is sound in the sense that $"boundsRefSnd"_i = "false"$ implies $"inVarSupport"_i (theta, z_1) arrow.l.r "inVarSupport"_i (theta, z_2)$ for all $theta, z_1, z_2$. Define the pass admission predicate
$ "passAdmissionFree" := forall i in cal(I), "boundsRefSnd"_i = "false", $ <eq:pass_admit>
the joint support $J := {p in Theta times Z : forall i, "inVarSupport"_i (p)}$, and its base projection $S_"base" := {theta in Theta : exists z, (theta, z) in J}$. Call a Markov kernel $K : Theta arrow.r.squiggly Theta times Z$ *fiberwise over $Theta$* (`IsFiberwiseKernel`) if $K(theta, S times Z) = ind_S (theta)$ for every $theta in Theta$ and measurable $S subset.eq Theta$ (assumed as a hypothesis in the mechanized support-restriction theorem and satisfied analytically by Passes 3 and 4, whose kernels concentrate on ${theta} times Z$; Section 8.2).

#theorem(title: "Cylindrical support factorization and dependent-support counterexample")[
  + *Cylindrical factorization:* If $Z$ is nonempty and $"passAdmissionFree"$ holds, then $J = S_"base" times Z$.
  + *Support-restricted soundness for Passes 3--4:* If $(nu, K, pi)$ is a sound rewrite of $mu$ from $Theta times Z$ to $Theta$ with fiberwise kernel $K$, $"passAdmissionFree"$ holds, and $S_"base"$ is measurable, then $(nu|_(S_"base"), K, pi|_J)$ is a sound rewrite of $mu|_J$.
  + *Support-restricted soundness for Pass 5:* For any deterministic fiberwise map $(theta, z) |-> (theta, f(theta, z))$ pushing $nu$ to $mu$, $"passAdmissionFree"$ implies $(nu|_(S_"base" times Z_2), detk((theta, z) |-> (theta, f(theta, z))))$ is a sound rewrite of $mu|_J$.
  + *Necessity counterexample (dependent support bounds):* Consider $alpha in (0, 1)$ and $beta in (0, 1 - alpha)$. For every $beta in (0, 1)$,
    $ integral_0^1 ind_(beta < 1 - alpha) dif alpha = 1 - beta != 1. $ <eq:dep_counter>
    Eliminating $alpha$ while ignoring $beta$'s dependent support bound drops the factor $(1 - beta)$ from the marginal density of $beta$.
]

#proof[
  (1) If $(theta, z) in J$, then $theta in S_"base"$. Conversely, if $(theta, z') in J$, then $"passAdmissionFree"$ implies $"inVarSupport"_i (theta, z)$ for every $i$ and every $z in Z$, so $J = S_"base" times Z$.
  (2) For any fiberwise Markov kernel $K$, $K(theta, B inter (S_"base" times Z)) = ind_(S_"base")(theta) K(theta, B)$ (when $theta in S_"base"$, the complement $(S_"base" times Z)^c$ has $K(theta)$-measure $0$; when $theta in.not S_"base"$, $S_"base" times Z$ has $K(theta)$-measure $0$). Integrating against $nu$ gives $(nu|_(S_"base") bind K)(B) = (nu bind K)(B inter (S_"base" times Z)) = mu(B inter J) = mu|_J (B)$.
  (3) Follows directly because $f_"ext"^(-1)(S_"base" times Z_1) = S_"base" times Z_2$.
  (4) Since $beta < 1 - alpha arrow.l.r alpha < 1 - beta$ and $0 < 1 - beta < 1$, $(0, 1) inter (-infinity, 1 - beta) = (0, 1 - beta)$, whose Lebesgue measure is $1 - beta < 1$. Full proof details appear in Appendix B.1.
]

== Exact normalization provenance and three necessary counterexamples

When a user requests exact marginal likelihoods or Bayes factors, the compiler must know whether the uncompiled prior-only model already integrates to $1$ on its declared support, or whether an omitted normalizing constant (from truncation, duplicate priors, or a raw potential) makes total mass unknown.

Consider a prior-only model $M$ over $n$ topologically ordered variables $0, dots, n - 1$ with declared scalar supports $s_i in {"real", "positive", "unit"}$ (denoting $RR$, $(0, infinity)$, and $(0, 1)$ respectively) and a list of factors $fs$. Each factor is either a `rawPotential` or a `priorDist` targeting variable $t$ with family $F in {"normal", "halfNormal", "exponential", "gamma", "beta"}$, modifier $m in {"none", "trunc", "cens", "weight", "mi"}$, and a conditional log-density depending only on strictly earlier parents $x_(0..t-1)$. Let $"familyMatchesSupport"$ be the compatibility relation accepting `normal` on `real`, `halfNormal`/`exponential`/`gamma` on `positive`, and `beta` on `unit` (explicitly rejecting `normal` on `positive`). Every unmodified, support-matched built-in distribution satisfies $integral_("support"(s_t)) exp("logp"(x_(0..t-1), x_t)) dif x_t = 1$.

Define the structural admission predicate $"AdmittedExactNormalization"(M)$ requiring four conditions:
+ *No raw potentials:* no factor slot in $fs$ is a `rawPotential`.
+ *No factor modifiers:* every `priorDist` has modifier `"none"`.
+ *Index-unique prior per variable:* every variable $i in {0, dots, n - 1}$ is targeted by a unique list position $"idx" in {0, dots, |fs| - 1}$ (ruling out both missing priors and duplicate identical factors $[f, f]$).
+ *Support-matched families:* every `priorDist` satisfies $"familyMatchesSupport"(F, s_t) = "true"$.

Let $mu_M := (product_(i=0)^(n-1) "Leb"|_("support"(s_i))) withDensity(x |-> product_("idx"=0)^(|fs|-1) exp(f_("idx")(x)))$ be the unnormalized factor-product measure of $M$.

#theorem(title: "Exact normalization provenance and three counterexamples")[
  + *Exact total mass:* If $"AdmittedExactNormalization"(M)$ holds, then there is an exact bijection ${0, dots, n - 1} tilde.eq {0, dots, |fs| - 1}$ matching each variable to its unique prior factor slot, $mu_M$ equals the iterated conditional Markov measure over $k = 0, dots, n$, and $mu_M (RR^n) = 1$.
  + *Counterexample 2 (Truncated support mismatch):* Placing an unmodified standard normal prior on positive support $(0, infinity)$ yields
    $ integral_0^infinity cal(N)(x | 0, 1) dif x = 1/2 != 1, $ <eq:norm_ce1>
    justifying `familyMatchesSupport(normal, positive) = false`.
  + *Counterexample 3 (Duplicate prior):* Assigning two identical standard normal priors $[f, f]$ to the same variable squares the density, giving
    $ integral_RR cal(N)(x | 0, 1)^2 dif x <= 1/2 < 1, $ <eq:norm_ce2>
    justifying index-unique prior coverage (and forbidding duplicate factor IDs).
  + *Counterexample 4 (Raw potential shift):* Adding any nonzero constant raw potential $c != 0$ to a normalized prior scales total mass to
    $ integral_RR exp(c) cal(N)(x | 0, 1) dif x = exp(c) != 1, $ <eq:norm_ce3>
    justifying the prohibition on raw potentials.
]

#proof[
  (1) Conditions (1) and (3) establish a bijection $phi : {0, dots, n - 1} tilde.eq {0, dots, |fs| - 1}$ mapping each variable to its unique factor slot. Conditions (2) and (4) imply that each factor $phi(i)$ defines a conditional `withDensity` Markov kernel $kappa_i : RR^i arrow.r.squiggly RR$ on $"support"(s_i)$. By induction on prefix length $k <= n$ via Tonelli's theorem and the snoc coordinate map $RR^k times RR -> RR^(k+1)$, the prefix factor-product measure equals the iterated semidirect product of Markov kernels $kappa_0, dots, kappa_(k-1)$, which is a probability measure at every step; setting $k = n$ and reindexing the product by $phi$ yields $mu_M (RR^n) = 1$.
  (2) Symmetry of $cal(N)(x | 0, 1)$ under $x |-> -x$ gives $2 integral_0^infinity cal(N)(x | 0, 1) dif x = integral_RR cal(N)(x | 0, 1) dif x = 1$, hence $1/2 != 1$.
  (3) Since $cal(N)(x | 0, 1) <= (2 pi)^(-1/2) <= 1/2$ for all $x in RR$ (using $pi >= 2$), $integral_RR cal(N)(x | 0, 1)^2 dif x <= 1/2 integral_RR cal(N)(x | 0, 1) dif x = 1/2 < 1$.
  (4) Homogeneity gives $exp(c) dot 1 = exp(c) != 1$ by injectivity of $exp$ when $c != 0$. Full inductive steps appear in Appendix B.2.
]

Combined with Theorem 1(1), Theorem 10 gives end-to-end evidence assurance: if the uncompiled model satisfies exact normalization provenance and every subsequent pass replays a valid certificate, the compiled reduced density preserves the exact marginal likelihood of the data without any unknown additive constant.

= Minimal-TCB Certificate Replay, Lowering Soundness, and Assumption Ledger

The proofs in Sections 2--4 establish mathematical soundness of the rewrite rules. To ensure that a concrete, untrusted compiler run actually satisfied every side condition of those theorems, each pass emits a *rewrite certificate* verified by a standalone, minimal-TCB replay checker.

== Canonical certificate grammar and global verification contract

Every `RewriteCertificate` contains seven canonical fields:
- `model_hash` (32-byte SHA-256 hash of the originating model specification);
- `pre_density_hash` and `post_density_hash` (32-byte SHA-256 content hashes of the pre- and post-rewrite constrained densities);
- `rule_id` and `theorem` (canonical strings identifying the pass rule and its Lean 4 soundness theorem);
- `witness` (one of eight typed structural witness payloads matching the eight passes in @tab:passes);
- `digest` (32-byte FIPS 180-4 SHA-256 digest computed over a domain-separated canonical byte stream tagged with `"numenomics.cert.v2"`).

For multi-pass pipelines, consecutive certificates chain cryptographically: pass $k$'s `post_density_hash` must equal pass $k + 1$'s `pre_density_hash`, so no uncertified transformation can be inserted silently between verified passes.

#algorithm(title: "Minimal-TCB Global Certificate Replay Contract")[
  *Input:* Pre-rewrite `Density<Constrained>` $"pre"$, post-rewrite `Density<Constrained>` $"post"$, certificate $"cert"$.
  *Output:* `Ok(())` or a deterministic rejection error.
  + *Digest integrity:* Recompute canonical SHA-256 digest over `"numenomics.cert.v2"` and all payload fields; reject (`DigestMismatch`) if unequal to `cert.digest`.
  + *Non-blank identifiers:* Reject (`VacuousRewrite`) if `rule_id` or `theorem` is empty or whitespace-only.
  + *Model & density hash binding:* Reject (`ModelHashMismatch`, `PreDensityHashMismatch`, `PostDensityHashMismatch`) unless `pre.model_hash == post.model_hash == cert.model_hash`, `content_hash(pre) == cert.pre_density_hash`, and `content_hash(post) == cert.post_density_hash`.
  + *Non-vacuity:* Reject (`VacuousRewrite`) if `content_hash(pre) == content_hash(post)`.
  + *Constrained-frame zero-Jacobian invariant:* Reject (`UnexpectedJacobians`) if either `pre.jacobians` or `post.jacobians` is non-empty.
  + *Duplicate factor-ID rejection:* Reject (`InvalidPostFactors`) if any factor ID appears more than once in `pre.factors` or in `post.factors`.
  + *Exact rule--theorem dispatch:* Verify `(cert.rule_id, cert.theorem)` matches the unique registered pair for `cert.witness`; otherwise reject (`UnknownTheorem`).
  + *Witness-specific structural & arithmetic replay:* Enforce fresh replacement factor IDs, verbatim preservation of all surviving factors, exact surviving state-variable sets, support-bound and surviving-factor exhaustiveness (`support_bounds_ref_var`), algebraic strict positivity (and Farkas replay for Pass 4a), strict data-stage masking (Pass 4e), bitwise equality-taint exclusion and $(0, 1)$ probability proofs (Pass 1), and certified conditional reconstruction expressions in `post.exprs`.
]

Step 8 enforces two conservative static guards beyond structural witness matching. First, *algebraic strict positivity* (`is_algebraically_positive`) accepts only finite strictly positive numeric literals, references to variables whose declared support has a finite non-negative lower bound ($>= 0$), and `Gather` indexing into an expression that is itself algebraically positive; all other expressions are rejected with `UnprovedPositiveDefiniteness`. Because the static checker accepts closed non-negative lower bounds ($>= 0$) while bind-time validation rejects zero data scales, strict positivity of data scales is a runtime bind obligation outside the static verifier. Second, for Pass 1 (`FpStabilize`), the verifier checks that `post.exprs` extends `pre.exprs` with bit-identical floating-point literals (preventing `-0.0` vs. `+0.0` or NaN-payload tampering) and walks factor and deterministic-variable expression pairs top-down from highest expression ID so every node maps consistently and terminates in linear time.

== Decoupled $O("nodes")$ Farkas linear-arithmetic proof checker

To keep an SMT solver out of the TCB @dutertre2006fast, Pass 4a emits a self-contained flat array of signed 64-bit integers (the *Tono* certificate format) witnessing the strict precision side condition $tau > 0, sigma > 0, n_g >= 0 tack.r 1/tau^2 + n_g / sigma^2 > 0$, following the reflexive Farkas-certificate lineage of Besson @besson2006fast, LFSC @stump2013smt, and Alethe @barbosa2022flexible.

*Wire format and DoS bounds.* A certificate begins with a 4-word header `[MAGIC, VERSION, num_vars, num_nodes]` where `MAGIC = 0x544F_4E4F_4345_5254` and `VERSION = 1`. Before allocating any fact table, the replayer checks two hard resource caps: total slice length $<= 4096$ words (`OversizedPayload`) and `num_nodes <= 512` (`TooManyOps`). An obligation specification defines trusted atom kinds (`Var`, `InvSq(src)` representing $1 / x_"src"^2$, and `NonNegDivSq(num, den)` representing $x_"num" / x_"den"^2$), a table of assumed linear inequalities $sum_k c_k x_k >= r$ (or $>$ when `strict = true`), and a target goal inequality.

The replayer executes exactly `num_nodes` instructions over five opcodes:
+ `OP_ASSUME(idx)`: pushes trusted assumption `idx` onto the derived fact table.
+ `OP_FARKAS_COMBINE(k, (f_1, w_1), ..., (f_k, w_k))`: rejects any negative weight $w_j < 0$ (`NegativeFarkasWeight`), accumulates $sum_j w_j dot "fact"_(f_j)$ using overflow-checked 64-bit multiplication and addition (`ArithmeticOverflow`), and marks the resulting inequality strict if and only if at least one term has $w_j > 0$ and $"fact"_(f_j)".strict" = "true"$.
+ `OP_POS_INV_SQ(src_fact, dst_var)`: verifies atom `dst_var` is `InvSq(src)` and `facts[src_fact]` entails $x_"src" > 0$, emitting $x_"dst" > 0$.
+ `OP_NONNEG_DIV_SQ(num_fact, den_fact, dst_var)`: verifies atom `dst_var` is `NonNegDivSq(num, den)`, `facts[num_fact]` entails $x_"num" >= 0$, and `facts[den_fact]` entails $x_"den" > 0$, emitting $x_"dst" >= 0$.
+ `OP_ASSERT_GOAL(fact_idx)`: verifies exact coefficient equality with the goal and entailment (`derived.rhs > goal.rhs`, or `derived.rhs == goal.rhs` with `derived.strict || !goal.strict`).

After the loop, the replayer requires `cursor == cert.len()` (rejecting unconsumed trailing words with `TrailingWords`) and requires that `OP_ASSERT_GOAL` succeeded at least once (`GoalNeverAsserted`).

#lemma(title: "Soundness of decoupled Farkas replay")[
  Let $cal(O)$ be a well-formed obligation specification over real variable assignments $x in RR^m$ respecting the nonlinear atom definitions (`InvSq` and `NonNegDivSq`), and suppose every assumption in $cal(O)$ holds at $x$. If the linear-time replay checker accepts a word array $W$, then the goal inequality of $cal(O)$ holds strictly (or non-strictly, matching `goal.strict`) at $x$, and replay executes in $O(|W|)$ time with zero search and zero signed-integer overflow.
]

#proof[
  We show by induction on the replay step that every entry appended to the fact table holds at $x$. For `OP_ASSUME`, validity holds by hypothesis. For `OP_POS_INV_SQ`, $x_"src" > 0$ implies $x_"src"^2 > 0$ and hence $1 / x_"src"^2 > 0$. For `OP_NONNEG_DIV_SQ`, $x_"num" >= 0$ and $x_"den" > 0$ imply $x_"num" / x_"den"^2 >= 0$. For `OP_FARKAS_COMBINE`, because every $w_j >= 0$ and checked 64-bit arithmetic never wraps, the integer linear combination coincides with exact arithmetic in $ZZ subset RR$; summing non-negative multiples of valid inequalities preserves validity, and any single strict inequality multiplied by $w_j > 0$ makes the sum strictly greater than the combined right-hand side. Finally, because `OP_ASSERT_GOAL` must execute at least once on a derived fact whose coefficients match `goal.coeffs` and whose bound entails `goal.rhs` (respecting strictness), the goal holds at $x$. Each instruction advances `cursor` monotonically over a slice bounded by 4,096 words and 512 nodes, giving $O(|W|)$ runtime.
]

The canonical Pass 4a precision obligation uses 5 atoms $[tau, sigma, n_g, tau^(-2), n_g / sigma^2]$ and 7 proof nodes packed into a 25-word certificate (traced word-for-word in Appendix C.1).

== Short-circuiting, lane-sliced lowering, and branch-free domain guards

Once the certified constrained-frame passes (Passes 1--5) complete, the compiler lowers the reduced density IR into an executable reverse-mode log-density and Hessian-vector-product (HVP) graph. Three lowering invariants preserve exact operational equivalence with the reference interpreter under dynamic control flow, plated broadcasting, and IEEE-754 boundary inputs:
+ *Branch-isolated `select` and memoized capture discovery.* Dynamic scalar `select(c, e_then, e_else)` lowers each branch into an isolated conditional sub-program (`CondBranch`) so untaken branches never execute or fault. An out-of-bounds gather appearing inside an untaken branch stays isolated to that branch and does not abort compilation. Capture discovery walks each branch AST once with memoization in $O(|"branch AST"|)$ time, pre-capturing plate-indexed elementwise gathers in $O(1)$ per lane. Whenever a sequential `Scan` rebinds its sequence dimension or carry variable, outer gather overrides are cleared temporarily so shared expression IDs cannot leak outer plate slices into the scan body.
+ *Linear $O(D)$ Boolean short-circuiting, per-lane vector `select`, and causal `Scan` prefixes.* Short-circuiting logical conjunctions and disjunctions (`&&`, `||`) fuse direct dynamic comparisons on the left-hand side into a single conditional branch, emitting $O(D)$ branches for depth-$D$ chains while preserving full combined broadcast dimensions under static short-circuiting. Vectorized dynamic `select` lowers per lane by pre-slicing captured tensors along condition dimensions. This preserves $O(1)$ captures and batched conditional fusion across vectorized lanes while hoisting lane-invariant reductions safely. When a `Scan` outputting all steps is sliced at time step $t$, lowering evaluates only the causal prefix $0, dots, t$, matching the reference interpreter without faulting on unused later steps.
+ *Branch-free domain and overflow witness guards.* Bounded operators such as `tanh` and comparisons can silently mask $-infinity$ or $plus.minus infinity$ faults produced by upstream domain violations or arithmetic overflow (for example, `tanh(1e308 / x)` returning $-1.0$ when `1e308 / x` overflows to $-infinity$). Lowering therefore attaches branch-free domain and overflow witness guards built from a unary operator $"AssertPosFinite"$, which evaluates to $0.0$ with exact zero derivative on finite strictly positive inputs and propagates a non-finite fault otherwise, along with its finiteness specialization $"assertFinite"(e) := "AssertPosFinite"(|e| + 1)$. These guards wrap `Log`, `Log1p`, `Logit`, `Inv`, `Div`, `Lgamma`, `Tanh`, and comparisons so primal values, gradients, and exact HVPs remain untouched on the valid domain while domain violations and overflow faults surface identically to the reference interpreter.

== Verification receipts, three-tier assumption ledger, and trust boundary

No realistic probabilistic programming system proves every line of code down to silicon. External language importers (e.g., translating Stan source into the IR) and unconstrained bijector lowering stages sit outside the constrained-frame Lean 4 proof chain. To surface these gaps explicitly, every compilation produces a tamper-evident *verification receipt* (SHA-256-sealed and exportable as RFC 8259 NDJSON with zero external JSON libraries) that partitions all compilation steps into three tiers:
- `Proved`: rewrites backed by a Lean 4 `SoundRewrite` theorem and a replay-verified `RewriteCertificate` (recording `rule`, `theorem`, `cert_digest`, `pre_hash`, and `post_hash`).
- `Tested`: lowering or runtime steps validated empirically against an independent reference interpreter without a structural certificate (e.g., unconstrained bijector Jacobian attachment or fused kernel lowering); strict certified mode rejects any uncertified rewrite unless explicitly acknowledged.
- `Assumed`: external front-end translations or trust-root assumptions recorded as `(key, by, reason)` entries.

Across compilations, an *assumption ledger* stored in a deterministic ordered map reconciles each new receipt against previously approved assumptions. It tags each entry `New` (first appearance), `Accepted` (identical `model_hash`, authority, and rationale), or `Revised` (any hash or metadata change), turning silent trust-boundary drift into a deterministic, reviewable diff. @tab:tcb summarizes the full threat model and TCB boundary.

#figure(
  tab(
    table(
      columns: (1.1fr, auto, 2.3fr),
      align: (left, center, left),
      table.hline(stroke: 1pt),
      table.header([*Component / Property*], [*Tier*], [*Guarantee & Explicit Boundary*]),
      table.hline(stroke: 0.5pt),
      [8 structural IR rewrites (Passes 1, 3, 4a--4e, 5)], [`Proved`], [Exact $nu bind K = mu$ in Lean 4 over $RR$ and $ENN$; side conditions replayed per compile by minimal-TCB checker.],
      [Support exhaustiveness & normalization provenance], [`Proved`], [Cylindrical support lifting and DAG prior mass $= 1$ proved in Lean 4; checked syntactically on every IR.],
      [Scalar block-diag precision positivity], [`Proved`], [25-word Farkas certificate replayed in $O("nodes")$ overflow-checked `i64` arithmetic; zero SMT solver in TCB.],
      [Unconstrained bijectors, lowering & runtime kernels], [`Tested`], [Branch-isolated lowering and domain/overflow guards validated by two-layer differential verification (AST/DAG fuzzer, linearity guards, and 23-value IEEE-754 edge matrix); recorded in receipt.],
      [External front-end importers (e.g. Stan)], [`Assumed`], [Not formally proved equivalent to source syntax; tracked via `Assumed` entries and ledger drift reconciliation.],
      [IEEE-754 rounding vs. real semantics], [`Assumed`], [Lean 4 soundness holds over exact $RR$/$ENN$; machine rounding, subnormals, and non-x86-64 FP drift lie outside `SoundRewrite`.],
      [Foundational toolchain], [`Assumed`], [Lean 4 kernel & standard axioms `{propext, Classical.choice, Quot.sound}`, Rust compiler, and FIPS 180-4 SHA-256 collision resistance.],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Trust boundary and threat model across the three verification tiers. The untrusted optimizer, graph pattern matchers, and heuristic planners sit entirely outside the TCB.],
) <tab:tcb>

= Empirical Evaluation, Differential Verification, and TCB Footprint

A proof-carrying probabilistic compiler must be evaluated along four independent axes: (1) the size, safety, and axiom hygiene of its trusted computing base and mechanized proofs, (2) its deterministic rejection rate under adversarial compiler-bug injection, (3) two-layer differential verification of the lowering and numerical-kernel boundary, and (4) end-to-end compilation latency, sampling efficiency, and posterior accuracy on real statistical models.

== Formalization and TCB footprint

@tab:tcb_metrics reports exact static measurements of the Lean 4 mechanization and the standalone replay verifier.

#figure(
  tab(
    table(
      columns: (1.8fr, auto, 1.5fr),
      align: (left, right, left),
      table.hline(stroke: 1pt),
      table.header([*Metric*], [*Measured Value*], [*Scope / Verification Basis*]),
      table.hline(stroke: 0.5pt),
      [Certified `SoundRewrite` compiler passes], [8], [Passes 1, 3, 4a, 4b, 4c, 4d, 4e, and 5],
      [Full companion Lean 4 proof corpus], [4,490], [4,375 core (3,510 thm + 865 lem; Lean 4.37.0) + 115 overlap (Lean 4.24.0), incl. 7 same-line `@[simp]` (4,368 / 4,483 line-leading)],
      [Audited Lean 4 declarations (core rewrite suite)], [169], [10 core IR, pass, support, and provenance modules (5,363 lines)],
      [Audited Lean 4 declarations (compiler PPL suite)], [299], [All 15 PPL modules (7,812 lines incl. `#print axioms` harness)],
      [Non-standard axioms / `sorry` placeholders], [0 / 0], [Strictly `{propext, Classical.choice, Quot.sound}` across core & overlap libraries (excl. statement-only challenge stubs)],
      [Replay verifier production SLOC (non-comment)], [5,847], [Standalone replay-verifier crate: 6 safe Rust modules (6,740 production lines; 7,051 incl. unit tests)],
      [Replay verifier `unsafe` code blocks], [0], [Enforced globally via `#![forbid(unsafe_code)]` in replay-verifier crate],
      [Trusted dependency closure (model/IR crate)], [8,448 raw], [Pure-Rust FIPS 180-4 SHA-256 (358 raw lines), `Density::content_hash`, and IR type definitions],
      [Farkas checker production SLOC (non-comment)], [430], [Standalone `i64` word-array replayer; max 4,096 words / 512 ops],
      [Receipt & assumption ledger SLOC (non-comment)], [240], [Canonical SHA-256 + RFC 8259 NDJSON; zero external JSON],
      [External crypto / JSON / SMT dependencies], [0 / 0 / 0], [Pure-Rust FIPS 180-4 SHA-256; portable to `wasm32-unknown-unknown`],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Directly measured static footprint of the Lean 4 mechanization, the standalone minimal-TCB replay verifier, and its companion model/IR dependency closure. Production SLOC excludes blank lines, comments, and inline unit tests.],
) <tab:tcb_metrics>

The standalone replay-verifier crate comprises 5,847 non-comment lines of safe Rust with zero `unsafe` blocks (`#![forbid(unsafe_code)]`) and zero external cryptographic, JSON, or SMT dependencies. By module, this breaks down into 3,843 lines for structural witness checking across all 8 passes, 871 lines for the 10-rule floating-point pattern matcher and bitwise taint analysis, 430 lines for the Farkas linear-arithmetic checker, 429 lines for canonical certificate encoding, 240 lines for receipts and assumption-ledger reconciliation, and 34 lines for the crate interface. Its trusted dependency closure also includes the companion model/IR crate (8,448 raw lines), which houses the pure-Rust FIPS 180-4 SHA-256 implementation (358 raw lines), `Density::content_hash`, and the constrained-frame IR type definitions.

== Adversarial certificate fault injection

To verify that the replay checker rejects sound-looking but semantically invalid optimizer outputs, we exercise six adversarial fault classes targeting distinct failure modes of probabilistic compilers (@tab:faults). Across the verifier and pass test suites, we run 58 typed diagnostic assertions (11 in the replay-verifier crate), 60 `.is_err()` rejection checks, and 35 `.expect_err()`/`.unwrap_err()` rejection checks. Every typed assertion confirms deterministic rejection with its expected diagnostic variant, and every `.is_err()`, `.expect_err()`, and `.unwrap_err()` check confirms rejection. Two additional contract guards defined in Algorithm 1, `UnexpectedJacobians` and `ModelHashMismatch`, are enforced statically by the verifier but are not yet covered by dedicated automated negative tests.

#figure(
  tab(
    table(
      columns: (auto, 1.3fr, 1.2fr, auto),
      align: (center, left, left, center),
      table.hline(stroke: 1pt),
      table.header([*Class*], [*Seeded Compiler Bug / Adversarial Mutation*], [*Expected Deterministic Rejection*], [*Rejection*]),
      table.hline(stroke: 0.5pt),
      [M1], [Dropped/corrupted non-centered scale or sign error in Pass 5 reconstruction], [`InvalidPostFactors`], [100%],
      [M2], [Eliminated variable leaked into a dependent support bound (`beta < 1 - alpha`) or surviving factor], [`LeakedVariableReference`], [100%],
      [M3], [Wrong missingness mask polarity, `Stage::Param` mask on `| mi`, or non-finite data in RHS covariate], [`InvalidObsFactor` / finiteness guard], [100%],
      [M4], [Negative Farkas weight, signed `i64` overflow, unasserted goal, oversized payload, or trailing words], [`TonoReplayFailed` (`TonoError::*`)], [100%],
      [M5], [Tampered `pre`/`post` hash chain, duplicate `FactorId`, vacuous rewrite (`pre == post`), or mismatched theorem name], [`DigestMismatch` / `PreDensityHashMismatch` / `VacuousRewrite`], [100%],
      [M6], [Pass 1 stabilization applied to `Eq`/`Ne`-tainted expression (signed-zero flip) or `LogMix` with unproved $p in (0, 1)$], [`InvalidFpStabilize`], [100%],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Adversarial compiler-bug fault-injection suite across 6 bug classes. The suite runs 58 typed diagnostic assertions verifying the expected error variant (11 in the replay-verifier crate), plus 60 `.is_err()` and 35 `.expect_err()`/`.unwrap_err()` negative checks, with 100% deterministic rejection. `UnexpectedJacobians` and `ModelHashMismatch` are enforced in Algorithm 1 but are not yet covered by automated negative tests.],
) <tab:faults>

== Two-layer differential verification of lowering and numerical kernels

To validate the `Tested` lowering boundary (Section 5.3) between the certified constrained-frame IR and executable density/HVP evaluation, we run a two-layer differential verification suite against the independent reference interpreter:
+ *Layer 1: Grammar-directed AST & Model-API DAG fuzzer with structural linearity guards.* A seeded generator emits both surface-language `.num` programs and direct Model-API IR DAGs, covering valid and Pass 0-rejected cases alike. Every accepted model is checked against four universal oracles. First, parsing, checking, optimization, and lowering must not panic. Second, the reference interpreter and compiled density evaluators (both unoptimized and Pass 1--5 certified plans) must match in primal outcome and value across typical finite, zero, signed-zero, and extreme ($10^(plus.minus 160)$) probe points; direct reference primal comparison is skipped when Passes 3--4 marginalize latent variables, and `Infinity`/`DivisionByZero` rescue is permitted on extreme probe points or Pass 1-stabilized plans. Third, true primal-to-gradient and Hessian-vector product (HVP) outputs on typical finite probe points are validated against central finite differences (gradient step $h = 10^(-6)(1 + |q|)$; HVP steps $h = 10^(-5)$ and $h/2$), skipping non-finite or extreme magnitudes ($|g| > 10^(10)$, $|"hvp"| > 10^9$, $|"lp"| > 10^(12)$), non-differentiable kinks, and isolated-point branch discontinuities; these checks verify finite-difference consistency, not reference-interpreter derivative parity. Fourth, four structural complexity guards prevent exponential blowup in lowering:
  - an $N = 512$ plated `select(x[i] > 0, x[i], -x[i])` guard asserting $O(1)$ captures and batched conditional fusion (`0` unfused scalar branches);
  - a depth-$30$ shared deterministic DAG chain ($d_i = "logAddExp"(d_(i-1), d_(i-1))$) feeding dynamic `select`, asserting linear $O(D)$ total operations and value slots;
  - a depth-$16$ alternating `&&`/`||` boolean chain asserting linear $O(D)$ conditional branches; and
  - an $N = 1024$ vectorized `select` reduction/expansion guard asserting linear operations and $O(1)$ captures.
+ *Layer 2: 23-value IEEE-754 edge-value matrix (with explicit exclusions).* We sweep 26 unary and 7 binary scalar elementwise IR operators over a 23-value IEEE-754 grid:
  $ {plus.minus 0.0, plus.minus 10^(-308), plus.minus 10^(-160), plus.minus 10^(-6), plus.minus 0.5, plus.minus 1.0, plus.minus 30, plus.minus 40, plus.minus 1000, plus.minus 10^(160), plus.minus infinity, "NaN"}. $
  Two lowering exclusions apply: `Erfcx` and `LogBesselI0` are explicitly unsupported in `CompiledDensity` lowering and skipped at bind time, and dynamic binary `Pow` excludes finite $a <= 0$ with finite $b$ because it lowers via $exp(b ln a)$. On all remaining grid points and binary pairs, the matrix checks primal parity across the reference interpreter, unoptimized compiled density, and Pass 1--5 certified plans. It matches finite values and classifies non-finite outcomes together without requiring a three-way distinction between `OutsideSupport` and arithmetic faults, directly exercising the branch-free domain/overflow witness guards of Section 5.3. For derivatives, Layer 2 checks HVPs by finite-differencing the compiled gradient on smooth, finite, well-conditioned interior points (excluding domain boundaries, non-smooth kinks, and $|x| > 10^4$ or $0 < |x| < 10^(-6)$, where finite-difference perturbations are ill-conditioned). IR-level matrix checks compare scalar first-derivative implementations directly, while true primal-to-gradient central finite-difference checks (step $10^(-6)(1 + |q|)$) run in the Layer 1 differential fuzzer.

== End-to-end compilation latency, sampling efficiency, and case studies

We benchmark end-to-end compilation and posterior sampling on an AMD Ryzen 9 5900X workstation (4 threads per cell, sequential uncontended shards, 4 chains $times$ (1,000 warmup + 1,000 draws) = 4,000 draws, 4 independent seeds per model, 1,800 s timeout). Across all 26 native `.num` benchmark models (104 runs per method), @tab:bench_agg compares `Full Native` (the zero-C++ proof-carrying native pipeline, and the sole arm executing certified Passes 1--5 and certificate replay) against six baselines: `White-Box (C++ gradients, uncertified source-graph lift)` (a C++-gradient arm that lifts `.stan` source into a model graph without running certified structural passes or certificate replay), `Black-Box` (C++-compiled unoptimized sampling), and four external Bayesian inference engines.

#figure(
  tab(
    table(
      columns: (1.45fr, auto, auto, auto, auto, auto, auto, auto, auto),
      align: (left, right, right, right, right, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Method*], [*OK*], [*Std+*], [*Prec.*], [*Rel.*], [*Sil. Fail*], [*Compile*], [*Total*], [*BESS/s*]),
      table.hline(stroke: 0.5pt),
      [*Full Native (zero-C++, certified)*], [104/104], [88.5%], [84.6%], [98.1%], [0], [29 ms], [0.42 s], [676.9],
      [White-Box (C++ gradients, uncertified source-graph lift)], [104/104], [88.5%], [84.6%], [100.0%], [0], [17.53 s], [18.54 s], [848.7],
      [Black-Box (C++, unoptimized)], [104/104], [87.5%], [83.7%], [97.1%], [0], [17.53 s], [20.81 s], [337.4],
      [NumPyro], [104/104], [70.2%], [60.6%], [83.7%], [2], [3.19 s], [4.00 s], [266.5],
      [Stanli], [103/104], [71.2%], [54.8%], [81.7%], [2], [13 ms], [0.68 s], [238.2],
      [CmdStan (diag-E)], [103/104], [70.2%], [59.6%], [83.7%], [2], [14.60 s], [16.85 s], [88.6],
      [nutpie], [104/104], [64.4%], [58.7%], [72.1%], [0], [17.55 s], [22.86 s], [78.7],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Aggregate benchmark results across all 26 native `.num` models (104 runs per method; 4 chains $times$ 1,000 warmup + 1,000 draws; medians across models/cells). Four of the 104 `Full Native` runs came from a cold-start calibration drift-quarantined shard on `exact_multimodal_4d`. Only `Full Native` runs the certified compiler pipeline: 3 of 26 models (`pdb_radon_variable_intercept_slope_noncentered` and the two `eight_schools` variants) trigger certified Passes 1/3/4/5, while the remaining 23 execute only lowering and/or `Tested` Pass 6 bijectors. *Std+* and *Prec.* denote Standard+ and Precision posterior accuracy against split-reference ground truth; *Rel.* denotes reliable (`ok`) cells; *Sil. Fail* counts silent failures; *Total* is median end-to-end compile plus sampling time. *BESS/s* is exact median true split-reference Bias-ESS divided by sampling wall time, which includes the approximately 29 ms compilation overhead for `Full Native` but excludes C++ compilation time for BridgeStan/CmdStan arms. Remaining external baselines on the same 26 models: `CmdStan dense-E` 57.0, `walnutpie` 5.3, `BlackJAX SMC` 3.5.],
) <tab:bench_agg>

Only `Full Native` runs the certified compiler passes and replay verifier; `White-Box (C++ gradients, uncertified source-graph lift)` lifts `.stan` source into a model graph without running Passes 1--5 or certificate replay. Native compilation eliminates C++ toolchain overhead: median compile time drops from 17.53 s to 29 ms (a $615 times$ unrounded reduction) and median end-to-end total time drops from 18.54 s to 0.42 s. Accuracy matches `White-Box` at 88.5% Standard+ and 84.6% Precision, with zero silent failures; reliability is 98.1% versus 100.0%. Native throughput reaches 676.9 median true split-reference Bias-ESS/s, compared with 848.7 for `White-Box`, 337.4 for `Black-Box`, 266.5 for `NumPyro`, and 88.6 for `CmdStan` diag-E; the native median Bias-ESS is 313.7.

Only 3 of 26 native `.num` benchmark models (`pdb_radon_variable_intercept_slope_noncentered` and the two `eight_schools` variants) trigger certified Passes 1/3/4/5, while the other 23 execute only lowering and/or `Tested` Pass 6 bijectors. The 26-model aggregate throughput, including the $2.0 times$ ratio over `Black-Box` (which also changes the gradient backend), therefore reflects the full native backend and sampler stack, not certified structural passes alone. Four of the 104 direct-native runs (`exact_multimodal_4d`) came from a cold-start calibration drift-quarantined shard.

@tab:bench_models reports five representative models exercising our certified structural passes (`Full Native`) and high-dimensional native lowering.

#figure(
  tab(
    table(
      columns: (1.2fr, 1.0fr, auto, auto, auto, auto),
      align: (left, left, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Model*], [*Dimension / Pass*], [*Native Compile*], [*Native Wall*], [*White-Box Sample Wall*], [*Native BESS/s*]),
      table.hline(stroke: 0.5pt),
      [`radon_varying_slopes`], [176D $->$ 6D (Pass 4b)], [1.0 ms], [0.249 s], [---], [---],
      [`radon_nc`], [175D $->$ 5D (Pass 4d)], [1.0 ms], [0.24 s], [0.46 s], [405.6],
      [`eight_schools` (centered)], [10D $->$ 2D (Pass 4a)], [$< 1$ ms], [0.02 s], [0.04 s], [31,361],
      [`friends_hmm_regime`], [42D marginalized HMM (0 passes)], [0.20 s], [0.87 s], [0.76 s], [324.3],
      [`pdb_bym2_offset_only`], [3,845D spatial GMRF], [0.81 s], [8.58 s], [6.94 s], [37.6],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Representative individual models under certified native compilation (`Full Native`; medians over 4 seeds, 0 divergences across all five models, and 4/4 Precision on all four metered suite models). *Native Wall* includes native compilation, whereas *White-Box Sample Wall* reports sampling-only wall time for the uncertified C++-gradient source-graph lift arm (excluding its C++ compilation time). *Native BESS/s* reports exact true split-reference Bias-ESS/s. `radon_varying_slopes` is the 4-seed structural case study confirming 176D $->$ 6D Pass 4b elimination with 1 verified certificate.],
) <tab:bench_models>

On `radon_varying_slopes`, certified multivariate block-diagonal elimination (Pass 4b) collapses 176 parameters to 6 in 1.0 ms of compile time and samples in 0.249 s (0.25 s) median with zero divergences. Similarly, `radon_nc` collapses 175D $->$ 5D in 0.24 s total native time (405.6 Bias-ESS/s, versus 2.38 s sampling plus 14.6 s compilation for CmdStan). On `eight_schools` (centered), Pass 4a collapses 10D $->$ 2D in 0.02 s with zero divergences, 4/4 Precision, and 31,361 Bias-ESS/s, whereas CmdStan suffers 96.0 median divergences and 1/4 Standard+.

The benchmark model `friends_hmm_regime` is authored as a salted 42D continuous marginalized HMM target, with a random affine reparameterization $(A, b)$ that prevents coordinate-aligned shortcuts. Because the target is already marginalized and affinely reparameterized, 0 structural passes fire. Even so, it achieves 4/4 Precision in 0.87 s total native time and 0.76 s uncertified White-Box sample time (324.3 and 649.9 Bias-ESS/s), while all seven external baselines score 0/4 Standard+ (the six HMC/NUTS peers show $hat(R) > 1.7$, and `BlackJAX SMC` records median $hat(R) = 1.094$). By contrast, Pass 3 `finite[State]` forward marginalization and FFBS reconstruction run on discrete-state HMMs such as the standalone worked example `regimes.num` outside the 26-model cross-PPL benchmark suite. On `regimes.num`, Pass 3 eliminates 120 discrete states and simplex bijectors map the remaining 9 constrained continuous coordinates to 6 unconstrained coordinates, collapsing 129 constrained/discrete coordinates to 6 unconstrained continuous coordinates. Finally, the 3,845-dimensional spatial model `pdb_bym2_offset_only` completes in 8.58 s total native time versus 35.5 s total for uncertified White-Box (6.94 s sampling plus 28.6 s compilation), reaching 37.6 and 51.0 sampling-wall Bias-ESS/s with 4/4 Precision.

= Related Work

We organize related work along four lines: denotational and mechanized PPL semantics, symbolic and structural probabilistic compiler passes, proof-carrying code and translation validation, and statistical/linear-algebraic foundations of our passes. @tab:related contrasts our system directly against the closest probabilistic verification and structural-compilation systems.

*Denotational and mechanized PPL semantics.* Measure-theoretic foundations for higher-order probabilistic programs with continuous distributions and soft constraints were established by Staton et al. @staton2016semantics using $s$-finite kernels and lifted to Cartesian-closed quasi-Borel spaces by Heunen et al. @heunen2017convenient. Ścibior et al. @scibior2018denotational gave denotational soundness proofs for composable Bayesian inference algorithms; Lew et al. formalized trace types for programmable inference @lew2020trace and sound automatic differentiation of expected values (ADEV) @lew2023adev. For Stan and variational inference, Baudart et al. @baudart2021compiling formalized compilation from Stan to generative languages, while Lee et al. studied verified stochastic variational inference @lee2020towards and static smoothness analysis @lee2023smoothness.

In proof assistants, Affeldt, Cohen, and Saito mechanized measure construction and $s$-finite kernel PPL semantics in Coq/Rocq @affeldt2023measure @affeldt2023semantics @affeldt2025semantics, and Hirata, Minamide, and Sato formalized quasi-Borel spaces and a probabilistic program logic in Isabelle/HOL @hirata2022flops @hirata2022qbs. In Lean 4 @demoura2021lean4, Mathlib @mathlib2020lean provides the `MeasureTheory` and `ProbabilityTheory.Kernel` library documented by Degenne @degenne2025kernels, on which our unnormalized-measure soundness proofs directly build.

Among verified compilers, *ProbCompCert* @tassarotti2023verified verifies density compilation for a scalar subset of Stan in Coq atop CompCert @leroy2009formal (catching a discrepancy in the Stan reference manual), but does not verify structural marginalization passes, multivariate or non-centered elimination, exact marginal evidence preservation, or certificate replay. *Zar* @bagnall2023zar verifies compilation of discrete `cpGCL` programs with unbounded loops into coin-flipping samplers in Coq; it targets discrete sampling, not continuous Gaussian or HMM marginalization or replayable certificates. *MLCert* @bagnall2019certifying certifies statistical generalization bounds for machine-learning learners modeled in a continuation monad in Coq, addressing a different problem from probabilistic density compilation.

*Symbolic and structural probabilistic compiler passes.* *Hakaru* @shan2017exact @narayanan2020symbolic introduced symbolic disintegration across Lebesgue, counting, and mixture base measures with paper-and-pencil measure-theoretic proofs, while *PSI* @gehr2016psi simplifies continuous and discrete programs into exact symbolic integrals and *Dice* @holtzen2020dice compiles discrete programs to weighted Boolean formulas. For runtime and semi-symbolic Rao--Blackwellization, *Birch* introduced delayed sampling @murray2018delayed and Atkinson et al. formalized *semi-symbolic inference* @atkinson2022semi for streaming SMC with paper soundness proofs. *Tensor variable elimination* @obermeyer2019tensor and *Funsor* @obermeyer2019funsor unify plated discrete and Gaussian contractions algebraically, and *SlicStan* @gorinova2019slicstan shreds Stan programs via an information-flow type system up to a data-dependent normalizing constant, later complemented by heuristic automatic reparameterization @gorinova2020automatic. Recent work on automatically marginalized HMC @lai2023marginalized @lai2024mixed accelerates linear mixed-effects models without mechanized proofs or certificate replay. None of these systems combines mechanized Lean 4 proofs of exact unnormalized-measure equality across eight structural passes with a decoupled minimal-TCB certificate checker.

*Proof-carrying code, translation validation, and Farkas certificates.* Our architectural split directly applies Necula's proof-carrying code @necula1997pcc and translation validation @pnueli1998translation @necula2000translation, together with Tristan and Leroy's verified translation validators inside CompCert @tristan2008formal @tristan2010simple and the minimal-TCB discipline of seL4 @klein2009sel4 and CakeML @kumar2014cakeml @tan2019cakeml. Our decoupled linear-arithmetic checker adapts reflexive Farkas proof checking @besson2006fast and auditable SMT proof formats such as LFSC @stump2013smt and cvc5's Alethe proofs @barbosa2022flexible to a tiny, zero-search integer replayer for precision positivity.

*Statistical and numerical foundations.* Pass 3 mechanizes the classical HMM forward-backward algorithm @rabiner1989tutorial and Scott's Bayesian FFBS trajectory reconstruction @scott2002bayesian; Pass 4a mechanizes West's online weighted sufficient-statistics recurrence @west1979updating; Pass 4b mechanizes canonical precision-form GMRF elimination @rue2005gaussian alongside augmented-QR stabilization; and Passes 4c--4d and 5 mechanize the centered vs. non-centered hierarchical parameterization theory of Papaspiliopoulos, Roberts, and Sköld @papaspiliopoulos2007general.

#figure(
  tab(
    table(
      columns: (1.05fr, auto, 1.35fr, 1.45fr),
      align: (left, center, left, left),
      table.hline(stroke: 1pt),
      table.header([*System*], [*Venue*], [*Primary Assurance Scope*], [*Gap Closed by This Work*]),
      table.hline(stroke: 0.5pt),
      [ProbCompCert @tassarotti2023verified], [PLDI 2023], [Coq-verified scalar Stan density compilation to CompCert C], [No structural marginalization, no exact evidence preservation, no certificate replay],
      [Hakaru @shan2017exact @narayanan2020symbolic], [POPL 2017 / TOPLAS 2020], [Paper measure-theoretic soundness of symbolic disintegration], [No mechanized prover proofs, no non-centered QR or masked `0*NaN`-safe passes, no replay TCB],
      [Birch @murray2018delayed], [AISTATS 2018], [Runtime delayed sampling for conjugate SMC], [Unverified dynamic graph bookkeeping; no offline HMC certificates or support-bound checks],
      [Funsor / TVE @obermeyer2019tensor @obermeyer2019funsor], [ICML 2019 / arXiv 2019], [Algebraic plated factor-graph tensor contractions], [No mechanized Lean 4 proofs, no arbitrary-likelihood non-centering, no minimal-TCB replay],
      [Semi-Symbolic @atkinson2022semi], [OOPSLA 2022], [Paper soundness proof for streaming semi-symbolic SMC], [Targets streaming SMC; no mechanized proofs, no $tau=0$ non-centered elimination or certificates],
      [SlicStan @gorinova2019slicstan @gorinova2020automatic], [POPL 2019 / ICML 2020], [Information-flow shredding up to constant; heuristic VIP reparam], [Not exact total-mass preserving; reparameterization unverified; no normalization provenance],
      [MLCert @bagnall2019certifying], [AAAI 2019], [Coq-verified generalization error bounds for learners], [Certifies classifier generalization, not PPL density compilation or structural marginalization],
      [Zar @bagnall2023zar], [PLDI 2023], [Coq-verified discrete `cpGCL` coin-flipping samplers], [Discrete sampling only; no continuous Gaussian/HMM marginalization or replay certificates],
      [*This work*], [---], [*Lean 4 $nu bind K = mu$ across 8 passes + minimal-TCB SHA-256 & Farkas replay*], [*Exact marginal evidence, support & provenance counterexamples, 3-tier assumption ledger*],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Positioning against verified probabilistic compilers and structural probabilistic inference systems.],
) <tab:related>

= Limitations, Artifact Availability, and Conclusion

== Limitations

Our architecture draws an explicit trust boundary with four concrete limitations:
+ *Real-valued vs. IEEE-754 semantics.* All Lean 4 `SoundRewrite` theorems operate over exact real numbers $RR$ and extended non-negative reals $ENN$. While Pass 1 eliminates known overflow and cancellation patterns and guards against signed-zero equality flips, finite-precision rounding errors, subnormal underflow, and cross-architecture libm differences remain outside the formal measure-equality proof and are tracked under the `Tested` / `Assumed` tiers.
+ *Unproved external front-ends.* Translating external surface languages (such as Stan) into the constrained-frame IR is not proved semantics-preserving in Lean 4. Every such translation is logged as an `Assumed` entry in the verification receipt and tracked across compilations by the assumption ledger.
+ *Unconstrained bijector and executable lowering.* Support bijectors, log-Jacobian determinants, and branch-isolated lowering attach after constrained-frame structural passes finish. They are currently validated empirically against an independent reference interpreter (`Tested`) using branch-free domain/overflow witness guards (Section 5.3) and two-layer differential verification (Section 6.3), without per-compile structural certificates.
+ *Structural coverage boundary.* Passes 3 and 4 require discrete Markov or conditionally affine-Gaussian substructures. Models with non-conjugate continuous latent couplings cannot be eliminated analytically; they fall back to Pass 5 automatic non-centering or uneliminated sampling without silently approximating the target.

== Mechanized formalization and artifact availability

The core mathematical results in Sections 2--4 are mechanized in Lean 4 over Mathlib with zero `sorry` placeholders across the core and overlap libraries (excluding statement-only challenge stubs) and zero custom axioms. Specifically, the Lean 4 mechanization covers Proposition 1, Theorem 1(1, 3--5), Theorem 2, Theorem 3(1--2), the grouped path-sum deletion identity (`hmm_deletion_state_marginal`), Theorems 4--8, Theorem 9(1--4) parameterized by the fiberwise-kernel predicate `IsFiberwiseKernel`, Theorem 10, and all supporting algebraic, West recurrence, augmented-QR, pushforward, and counterexample lemmas.

Three steps in this manuscript are proved analytically rather than mechanized separately in Lean 4: (i) Theorem 1(2) (posterior expectation invariance via monotone convergence), (ii) the explicit factorization of the backward $beta$ recursion in Theorem 3(3) (Lean mechanizes the underlying grouped path-sum identity `hmm_deletion_state_marginal`), and (iii) the concrete instantiation of the `IsFiberwiseKernel` hypothesis for Passes 3 and 4 (assumed as a hypothesis in the mechanized support-restriction theorem).

The full companion Lean 4 proof corpus totals 4,490 machine-checked theorems and lemmas: 4,375 in the core library on Lean 4.37.0 (3,510 theorems and 865 lemmas) plus 115 in the overlap suite on Lean 4.24.0 (97 theorems and 18 lemmas), including 7 same-line `@[simp]` declarations (4,368 core and 4,483 total line-leading). Within this corpus, the compiler-specific axiom-audit harness verifies 299 exported declarations across 15 library modules (7,812 lines including the audit harness) using exclusively the three standard Lean/Mathlib axioms `{propext, Classical.choice, Quot.sound}`. These 299 declarations comprise 169 declarations across 5,363 lines in the 10 core compiler-rewrite, support-exhaustiveness, and normalization-provenance modules, plus 130 companion numerical-kernel and bijector declarations. The companion proof archive and standalone safe-Rust replay verifier are prepared for public release alongside this manuscript; the mathematical development in this paper is self-contained.

== Conclusion

Structural compilation passes make Bayesian inference practical on complex hierarchical, sequential, and missing-data models, yet trusting an optimizing compiler blindly risks silent posterior corruption. We ground probabilistic compilation in exact unnormalized-measure soundness ($nu bind K = mu$) and mechanize eight structural passes alongside support-exhaustiveness and normalization-provenance theorems in Lean 4. Decoupling optimization from a small, zero-`unsafe`, zero-SMT certificate replay verifier and a three-tier assumption ledger keeps the trusted checking kernel small while leaving the optimizer free to use arbitrary heuristics.

#heading(level: 1, numbering: none)[Appendix A: Detailed Proofs for Section 3]

#heading(level: 2, numbering: none)[A.1 Algebraic derivations for Pass 1 stabilization rules]

We record the remaining scalar identities from @tab:fp_rules over $RR$:
- *`LogOneAdd` and `ExpSubOne`:* $log(1 + x) = log(x + 1) = log1p(x)$ and $exp(x) - 1 = expm1(x)$ hold by commutativity of addition and definition.
- *`LogOneAddExp` and `LogSigmoid`:* $log(1 + exp(x)) = log1p(exp(x)) = log1pExp(x)$ by definition; for $x > 0$, factoring $exp(x)$ gives $log(1 + exp(x)) = x + log(1 + exp(-x)) = x + log1p(exp(-x))$ with $-x < 0$, while for $x <= 0$ the argument $x <= 0$ already holds. Since $sigmoid(x) = (1 + exp(-x))^(-1)$, $log(sigmoid(x)) = -log(1 + exp(-x)) = -log1pExp(-x)$.
- *`LogDivOneSub` and `CloglogInv`:* For $0 < x < 1$, both $x > 0$ and $1 - x > 0$, so $log(x / (1 - x)) = log x - log(1 + (-x)) = log x - log1p(-x) = logit(x)$. For any $x in RR$, $1 - exp(-exp(x)) = -(exp(-exp(x)) - 1) = -expm1(-exp(x)) = cloglogInv(x)$.

#heading(level: 2, numbering: none)[A.2 Proof of West's online recurrence and centered marginal (Theorem 4)]

Let $w_1, dots, w_n > 0$ and $y_1, dots, y_n in RR$, with $W = sum_(i=1)^n w_i$ and $macron(y) = W^(-1) sum_i w_i y_i$ (using total division $0 / 0 = 0$ when $n = 0$).

*Weighted scatter-shift identity.* For any $a in RR$, expanding $(y_i - a)^2 = ((y_i - macron(y)) + (macron(y) - a))^2$ gives
$ sum_(i=1)^n w_i (y_i - a)^2 = sum_(i=1)^n w_i (y_i - macron(y))^2 + W (macron(y) - a)^2 + 2 (macron(y) - a) (sum_(i=1)^n w_i y_i - W macron(y)). $ <eq:app_scatter>
Because $sum_i w_i y_i = W macron(y)$ (trivially for $n = 0$, and by $W > 0$ for $n >= 1$), the cross term vanishes identically. Setting $a = 0$ gives $sum_i w_i y_i^2 = S + W macron(y)^2$.

*Centered marginal log-normalizer.* Combining $alpha ~ cal(N)(mu, tau^2)$ ($tau > 0$) with $y_i ~ cal(N)(alpha, s_i^2)$ yields $P = tau^(-2) + W$, $b = mu / tau^2 + W macron(y)$, and $c = -mu^2/(2 tau^2) - log tau - 1/2 log(2 pi) - 1/2 (S + W macron(y)^2) - D - n/2 log(2 pi)$. Substituting the algebraic identities
$ log(1/tau^2 + W) = log(1 + tau^2 W) - 2 log tau, wide (mu/tau^2 + W macron(y))^2 / (2(1/tau^2 + W)) = mu^2 / (2 tau^2) + (W macron(y)^2)/2 - 1/2 (W (macron(y) - mu)^2) / (1 + tau^2 W) $
into @eq:logquad_marg cancels $mu^2/(2 tau^2)$, $(W macron(y)^2) / 2$, $log tau$, and $1/2 log(2 pi)$, yielding @eq:p4a_centered.

*West's online step.* Let $W_0 >= 0$, $w > 0$, $W' = W_0 + w$, $r = w / W'$, and $macron(y)' = macron(y)_0 + r (y - macron(y)_0)$. Then $macron(y)_0 - macron(y)' = -r (y - macron(y)_0)$ and $y - macron(y)' = (1 - r)(y - macron(y)_0) = (W_0 / W')(y - macron(y)_0)$, so
$ W_0 (macron(y)_0 - macron(y)')^2 + w (y - macron(y)')^2 = (W_0 w^2 + w W_0^2) / (W')^2 (y - macron(y)_0)^2 = W_0 r (y - macron(y)_0)^2. $
Inducting on $n$ with @eq:app_scatter applied to the prefix $(w_1, dots, w_n)$ at $a = macron(y)'$ proves $(W_n, m_n, S_n) = (W, macron(y), S)$. Because batch sums $W$, $sum w_i y_i$, and $sum w_i (y_i - macron(y))^2$ are permutation-invariant, West's online output is invariant under any permutation of the input pairs.

#heading(level: 2, numbering: none)[A.3 Proof of augmented-QR residual and normal-equation identities (Theorem 5)]

Let the orthogonal block matrix $Q$ of order $K + N$ be partitioned as
#math.equation(block: true, numbering: none)[$ Q = mat(Q_(11), Q_(12); Q_(21), Q_(22)) $]
and satisfy $Q Q^top = I_(K+N)$ and $Q^top Q = I_(K+N)$, together with $Q_(11)^top + Q_(21)^top B = U$, $Q_(12)^top + Q_(22)^top B = 0$, $Q_(21)^top r = c$, and $Q_(22)^top r = rho$. Block multiplication of $Q Q^top = I$ gives four block identities:
$ Q_(11) Q_(11)^top + Q_(12) Q_(12)^top = I_K, quad Q_(11) Q_(21)^top + Q_(12) Q_(22)^top = 0, \
  Q_(21) Q_(11)^top + Q_(22) Q_(12)^top = 0, quad Q_(21) Q_(21)^top + Q_(22) Q_(22)^top = I_N. $
From the first two blocks,
$ Q_(11) U = Q_(11)(Q_(11)^top + Q_(21)^top B) + Q_(12)(Q_(12)^top + Q_(22)^top B) = I_K + 0 dot B = I_K, $
and $Q_(11) c + Q_(12) rho = (Q_(11) Q_(21)^top + Q_(12) Q_(22)^top) r = 0$. Therefore $U z = c$ implies $z = Q_(11) U z = Q_(11) c = -Q_(12) rho$. Similarly, the last two blocks give $Q_(21) U = B$ and $Q_(21) c + Q_(22) rho = r$, so $r - B z = (Q_(21) c + Q_(22) rho) - Q_(21) U z = Q_(22) rho$. From the $(2, 2)$ block of $Q^top Q = I$, $Q_(12)^top Q_(12) + Q_(22)^top Q_(22) = I_N$, hence
$ ||r - B z||_2^2 + ||z||_2^2 = rho^top (Q_(22)^top Q_(22) + Q_(12)^top Q_(12)) rho = ||rho||_2^2. $
Finally, expanding $U^top U = (Q_(11)^top + Q_(21)^top B)^top (Q_(11)^top + Q_(21)^top B) + (Q_(12)^top + Q_(22)^top B)^top (Q_(12)^top + Q_(22)^top B)$ and substituting the four $Q Q^top = I$ blocks yields $U^top U = I_K + B^top B$ and $U^top c = B^top r$, so $(I_K + B^top B) z = U^top U z = U^top c = B^top r$.

#heading(level: 2, numbering: none)[A.4 Proof of multivariate non-centered pushforward equivalence (Theorem 6)]

Assume $L_0$ has two-sided inverse $L_0^(-1)$ and let $P_0 = L_0^(-top) L_0^(-1)$, so $P_0 L_0 = L_0^(-top)$ and $L_0^(-top) L_0^top = I_K$. Let $b_"data" = sum_(i in I_g) w_i y_i X_i$, so $sum_(i in I_g) w_i (y_i - X_i^top mu) X_i = b_"data" - A_g mu$. Left-multiplying $(I_K + L_0^top A_g L_0) m_z = L_0^top (b_"data" - A_g mu)$ by $L_0^(-top)$ gives
$ L_0^(-top) m_z + A_g L_0 m_z = b_"data" - A_g mu arrow.r.double (P_0 + A_g)(mu + L_0 m_z) = P_0 mu + b_"data", $
since $P_0 L_0 m_z = L_0^(-top) m_z$. For the covariance, if $P_z P_z^(-1) = I_K$, then
$ (P_0 + A_g)(L_0 P_z^(-1) L_0^top) = (P_0 L_0 + A_g L_0) P_z^(-1) L_0^top = L_0^(-top) (I_K + L_0^top A_g L_0) P_z^(-1) L_0^top = L_0^(-top) L_0^top = I_K. $

#heading(level: 1, numbering: none)[Appendix B: Detailed Proofs for Section 4]

#heading(level: 2, numbering: none)[B.1 Fiberwise support restriction lemma (Theorem 9)]

Let $K : Theta arrow.r.squiggly Theta times Z$ be a fiberwise Markov kernel ($K(theta, S times Z) = ind_S (theta)$ for all measurable $S subset.eq Theta$). Fix $theta in Theta$, measurable $S subset.eq Theta$, and measurable $B subset.eq Theta times Z$.
- If $theta in S$, then $K(theta, S times Z) = 1$. Since $K(theta, Theta times Z) = 1$, finite additivity yields $K(theta, (S times Z)^c) = 0$. Because $B backslash (S times Z) subset.eq (S times Z)^c$, monotonicity gives $K(theta, B backslash (S times Z)) = 0$, hence $K(theta, B inter (S times Z)) = K(theta, B) = ind_S (theta) K(theta, B)$.
- If $theta in.not S$, then $K(theta, S times Z) = 0$, so monotonicity gives $K(theta, B inter (S times Z)) = 0 = ind_S (theta) K(theta, B)$.

Integrating this pointwise equality over $theta in Theta$ against $nu$ gives
$ (nu|_S bind K)(B) &= integral_Theta ind_S (theta) K(theta, B) dif nu(theta) = integral_Theta K(theta, B inter (S times Z)) dif nu(theta) \
  &= (nu bind K)(B inter (S times Z)) = mu(B inter (S times Z)). $
When $"passAdmissionFree"$ holds and $Z != emptyset$, Theorem 9(1) gives $J = S_"base" times Z$, yielding $(nu|_(S_"base") bind K) = mu|_J$.

#heading(level: 2, numbering: none)[B.2 Inductive prefix normalization proof (Theorem 10)]

Under $"AdmittedExactNormalization"(M)$, define for each prefix $k <= n$:
- base measure $lambda_k := product_(j=0)^(k-1) "Leb"|_("support"(s_j))$ on $RR^k$;
- prefix factor-product density $rho_k (x_0, dots, x_(k-1)) := product_(j=0)^(k-1) "ofReal"(exp(ell_j (x_(0..j-1), x_j)))$, where $ell_j$ is the unique admitted conditional log-density extracted from factor slot $phi(j)$;
- iterated conditional measure $pi_0 := delta_(\(\))$ on $RR^0$ and $pi_(k+1) := (pi_k times.o kappa_k) map "snoc"_k$, where $kappa_k (y)(B) := integral_(B inter "support"(s_k)) "ofReal"(exp(ell_k (y, z))) dif z$ and $"snoc"_k (y, z)$ appends $z$ to $y in RR^k$.

First, each $kappa_k$ is a Markov kernel because $integral_("support"(s_k)) exp(ell_k (y, z)) dif z = 1$ by the support-matched normalization hypothesis. Inductively, $pi_0$ is a probability measure, and if $pi_k$ is a probability measure then so is $pi_k times.o kappa_k$, and pushing forward along $"snoc"_k$ preserves total mass $1$.

Second, we prove $lambda_k withDensity(rho_k) = pi_k$ by induction on $k <= n$. For $k = 0$, both measures equal $delta_(\(\))$. For the step $k -> k + 1$, pushing the product $lambda_k times "Leb"|_("support"(s_k))$ forward along $"snoc"_k$ recovers $lambda_(k+1)$, and $rho_(k+1)("snoc"_k (y, z)) = rho_k (y) dot "ofReal"(exp(ell_k (y, z)))$. By Tonelli's theorem on $lambda_k times "Leb"|_("support"(s_k))$ and the induction hypothesis $lambda_k withDensity(rho_k) = pi_k$, for every measurable $A subset.eq RR^(k+1)$,
$ &(lambda_(k+1) withDensity(rho_(k+1)))(A) \
  &quad = integral_(RR^k) rho_k (y) (integral_("support"(s_k)) ind_A ("snoc"_k (y, z)) "ofReal"(exp(ell_k (y, z))) dif z) dif lambda_k (y) \
  &quad = ((pi_k times.o kappa_k) map "snoc"_k)(A) = pi_(k+1)(A). $
At $k = n$, reindexing the finite product over $j in {0, dots, n - 1}$ along the bijection $phi : {0, dots, n - 1} tilde.eq {0, dots, |fs| - 1}$ shows $rho_n$ equals the full factor-product density of $M$, hence $mu_M = pi_n$ and $mu_M (RR^n) = 1$.

#heading(level: 1, numbering: none)[Appendix C: Certificate Wire Format and Audit Schema]

#heading(level: 2, numbering: none)[C.1 Canonical 25-word Farkas certificate for Pass 4a precision positivity]

For Pass 4a scalar block-diagonal Gaussian elimination, the obligation
$ tau > 0, wide sigma > 0, wide n_g >= 0 wide tack.r wide 1 / tau^2 + n_g / sigma^2 > 0 $
uses five ordered atoms $[x_0, x_1, x_2, x_3, x_4] = [tau, sigma, n_g, tau^(-2), n_g / sigma^2]$ with trusted atom kinds `Var`, `Var`, `Var`, `InvSq(0)`, and `NonNegDivSq(2, 1)`. @tab:tono_trace gives the exact 25-word certificate replayed by the verifier.

#figure(
  tab(
    table(
      columns: (auto, 1.3fr, 1.8fr),
      align: (center, left, left),
      table.hline(stroke: 1pt),
      table.header([*Offsets*], [*`i64` Words*], [*Derived Fact / Semantics*]),
      table.hline(stroke: 0.5pt),
      [`0..4`], [`[MAGIC, 1, 5, 7]`], [Header: version 1, 5 atoms, 7 proof nodes],
      [`4..6`], [`[OP_ASSUME, 0]`], [Fact 0: $x_0 > 0$ ($tau > 0$)],
      [`6..8`], [`[OP_ASSUME, 1]`], [Fact 1: $x_1 > 0$ ($sigma > 0$)],
      [`8..10`], [`[OP_ASSUME, 2]`], [Fact 2: $x_2 >= 0$ ($n_g >= 0$)],
      [`10..13`], [`[OP_POS_INV_SQ, 0, 3]`], [Fact 3: $x_3 > 0$ ($1/tau^2 > 0$)],
      [`13..17`], [`[OP_NONNEG_DIV_SQ, 2, 1, 4]`], [Fact 4: $x_4 >= 0$ ($n_g / sigma^2 >= 0$)],
      [`17..23`], [`[OP_FARKAS_COMBINE, 2, 3, 1, 4, 1]`], [Fact 5: $1 dot "Fact"_3 + 1 dot "Fact"_4 => x_3 + x_4 > 0$],
      [`23..25`], [`[OP_ASSERT_GOAL, 5]`], table.cell(inset: (x: 4pt, top: 3.5pt, bottom: 6pt))[Asserts Fact 5 entails $tau^(-2) + n_g sigma^(-2) > 0$],
      table.hline(stroke: 1pt),
    )
  ),
  caption: [Exact 25-word Farkas certificate verifying strict posterior precision in Pass 4a.],
) <tab:tono_trace>

#heading(level: 2, numbering: none)[C.2 Verification receipt and assumption-ledger reconciliation]

A verification receipt (`numenomics-receipt/v1`) binds `schema_version`, `model_name`, `model_hash`, `proven` (`rule`, `theorem`, `cert_digest`, `pre_hash`, `post_hash`), `assumed` (`key`, `by`, `reason`), `unverified` (`pass`, `rule`, `reason`), and `all_certificates_verified` under a domain-separated canonical SHA-256 digest (`"numenomics.receipt.v1"`). Streaming export emits one header JSON object followed by one line per `proven`, `assumed`, and `unverified` entry in RFC 8259-escaped NDJSON.

Reconciling a receipt against a persistent `AssumptionLedger` (`numenomics-ledger/v1`, keyed deterministically by assumption `key`) produces:
- `New` when `key` is absent from the ledger, inserting `(model_hash, by, reason)`;
- `Accepted` when `key` exists and all three fields `(model_hash, by, reason)` match verbatim;
- `Revised` when `key` exists and any field changed, updating the stored record and flagging drift for explicit human or CI review.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
Automated coding, literature-search, and review tools assisted with formalization, verification, and drafting of this manuscript. The author bears full responsibility for all mathematical claims, formal proofs, and scientific conclusions.
