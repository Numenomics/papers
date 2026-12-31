#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo",
  subtitle: "White-Box Reparameterization, Exact Marginalization, Audited Compiled Densities, and Adaptive Sampling",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Standard Hamiltonian Monte Carlo (HMC) and No-U-Turn Samplers (NUTS) treat every posterior as a black-box log-density and gradient oracle. That interface hides hierarchical funnels, conditionally Gaussian latent blocks, and exact parameter symmetries written directly in the model code. Global mass matrices also struggle with varying local curvature, separated modes, and heavy tails. We introduce *Cascade*, a two-layer Bayesian posterior sampler that pairs front-end-agnostic white-box structural program analysis with black-box adaptive inference. When a model program is supplied, Layer 2 lowers it to a typed factor graph with conservative opaque-dependency tracking, peels affine maps, and integrates out conditionally Gaussian blocks via grouped-diagonal secants, sparse Approximate Minimum Degree (AMD) simplicial Cholesky with Takahashi selected-inverse log-determinant gradients, or Woodbury collapse. When marginalization declines, Layer 2 falls back to Kahn-ordered non-centering; for complete models, it provides exact forward-over-reverse Hessian-vector products and compiles audited native batched densities with stabilized floating-point kernels and mean-centered ordered bijectors. When no program is supplied or Layer 2 declines, Layer 1 scouts modes, folds exact signed-permutation symmetries, and delegates verified heavy-tailed, multimodal, or constant-Hessian targets to specialized kernels (including pilot-calibrated thinned independent Metropolis--Hastings). Remaining targets enter adaptive warmup that combines two-sample Mann--Whitney basin grouping, extended-horizon e-value basin screening, affine-invariant Hessian-pencil funnel discovery with one-sided neck-mass prior-versus-likelihood discrimination, and Fisher preconditioning, followed by bounded soft-randomized WALNUTS under a frozen post-warmup plan. A runtime output-contract gate separates posterior sample batches from opt-in randomized quasi-Monte Carlo and cross-fitted two-fold Meng--Wong bridge log-evidence estimates. Companion Lean 4 specifications (4,647 combined audited declarations: 4,532 on Lean 4.37.0 across five audit manifests---including 592 `NumenomicsPPL` compiler declarations---plus 115 Lean 4.24.0 overlap declarations; zero `sorry`, standard axioms only; 31 comparator specs / 755 pinned theorems replayed independently across six verification kernels in isolated sandboxes) and compiled compiler-IR proofs check core mathematical invariants and discrete control predicates.
    We evaluate Cascade `v0.9.0` on a 52-model, 1,860-cell four-threaded CPU benchmark locked flat at 2,270 MHz with full thermal telemetry (1,720 public cells across eight public splits plus an off-repo 7-model holdout cohort of 140 cells). On the 32-model Stan/BNN suite across ten active metered engines (128 runs/engine), white-box Cascade completes 128/128 runs with 99.2% Standard+ accuracy (96.1% Precision), 98.4% per-run reliability (1 flagged run on non-centered Radon and 1 silent failure on Three-Regime HMM seed 0), 96.9% diagnostic cleanliness, 425.2 median Bias-ESS/s (296.2 median Bias-ESS, 0.57 s median sampling wall time), and 2,922.4 median `min_ess_bulk/s`, outperforming `nutpie` on 32/32 models in warm `min_ess_bulk/s` ($34.77 times$ geometric mean / $24.24 times$ median) and 30/31 in Bias-ESS/s ($18.52 times$ GM / $8.83 times$ median). Black-box Cascade reaches 100.0% Standard+ (87.5% Precision), 96.1% reliability (5 flagged, zero silent failures), 89.1% cleanliness, and 174.4 median Bias-ESS/s, ahead of every external peer (BlackJAX NUTS 137.4, NumPyro 103.6, `nutpie` 73.0, dense CmdStan 47.6, diagonal CmdStan 45.3). On the nine-model canary/holdout split, white-box Cascade reaches 100.0% Standard+ and 100.0% Precision at 241.5 median Bias-ESS/s. On the 13-model Cross-PPL community split (`v09_pymc_jax`, 312 cells), zero-C++ native `.num` Cascade completes 52/52 runs (90.4% clean, 92.3% reliable, zero silent failures, zero timeouts; 0.01 s compile / 1.76 s wall / 1.96 s total), winning 10/13--11/13 warm `min_ess_bulk/s` ($4.56 times$--$5.36 times$ GM) and 13/13 (100%) compile-inclusive cold `min_ess_bulk/s` against `pymc_nutpie`, NumPyro, and BlackJAX NUTS ($26.98 times$--$34.57 times$ GM), with $1.52 times$--$1.96 times$ GM Bias-ESS/s. On the off-repo 7-model private holdout cohort (aggregate only), Cascade completes 28/28 runs (27/28 divergence-free, zero silent failures) and wins 6/7 paired models against `nutpie` ($4.53 times$ GM / $8.52 times$ median).
  ],
  keywords: (
    "Bayesian computation",
    "Hamiltonian Monte Carlo",
    "automated reparameterization",
    "conditional-Gaussian marginalization",
    "Takahashi selected inverse",
    "black-box funnel discovery",
    "cross-fitted bridge sampling",
    "formal verification",
  ),
  bib-path: "/23-cascade/manuscript/references.bib",
)

#let EE = math.bb("E")
#let RR = math.bb("R")
#let NN = math.bb("N")
#let Var = math.op("Var")
#let Cov = math.op("Cov")
#let diag = math.op("diag")
#let tr = math.op("tr")
#show "Bias-ESS/s": [Bias-#box[ESS/s]]
#show heading.where(level: 1): it => {
  v(12pt, weak: true)
  block(above: 0pt, below: 7pt, sticky: true, it)
}
#show heading.where(level: 2): it => {
  v(10pt, weak: true)
  block(above: 0pt, below: 6pt, sticky: true, it)
}
#show heading.where(level: 3): it => {
  v(8pt, weak: true)
  block(above: 0pt, below: 5pt, sticky: true, it)
}
#let tab(body) = {
  set text(size: 8.0pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 3.5pt, y: 3.2pt))
  body
}

= Introduction

Applied Bayesian modeling depends on posterior samplers that work reliably across awkward geometries without forcing practitioners to rewrite every model by hand @gelman2020workflow. Under the PAD taxonomy of Bürkner, Scholz, and Radev @buerkner2023pad, a posterior approximator is a triple $A = (cal(A), cal(I), cal(H))$ combining an algorithm $cal(A)$, a software implementation $cal(I)$, and hyperparameters $cal(H)$. Sampling failures arise in all three parts. Global Euclidean mass matrices struggle when curvature changes steeply across the posterior, as in hierarchical funnels. Black-box log-density oracles hide conditional Gaussian structure and exact parameter symmetries that are plain to read in the model code. Output interfaces can mix negatively correlated variance-reduction points with Markov chain draws. Finally, executable code can drift from the assumptions proved on paper.

Consider a 199-dimensional measurement-error model with 180 conditionally Gaussian latent variables. A black-box Hamiltonian Monte Carlo (HMC) sampler must explore all 199 coupled dimensions even though 180 of them integrate out analytically given the remaining 19 parameters. Yet marginalizing those 180 variables through a first-order interface such as BridgeStan @roualdes2023bridgestan (which exposes only log-densities and gradients, not Hessians) is not automatically faster. Naive two-pass finite-difference Hessian-vector products (HVPs) with one Hessian color class and three precision-parent hyperparameters require 2 baseline calls at $(u, 0)$ and $(u, w^*)$, 2 calls for the color HVP, and 2 perturbations of each precision parent at 2 calls each, totaling 16 inner gradient evaluations per reduced step. That $16 times$ overhead wipes out the wall-clock benefit of removing 90% of the parameter space.

We present *Cascade*, a two-layer Bayesian inference method with an open-source reference implementation. Cascade first removes exact structure exposed by the model program, then adapts its kernel choice, geometry, and local step sizes to whatever difficulty remains. Its design spans four components.

First, Layer 2 performs front-end-agnostic white-box structural simplification whenever a probabilistic program and its data are supplied via compiled Stan middle intermediate representation (MIR) or a native typed factor graph. Layer 2 lowers the model into a guarded dependency graph with conservative opaque-dependency tracking, peels invertible affine wraps, and integrates out conditionally Gaussian blocks. Marginalization chooses among grouped-diagonal secants, sparse Approximate Minimum Degree (AMD) simplicial Cholesky @amestoy1996approximate @davis2006direct with Takahashi selected-inverse log-determinant gradients @takahashi1973formation @rue2005gaussian, or Woodbury collapse; when marginalization declines, Layer 2 falls back to Kahn-ordered non-centering @kahn1962topological. On screened diagonal blocks, symbolic precision tapes paired with setup gradient secants cut reduced evaluation cost from 16 calls down to 2 inner gradient calls per step and 1 call per exact conditional lift. Complete models also run on audited native batched densities equipped with exact forward-over-reverse Hessian-vector products, pre-hoisted Gaussian fast paths, stabilized floating-point kernels @panchekha2015herbie, and mean-centered softplus ordered bijectors.

Second, Layer 1 provides black-box adaptive inference when no program is supplied or Layer 2 declines. Layer 1 maps modes through multi-start scouting and folds exact signed-permutation coordinate symmetries into a single representative copy. Verified heavy-tailed Student-$t$, separated multimodal, or constant-Hessian targets route directly to specialized kernels, including pilot-calibrated thinned independent Metropolis--Hastings (IMH) moves. Remaining targets enter an expanding-window warmup that groups chains with a two-sample Mann--Whitney level test @mann1947test, screens competing basins with extended-horizon bridge-sampling e-values, and discovers affine-obscured multi-driver scale funnels via Hessian pencils (`NeckPencil`) guarded by a one-sided neck-mass prior-versus-likelihood test ($kappa / n < 1/2$). Layer 1 then fits Fisher or symmetry-averaged metrics @seyboldt2026fisher and freezes its plan before running bounded soft-randomized WALNUTS @bourabee2026walnuts.

Third, runtime output contracts and mechanized trust boundaries separate sampling from numerical integration and verify core invariants. A runtime gate keeps default posterior sample batches distinct from opt-in integral estimates, which pair frozen randomized quasi-Monte Carlo (RQMC) with cross-fitted two-fold Meng--Wong optimal bridge sampling @meng1996simulating @wong2020properties. Key mathematical invariants are proved in this paper and checked alongside discrete control predicates in companion Lean 4 specifications (covering exact measure-preserving compiler rewrites, Takahashi selected-inverse traces, neck-mass discrimination, cross-fitted bridge bounds, and floating-point kernel stability) and compiled compiler-IR proofs, with every remaining gap stated explicitly.

Fourth, we evaluate Cascade `v0.9.0` under an experienced-practitioner fairness protocol with matched natural targets, differential 64-bit oracle parity checks, disjoint three-way reference chain allocation @scholz2026splitref, phase-split wall-clock accounting, flat-2,270 MHz clock-locked thermal auditing, and three-valued diagnostic reporting. Our 52-model / 1,860-cell benchmark comprises: (i) a 32-model Stan/BNN suite spanning core synthetic targets (5), classical applied hierarchies (3), compute-bound textbook models (7) @gelman2020workflow @mcelreath2020rethinking @gelman2020ros, Bayesian neural networks (2), PosteriorDB models (6) @magnusson2025posteriordb, and a nine-model canary/holdout split kept outside algorithm tuning (2 PosteriorDB holdout models and 7 unsalted orthogonal model families) across ten active metered four-threaded CPU engines; (ii) a 13-model Cross-PPL community split (`v09_pymc_jax`, 312 cells) comparing zero-C++ native `.num` Cascade directly against PyMC+`nutpie`, PyMC+`nutpie` (low-rank), NumPyro, BlackJAX NUTS, and BlackJAX SMC; and (iii) an off-repo 7-model private holdout cohort (140 cells, reported in aggregate only). Across the 32-model Stan/BNN suite (128 runs/engine), white-box Cascade reaches 99.2% Standard+ (96.1% Precision), 98.4% reliability (1 flagged run, 1 silent failure on Three-Regime HMM seed 0), 96.9% diagnostic cleanliness, 425.2 median Bias-ESS/s (296.2 median Bias-ESS, 0.57 s median sampling wall time), and 2,922.4 median `min_ess_bulk/s`, winning 32/32 models over `nutpie` on warm `min_ess_bulk/s` ($34.77 times$ GM / $24.24 times$ median) and 30/31 on Bias-ESS/s ($18.52 times$ GM / $8.83 times$ median). Black-box Cascade achieves 100.0% Standard+, 96.1% reliability (zero silent failures), and 174.4 median Bias-ESS/s, ahead of BlackJAX NUTS (137.4), NumPyro (103.6), `nutpie` (73.0), dense CmdStan (47.6), and diagonal CmdStan (45.3). On the 13-model Cross-PPL community split, zero-C++ native `.num` Cascade completes 52/52 runs (90.4% clean, 92.3% reliable, zero silent failures, zero timeouts) in 0.01 s median compile and 1.96 s median total time, winning 13/13 models in compile-inclusive cold `min_ess_bulk/s` against `pymc_nutpie`, NumPyro, and BlackJAX NUTS ($26.98 times$--$34.57 times$ GM).

The rest of the paper is organized as follows. Section 2 establishes the problem setup, notation, and top-level structure of Cascade. Section 3 develops the white-box program analysis layer, and Section 4 develops the black-box adaptive layer. Section 5 covers output-contract separation and mechanized verification boundaries. Section 6 places Cascade in the context of related samplers and automated inference methods. Section 7 presents the empirical benchmarks and mechanistic ablation, and Section 8 discusses limitations and future directions. Appendices A and B collect default thresholds, lowering guards, a worked structural example, and the full recursive WALNUTS tree specification.

= Background and Overview of Cascade

== Target density, HMC, and notation

Let $tilde(p)(z) = exp(ell(z))$ be an unnormalized posterior density on $RR^D$ with finite positive normalizing constant $Z = integral_(RR^D) tilde(p)(z) dif z$ and normalized target $p(z) = tilde(p)(z) \/ Z$. Standard gradient-based samplers interact with $p$ solely through a first-order oracle returning $(ell(z), nabla ell(z))$. Given a symmetric positive-definite inverse mass matrix $M^(-1) in RR^(d times d)$, Hamiltonian Monte Carlo introduces an auxiliary momentum $p ~ cal(N)(0, M)$ and evolves the Hamiltonian
$ H(z, p) = -ell(z) + 1/2 p^top M^(-1) p $ <eq:ham>
with symplectic leapfrog steps of size $h$, using the No-U-Turn Sampler (NUTS) @hoffman2014nuts @betancourt2017conceptual to choose trajectory lengths automatically.

Throughout the paper we keep notation non-overlapping:
- $D$ is the original model dimension (oracle space $RR^D$), and $d <= D$ is the reduced sampling dimension entering Layer 1 ($d = D$ without marginalization; $d = d_u$ when $d_w = D - d_u$ coordinates are integrated out).
- $pi$ denotes the circle constant exclusively; $nu$ denotes either the unnormalized Boltzmann measure on phase space $(z, p) in RR^d times RR^d$ (Section 4.4) or Student-$t$ degrees of freedom (Section 4.2), clear from context.
- $b in RR^D$ denotes an affine translation in $u = A z + b$, while $delta > 0$ denotes the WALNUTS energy-error tolerance.
- $C$ is the number of parallel chains, $n_"warm"$ the per-chain warmup transition count, $N_"pool"$ the pooled warmup draw count used for metric fitting, $N_"draw"$ the post-warmup draws per chain, and $N_"tot" = C N_"draw"$ the pooled post-warmup draw count (4,000 in our benchmarks).
- $G$ denotes either the discovered finite coordinate-symmetry group (Section 4.1) or an invertible congruence factor $G in RR^(d times d)$ in the preconditioning metric (Section 4.3), clear from context.

== Two-layer design and frozen-plan execution

Cascade splits posterior inference into two layers joined by a strict warmup freeze (@fig:arch and Algorithm 1). When a probabilistic program is available, Layer 2 transforms or simplifies the target *before* any Markov chain starts. When no program is available, or when Layer 2 declines, the raw oracle enters Layer 1 directly.

Every adaptive object in Layer 1 (coordinate transports, mass matrices, step sizes, WALNUTS halving caps, and any delegated proposal) is fitted during warmup on dedicated counter-based Philox-4x32 substreams @salmon2011parallel and frozen before production sampling begins. Production chains then evolve on independent Philox substreams conditional on that frozen plan (and a shared evaluation cap when finite). As in Stan and nutpie, parallel post-warmup chains are therefore neither unconditionally independent nor initialized at exact stationarity; each chain instead runs a time-homogeneous transition kernel targeting the exact posterior.

#figure(
  image("../results/fig_architecture.pdf", width: 100%),
  caption: [Two-layer architecture and execution flow of Cascade. When a program graph is supplied, Layer 2 peels affine maps ($u = A z + b$), attempts exact conditional-Gaussian Schur or Woodbury collapse (2 inner gradients per request on the symbolic diagonal route), and falls back to Kahn-ordered hierarchical non-centering ($T_1$). Complete models can also run on a native compiled density audited against the original oracle after sampling. Layer 1 runs multi-start scouting and coordinate-symmetry folding, delegates verified Student-$t$, multimodal, or constant-Hessian targets to specialized kernels directly to the output gate, and otherwise runs adaptive warmup (basin-evidence screening, funnel conditioning, and Fisher or Reynolds-averaged preconditioning) followed by frozen parallel production chains and symmetry orbit spreading. A runtime output-contract gate separates posterior sample batches from opt-in integral estimates.],
) <fig:arch>

#pagebreak(weak: true)
#algorithm(title: "Top-Level Cascade Inference")[
  *Input:* First-order oracle $(ell, nabla ell)$ on $RR^D$, optional model program and data, chains $C$, draws per chain $N_"draw"$, output contract (`sample-batch` or `integral-estimate`).
  *Output:* Posterior sample batch $[C][N'][D]$ (or abstention if $N' < 2$), or frozen RQMC integral estimates.
  + *Layer 2 (when program is supplied):* Lower the program to a guarded dependency graph; peel affine maps; attempt exact Schur or Woodbury marginalization, else Kahn-ordered non-centering; compile an audited native density when the model lowers completely (Algorithm 2).
  + *Layer 1 scouting and symmetry:* Run multi-start mode scouting and (when eligible) discover and fold exact signed-permutation coordinate symmetries (Section 4.1).
  + *Layer 1 kernel dispatch:*
    - If the target passes admission for frozen Student-$t$ IMH, tempered multi-chart bridging, or split-harmonic integration, sample with that delegated kernel (Section 4.2).
    - Otherwise run expanding-window warmup (basin tournament, funnel conditioning, Fisher or Reynolds-averaged preconditioning, and Stage-3 WALNUTS escalation), freeze the plan, and run $C$ parallel production chains (Section 4.3--4.4, Algorithm 3).
  + *Unfold, lift, reconstruct, and audit:* Spread draws across any verified symmetry group (except frozen Student-$t$ IMH, whose proposal already unfolds copies), lift any marginalized coordinates and map all draws back to $RR^D$, and audit any native compiled density on those reconstructed full-dimensional chains against the original oracle (discarding and rerunning on the raw oracle on mismatch).
  + *Output-contract gate:* Return posterior chains under the default sample-batch contract, or run frozen two-round defensive RQMC importance sampling under the opt-in integral-estimation contract (Section 5.1).
]

= White-Box Structural Simplification (Layer 2)

When a model is written in a probabilistic programming language, its source representation exposes linear transformations, hierarchical scale--location couplings, and conditionally Gaussian latent blocks directly. Layer 2 is front-end-agnostic: it operates on a typed factor graph over unconstrained continuous coordinates. Front-ends (either an external compiler's middle intermediate representation such as Stan's MIR or a native probabilistic program IR) supply variable types, whitelisted additive factor nodes carrying scalar expression tapes, optional leading affine maps, and an optional fallback density whenever full lowering is unavailable.

The native IR front-end enforces three structural safeguards during lowering. First, it requires strict order-preserving dimension-subsequence broadcasting, rejecting implicit outer broadcasts, transposed dimension orders, and numeric operations on booleans. Second, it isolates dynamic scalar `select` and short-circuit boolean expressions into fused lane-vectorized conditional branch sub-programs with $O(1)$ pre-captured plate-indexed slots, preventing exponential branch duplication and preserving untaken-branch domain safety. Third, it wraps domain-restricted operations (`log`, `log1p`, `logit`, `inv`, division, `lgamma`, and comparison operands prone to $plus.minus infinity$ overflow) in a zero-derivative positive-finite domain guard (`AssertPosFinite`) that rejects outside-support or non-finite inputs while preserving exact zero forward and reverse HVP tangents on valid inputs. Any unrepresentable operation (such as a dynamic branch, an implicit differential equation solver, or a matrix factorization) degrades soundly to an opaque leaf carrying the exact conservative set of unconstrained coordinates it touches. Lowering therefore classifies every model into one of three lift levels: full structural lift (zero opaque leaves), partial lift (non-opaque coordinates eligible for reparameterization while opaque-touched coordinates stay fixed), or full opaque fallback. Five soundness guards protect imperative lowering against semantic drift: additive factor splitting, mutation/shadowing/transform checks, conservative overload handling, target side-effect tracking, and loop-size caps (detailed in Appendix A.2).

Layer 2 applies three structural stages in fixed order: *affine peeling* first, *exact conditional-Gaussian marginalization* second, and *Kahn-ordered non-centering* as fallback whenever marginalization declines. Complete models can also execute on an audited native compiled density. Direct native execution exposes exact forward-over-reverse Hessian-vector products (HVPs) directly, whereas the wrapped `CompiledTarget` bridge delegates HVP requests to the original oracle (falling back to finite differences when the oracle is first-order).

*Exact forward-over-reverse Hessian-vector products.* When direct native execution requests a directional second derivative $H(z) v$ on a compiled tape, finite differences suffer from step-size cancellation and cost two oracle evaluations per direction. Layer 2 instead propagates primals and directional tangents $(y_i, dot(y)_i)$ in a single forward sweep (including first and second derivatives $(x_c, x'_c, x''_c)$ and log-Jacobian derivatives of constrained parameter transforms), seeds primal and tangent adjoints $(macron(y)_i, dot(macron(y))_i)$ at the objective, and executes one coupled reverse sweep:
$ macron(a) <- macron(a) + macron(y) f'(a), wide dot(macron(a)) <- dot(macron(a)) + dot(macron(y)) f'(a) + macron(y) f''(a) dot(a) $ <eq:hvp_rev>
for unary operations $y = f(a)$ (with the corresponding mixed-partial update for binary operations and exact softmax Hessian weights for `log_add_exp` and `log_sum_exp`), followed by the constrained-transform pullback $h_c = dot(macron(a))_c x'_c + macron(a)_c x''_c v_c + (log |x'_c|)'' v_c$. Normal log-CDF and log-CCDF tails switch to a three-term Mill's-ratio asymptotic expansion for $|x| > 30$ to prevent catastrophic cancellation. Total cost is a small constant multiple ($2$--$3 times$) of one gradient call, independent of dimension $D$. Operations lacking exact second-order rules (such as ODE solvers, eigendecompositions, or Cholesky factorizations) decline so Layer 1 falls back to finite-difference HVPs without misreporting out-of-support errors.

== Affine peeling and hierarchical non-centering

Models and benchmark harnesses sometimes wrap parameters in an invertible affine map $u = A z + b$ ($A in RR^(D times D)$ nonsingular, $b in RR^D$), which mixes coordinates and hides axis-aligned hierarchy. Affine peeling detects and inverts this map first, yielding the peeled log-density
$ ell_"peel" (u) = ell(A^(-1)(u - b)) - log |det A|. $ <eq:peel>

When marginalization declines, Cascade traverses the peeled dependency graph in Kahn topological order @kahn1962topological and extracts a set $cal(E) subset.eq {1, dots, D}$ of uniquely assigned, acyclic scale--location children:
$ u_c = mu_c (u_("pa"(c))) + exp(phi_c (u_("pa"(c)))) dot v_c quad (c in cal(E)), wide u_i = v_i quad (i in.not cal(E)), $ <eq:funnel>
where every parent in $"pa"(c)$ precedes $c$ in topological order and each $mu_c, phi_c : RR^(|"pa"(c)|) -> RR$ is globally $C^1$ and finite (compiled into reverse-mode scalar tapes). Defining $T_1 : v |-> u$ recursively via @eq:funnel and $T_0^(-1) : u |-> z = A^(-1)(u - b)$, the composite map $T = T_0^(-1) compose T_1$ maps sampling coordinates $v in RR^D$ back to oracle coordinates $z in RR^D$. An optional Stage-1 partial non-centering hook can also tune centering weights $alpha_c in [0, 1]$ once early warmup draws reveal how informative the likelihood is.

#theorem(title: "Global invertibility and exact pullback for affine peeling and non-centering")[
  Suppose $A in RR^(D times D)$ is nonsingular, the assigned child set $cal(E) subset.eq {1, dots, D}$ has an acyclic parent relation with each $c in cal(E)$ assigned at most once, $T_1$ acts as the identity on $i in.not cal(E)$, and every $mu_c, phi_c : RR^(|"pa"(c)|) -> RR$ is globally $C^1$ and finite on $RR^(|"pa"(c)|)$ (so $exp(phi_c) > 0$ everywhere). Then:
  (i) $T_1$ is a $C^1$ global bijection on $RR^D$ with lower-triangular Jacobian $D T_1$ in topological order, and $T = T_0^(-1) compose T_1$ is a $C^1$ global bijection with Jacobian $D T = A^(-1) D T_1$;
  (ii) the pulled-back log-density is
  $ ell_"pull" (v) = ell(A^(-1)(T_1 (v) - b)) - log |det A| + sum_(c in cal(E)) phi_c (u_("pa"(c))), $ <eq:pullback>
  preserving the normalizing constant $Z = integral_(RR^D) exp(ell_"pull" (v)) dif v$; and
  (iii) when $A$ is dense, $D T = A^(-1) D T_1$ is not lower triangular in general.
]

#proof[
  Given $z in RR^D$, set $u = A z + b$ and invert $T_1$ in topological order via $v_c = (u_c - mu_c (u_("pa"(c)))) exp(-phi_c (u_("pa"(c))))$ for $c in cal(E)$ and $v_i = u_i$ for $i in.not cal(E)$. Global finiteness of $mu_c, phi_c$ makes this two-sided inverse everywhere defined, so $T_1$ and $T = T_0^(-1) compose T_1$ are global bijections. In topological order, $u_c$ ($c in cal(E)$) depends only on earlier coordinates and on $v_c$ with diagonal derivative $(partial u_c) / (partial v_c) = exp(phi_c (u_("pa"(c)))) > 0$, while $(partial u_i) / (partial v_i) = 1$ for $i in.not cal(E)$. Hence $D T_1 (v)$ is lower triangular with determinant $product_(c in cal(E)) exp(phi_c (u_("pa"(c))))$. Multiplicativity of determinants gives
  $ log |det D T(v)| = log |det(A^(-1) D T_1 (v))| = -log |det A| + sum_(c in cal(E)) phi_c (u_("pa"(c))), $ <eq:pullback_det>
  and the change-of-variables theorem yields @eq:pullback. For part (iii), choosing $A$ as a $2 times 2$ planar rotation by $pi/4$ and $D T_1 = I_2$ gives $A^(-1) D T_1 = A^top$, whose upper-right entry is $sin(pi/4) = 1/sqrt(2) != 0$.
]

Computing $nabla_v ell_"pull" (v)$ takes one oracle call. Cascade evaluates $g_z = nabla ell(z)$ at $z = T(v)$, forms the peeled adjoint $g_u = A^(-top) g_z$, and sweeps $c in cal(E)$ in reverse topological order. At each child it sets $(nabla_v ell_"pull")_c = g_(u,c) exp(phi_c)$ and adds $g_(u,c) nabla mu_c + [1 + g_(u,c)(u_c - mu_c)] nabla phi_c$ onto parent adjoints, where $+1$ differentiates the log-Jacobian $phi_c$.

A central applied case is the Regularized (Finnish) Horseshoe @piironen2017sparsity with global scale $tau > 0$, local scales $lambda_j > 0$, and slab scale $c > 0$. Writing $a = log c^2$ and $b_j = 2(log tau + log lambda_j)$, the effective log-scale is
$ phi_j = 1/2 [ min(a, b_j) - log(1 + exp(-|a - b_j|)) ], $ <eq:horseshoe_phi>
with variance $exp(2 phi_j) = (c^(-2) + (tau lambda_j)^(-2))^(-1)$. Substituting $beta_j = exp(phi_j) v_j$ into @eq:pullback cancels the conditional Gaussian prior scale $-phi_j$ against the log-Jacobian $+phi_j$, leaving $-sum_j v_j^2 / 2$ up to constants while keeping likelihood coupling and hyperpriors on $(tau, lambda_j, c)$ intact.

== Exact conditional-Gaussian marginalization

When a large latent block is conditionally Gaussian given a smaller core of hyperparameters, sampling the latent block wastes both gradient calls and mixing time. Integrating those coordinates out analytically shrinks the sampling dimension and eliminates the funnel coupling altogether.

Partition peeled coordinates $u_"peel" in RR^D$ into core coordinates $u in RR^(d_u)$ ($d = d_u >= 1$) and an eliminated block $w in RR^(d_w)$ ($d_u + d_w = D$), and write $g_W (u, w) := nabla_w ell_"peel" (u, w)$. Whenever $ell_"peel" (u, w)$ is strictly quadratic in $w$ across $RR^(d_w)$ with symmetric positive-definite conditional precision $H(u) = -nabla_(w w)^2 ell_"peel" (u, w) succ 0$ and $C^1$ coefficients,
$ ell_"peel" (u, w) = ell_"peel" (u, 0) + g_W (u, 0)^top w - 1/2 w^top H(u) w, $ <eq:quad>
completing the square integrates $w$ out analytically to give the exact marginal log-density
$ ell_"marg" (u) = ell_"peel" (u, w^*(u)) + d_w/2 log(2 pi) - 1/2 log det H(u), wide w^*(u) = H(u)^(-1) g_W (u, 0). $ <eq:schur>

#proposition(title: "Envelope differentiation and grouped-diagonal gradient for the Schur marginal")[
  Fix $u_0 in RR^(d_u)$ and a coordinate direction $e_j$, and let $u(t) = u_0 + t e_j$. Assume $H(u(t))$ is symmetric positive definite and differentiable at $t = 0$, $ell_"peel" (u(t), 0)$ and $g_W (u(t), 0)$ are differentiable at $t = 0$, and $w^*(u(t))$ is differentiable at $t = 0$ with $H(u_0) w^*(u_0) = g_W (u_0, 0)$. Writing $partial_j ell_"peel" (u, w)$ for the partial derivative with respect to $u_j$ holding $w$ fixed:
  (i) the implicit derivative $dif w^* \/ dif t$ cancels, and Jacobi's identity gives
  $ partial_j ell_"marg" (u_0) = partial_j ell_"peel" (u_0, w^*(u_0)) - 1/2 tr(H(u_0)^(-1) partial_j H(u_0)); $ <eq:envelope>
  (ii) if $H(u) = diag(H_1 (u), dots, H_(d_w)(u))$ has positive differentiable group expressions $h_g (u)$ of multiplicities $m_g$ ($sum_g m_g = d_w$), then
  $ -1/2 partial_j log det H(u_0) = -1/2 sum_g m_g (partial_j h_g (u_0)) / (h_g (u_0)). $ <eq:grouped_diag>
]

#proof[
  Differentiating $ell_"peel" (u(t), w^*(u(t)))$ at $t = 0$ yields $partial_j ell_"peel" (u_0, w^*(u_0)) + nabla_w ell_"peel" (u_0, w^*(u_0))^top (dif w^*) / (dif t)$. From @eq:quad and symmetry of $H(u_0)$, $nabla_w ell_"peel" (u_0, w^*(u_0)) = g_W (u_0, 0) - H(u_0) w^*(u_0) = 0$. Applying $dif log det H = tr(H^(-1) dif H)$ to $-1/2 log det H(u(t))$ gives @eq:envelope. For grouped diagonal precisions, $log det H(u) = sum_g m_g log h_g (u)$, giving @eq:grouped_diag.
]

Given any marginal draw $u$ and an independent standard normal draw $xi ~ cal(N)(0, I_(d_w))$, stochastic conditional lifting
$ w = w^*(u) + L(u)^(-top) xi, wide H(u) = L(u) L(u)^top, $ <eq:lift>
reconstructs exact joint posterior draws whenever $u$ follows the exact marginal, preserving serial dependence across core MCMC draws.

*Two-gradient diagonal evaluation via setup secants and symbolic precision tapes.* How can we evaluate @eq:schur and @eq:envelope through a first-order oracle without paying for finite-difference Hessians at every leapfrog step? Because $g_W (u, w) = g_W (u, 0) - H(u) w$ is affine in $w$, any probe vector $v$ satisfies the exact unit-step gradient secant identity
$ H(u) v = g_W (u, 0) - g_W (u, v). $ <eq:secant>
At setup on an eligible diagonal block (zero opaque leaves, verified by compiler-IR predicates; thresholds in Appendix A.1), Cascade checks its extracted symbolic diagonal precision against @eq:secant along deterministic bit-plane $plus.minus 1$ vectors and one Rademacher vector (Appendix A.2). On blocks of up to 256 variables, every distinct coordinate pair disagrees on at least one bit-plane probe, catching hidden pairwise couplings such as graph Laplacians $(e_i - e_j)(e_i - e_j)^top$.

Once setup screening passes, production sampling issues no secant probes. Each reduced evaluation makes just *two* inner oracle calls: one at $(u, 0)$ to read $g_W (u, 0)$ and solve $w^* = H(u)^(-1) g_W (u, 0)$, and one at $(u, w^*)$ to read $ell_"peel" (u, w^*)$ and $partial_j ell_"peel" (u, w^*)$, adding the reverse-mode tape gradient of @eq:grouped_diag in $O(d_w)$ arithmetic. Each conditional lift @eq:lift needs just *one* inner gradient call at $(u, 0)$. During sampling, Cascade monitors conditional-mode stationarity with a precision-scaled floating-point certificate (Appendix A.2), discarding the Schur run and falling back to non-centering or abstention on any structural or lift fault. On non-symbolic constant-precision blocks with $K$ Curtis--Powell--Reid (CPR) Hessian colors @curtis1974estimation, reduced steps cost $2 + K$ calls and lifts cost $1 + K$.

*Sparse AMD simplicial Cholesky and Takahashi selected-inverse Schur collapse.* Many latent Gaussian models, including autoregressive state-space models, spatial intrinsic conditional autoregressive (ICAR) fields, and crossed random-effects hierarchies, have sparse non-diagonal conditional precisions $H(u)$ that do not reduce to diagonal or low-rank Woodbury form @rue2005gaussian. Forming dense $H(u)^(-1)$ in @eq:envelope costs $O(d_w^3)$ operations and $O(d_w^2)$ memory, erasing the benefit of marginalization at moderate $d_w$. Yet Jacobi's trace formula $tr(H(u)^(-1) partial_j H(u))$ reads only entries $(r, c)$ inside the sparsity pattern $cal(S)(H)$ of the precision matrix.

For sparse blocks ($16 <= d_w <= 4096$) whose upper-triangle nonzeros satisfy $2 thin "nnz"_"upper" (H) <= (d_w (d_w + 1)) \/ 2$, Cascade computes a fill-reducing Approximate Minimum Degree (AMD) permutation $P$ @amestoy1996approximate once at setup and caches the symbolic simplicial Cholesky pattern $cal(S)(L)$ of $H_"perm" (u) = P H(u) P^top = L(u) L(u)^top$ @davis2006direct. Admission requires both low fill ($2 thin "nnz"(L) <= (d_w (d_w + 1)) \/ 2$) and sub-cubic selected-inverse work ($4 sum_(j=0)^(d_w - 1) |L_(dot, j)|^2 <= d_w^3$). At each reduced step, numeric simplicial factorization yields $log det H(u) = 2 sum_j log L_(j j)$ and solves $H(u) w^*(u) = g_W (u, 0)$ without heap allocation. The Takahashi recursion @takahashi1973formation then computes the *selected inverse* $Z_(i j) = (H_"perm"^(-1))_(i j)$ strictly on the upper-triangular chordal pattern $cal(S)(L)$, ordered by the smaller index $i = d_w - 1, dots, 0$. At each level $i$, the off-diagonal entries $Z_(i j)$ ($j > i$) are computed first from already-known entries at levels $k > i$, and the diagonal entry $Z_(i i)$ is computed last using those same-level off-diagonals $Z_(i k)$:
$ Z_(i j) = -L_(i i)^(-1) sum_(k > i, L_(k i) != 0) L_(k i) tilde(Z)_(k j) quad (i < j), wide Z_(i i) = L_(i i)^(-2) - L_(i i)^(-1) sum_(k > i, L_(k i) != 0) L_(k i) Z_(i k), $ <eq:takahashi>
where $tilde(Z)_(k j) = Z_(k j)$ for $k <= j$ and $tilde(Z)_(k j) = Z_(j k)$ for $k > j$. Because $cal(S)(L)$ is chordal, every entry needed on the right-hand side of @eq:takahashi lies in $cal(S)(L)$ and is already available either from earlier levels $k > i$ (for $Z_(i j)$, $j > i$) or from the same-level off-diagonals $Z_(i k)$ just computed (for $Z_(i i)$). For generic sparse precision blocks without closed-form symbolic derivative tapes, Cascade estimates the sparse precision derivative $Delta H$ by central differences before applying the exact trace contraction @eq:takahashi_trace.

#proposition(title: "Exact sparse selected-inverse log-determinant gradient via Takahashi recursion")[
  Let $P$ be a permutation matrix, let $H(u) succ 0$ be symmetric positive definite and differentiable along $u(t) = u_0 + t e_j$ with sparsity pattern $cal(S)(H)$, and let $P H(u_0) P^top = L L^top$ be its lower-triangular Cholesky factorization with selected inverse $Z = (P H(u_0) P^top)^(-1)$ computed on $cal(S)(L) supset.eq cal(S)(P H P^top)$. Then:
  (i) $Z$ satisfies @eq:takahashi identically on every $(i, j) in cal(S)(L)$;
  (ii) writing $Delta H = partial_j (P H(u_0) P^top)$ supported on $cal(S)(P H P^top)$,
  $ partial_j (-1/2 log det H(u_0)) = -1/2 sum_((r, c) in cal(S)_"upper" (P H P^top)) w_(r c) Z_(r c) Delta H_(r c), wide w_(r c) = cases(1 & "if" r = c, 2 & "if" r != c,) $ <eq:takahashi_trace>
  using only entries of $Z$ inside $cal(S)(L)$ in $O(sum_j |L_(dot, j)|^2)$ flops and $O("nnz"(L))$ memory; and
  (iii) the spectral perturbation bound $||H^(-1)||_2 ||Delta H||_2 <= tr(H^(-1)) ||Delta H||_infinity = (sum_r Z_(r r)) ||Delta H||_infinity$ checks conditioning using only the Takahashi diagonal.
]

#proof[
  Since $L L^top Z = I$, multiplying on the left by $L^(-1)$ yields $L^top Z = L^(-1)$. Because $L^(-1)$ is lower triangular with diagonal entries $L_(i i)^(-1)$, reading entry $(i, j)$ of $L^top Z = L^(-1)$ gives $L_(i i) Z_(i j) + sum_(k > i) L_(k i) Z_(k j) = 0$ for $i < j$ and $L_(i i) Z_(i i) + sum_(k > i) L_(k i) Z_(i k) = L_(i i)^(-1)$ for $i = j$. Using symmetry $Z_(k j) = Z_(j k)$ and restricting $k$ to $L_(k i) != 0$ gives @eq:takahashi. Similarity invariance of the determinant gives $det(P H P^top) = det H$, and Jacobi's formula gives $partial_j (-1/2 log det H) = -1/2 tr(Z Delta H)$. Restricting the trace to the support of $Delta H$ and folding symmetric off-diagonal pairs yields @eq:takahashi_trace. For (iii), positive definiteness implies $||H^(-1)||_2 <= tr(H^(-1)) = sum_r Z_(r r)$ while symmetry implies $||Delta H||_2 <= ||Delta H||_infinity$ up to row-sum norm (and directly $||Delta H||_2 <= ||Delta H||_F$); the diagonal trace bound monitors relative roundoff without dense solves.
]

*Woodbury linear-regression collapse and pre-hoisted Gaussian fast paths.* In $N < P$ Gaussian linear regression, the conditional precision has diagonal-plus-low-rank form $H(u) = D(u)^(-1) + X^top Sigma(u)^(-1) X$, with positive diagonal $D(u), Sigma(u)$ and design matrix $X in RR^(N times P)$. Factoring the $N times N$ matrix $M(u) = Sigma(u) + X D(u) X^top = L_M L_M^top$ via the Woodbury identity and matrix determinant lemma yields
$ H(u)^(-1) = D - D X^top M^(-1) X D, wide log det H(u) = log det M - log det D - log det Sigma $ <eq:woodbury>
in $O(N^2 P + N^3)$ time instead of $O(P^3)$. Exact conditional reconstruction draws $xi_1 ~ cal(N)(0, D)$ and $xi_2 ~ cal(N)(0, Sigma)$ and solves only the $N times N$ Cholesky system $L_M$ without forming $H(u)^(-1)$ densely. When the design matrices of a Gaussian block are data-constant across evaluations, Layer 2 hoists one of three exact algebraic reductions at setup. A *spectral two-group path* handles $H = tau_y G + tau_w I$ via a single eigendecomposition $G = Q diag(lambda) Q^top$, reducing evaluation and exact analytic gradients to $O(d_w)$ with zero Cholesky calls. A *block-arrowhead Schur path* handles $J$ plate blocks of size $b_j <= 8$ coupled to $H_"hub" <= 16$ hub variables in $O(J b^3 + H_"hub"^3)$. Finally, a *pre-hoisted multi-group diagonal-inverse trace* handles $H = tau_y G_y + D_"prior"$ by computing $tr(H^(-1) G_y) = (d_w - sum_i (H^(-1))_(i i) D_i) / tau_y$ directly from diagonal inverse entries without forming $H^(-1) G_y$.

== Audited native compiled densities

Even after reparameterization or marginalization, calling an external automatic-differentiation library on every leapfrog step can dominate runtime when a model has thousands of Gaussian observations. When a model lowers with zero opaque leaves, Layer 2 compiles a native batched reverse-mode density directly. It replaces Gaussian likelihoods with exact sufficient summaries (cell means and triangular QR factors), so each gradient scales with the number of parameters and groups instead of the number of observations.

Three numerical and structural refinements stabilize these compiled densities across extreme parameter regimes.

*Stabilized floating-point kernels.* Guided by Herbie-style error analysis @panchekha2015herbie and verified algebraically in Lean 4, primitive log-densities and reverse-mode adjoints branch away from overflow, underflow, and catastrophic cancellation. Cauchy and Student-$t$ log-densities switch to reciprocal-scaled `log1p` when $|z| > 10^(50) sqrt(nu)$. The `log_sigmoid` kernel lowers to $-"softplus"(-x)$ instead of $x - "softplus"(x)$, `cauchit_inv` switches to $arctan(-1/x)/pi$ for $x < -1$, and `log_softplus` transitions smoothly to $x$ below $-37$ and $log x$ above $37$ (relative tail error $< 10^(-16)$). SIMD `softplus` and `sigmoid` preserve subnormal tails below $-700$, and reverse-mode division factors $g / b$ before multiplying by $a / b$ to prevent denominator-squared overflow.

*Mean-centered softplus ordered bijector.* Standard exponential-cumulative ordered transforms $x_k = x_0 + sum_(j=1)^k exp(u_j)$ suffer asymmetric endpoint drift and unbounded $exp(2 u_j)$ curvature along pinned order-statistic ridges. Compiled densities instead map unconstrained $u in RR^(n+1)$ to strictly increasing $x in RR^(n+1)$ via $c_0 = 0$, $c_k = sum_(j=1)^k "softplus"(u_j)$, and $x_k = u_0 + c_k - (n+1)^(-1) sum_(m=0)^n c_m$. Because the centering matrix is unimodular ($det = 1$), the exact log-Jacobian is $log |det D T(u)| = -sum_(j=1)^n "softplus"(-u_j)$, while the derivative $sigma(u_j) in (0, 1)$ is globally 1-Lipschitz with curvature bounded uniformly by $sigma(u_j)(1 - sigma(u_j)) <= 1/4$.

*Exact constrained-frame rewrites and deterministic certificate replay.* When compiling native probabilistic programs directly, Cascade applies exact constrained-frame rewrites covering floating-point expression stabilization, discrete HMM forward marginalization, centered and non-centered univariate or multivariate block-diagonal Gaussian elimination, multi-observation masked affine-Gaussian elimination with $0 dot "NaN"$-safe branching, and automatic non-centering. These rewrites can emit deterministic structural certificates replayed by a minimal trusted checker before sampling starts.

The compiler builds this density from the lifted factor graph or directly from the model source, supporting user functions, ordered and Cholesky-correlation parameters, matrix factorizations, exponentiated-quadratic GP kernels, recurrences, and step-matched `integrate_ode_rk45` solvers. Unsupported constructs, such as discrete parameters or any support boundary not provable from the program, are refused with a diagnostic reason and never approximated.

The caller's original oracle remains the authority on what is sampled. Four rules enforce this boundary:
+ *Pre-run certification (contradiction-aware):* Before sampling begins, Cascade checks log-densities and gradients against the oracle at 8 random points around the origin so an invalid lift is caught immediately. Gradient arbitration separates concrete *contradictions* (any log-density mismatch or non-finite value) from *unresolved* gradient discrepancies masked by finite-difference cancellation. Cascade checks both Richardson stencil sides and radii, evaluating the distinct opposite side even at power-of-two one-sided rounding boundaries where one side rounds back to $x$; any observed contradiction takes strict precedence and rejects immediately. Only when no contradiction occurs on any stencil side may pre-run certification excuse a probe. Writing $m_i = max(|g_(O,i)|, |g_(C,i)|)$ and $u = epsilon_"mach"/2$, a probe is excused if subtracting the per-coordinate ULP allowance $16 u (1 + log max(1, m_i)) m_i$ leaves the residual within the combined log-density-plus-scaled-norm budget, if the stencil discrepancy lies within $64 u max(|ell_O|, |ell_C|)$ (classified as unresolved), or if it reflects independently confirmed erratic rounding noise. At least 4 of the 8 probes must pass unconditionally.
+ *Post-run audit (100% strict):* After sampling, Cascade compares the compiled log-density and gradient against the oracle at up to 16 evenly spaced draws per chain (always including the final draw), with no ULP-resolution or rounding excuses. Log-densities must agree to within $epsilon = 10^(-4)$ up to one global additive constant. On finite support, a uniform bound $|Delta ell(x)| <= epsilon$ guarantees total variation distance $"TV"(P_O, P_C) <= tanh(epsilon / 2) approx 5 times 10^(-5)$, Kullback--Leibler divergence $"KL" <= epsilon^2 / 2$, and squared Hellinger distance $H^2 <= 1 - 1 / cosh(epsilon / 2)$. Any mismatch discards all draws and reruns on the raw oracle without the lifted graph.
+ *Values outrank gradients, except on collapsed runs:* External autodiff libraries occasionally return inaccurate adjoints (for example, Stan's gradient of `eigenvectors_sym` at repeated eigenvalues). On uncollapsed runs, where gradients only guide proposals, Cascade checks linearized log-density errors over posterior displacements against the $10^(-4)$ budget and resolves larger disagreements by nested Richardson finite differences of both log-densities. On collapsed runs (Schur or Woodbury marginalization), gradients determine conditional means directly. Cascade therefore requires the posterior-spread-weighted discrepancy across all coordinates to satisfy
  $ sum_(i=1)^D |g_(C,i) - g_(O,i)| hat(sigma)_i <= 10^(-4), $ <eq:collapsed_audit>
  rejecting any unresolved zero-spread coordinate with nonzero discrepancy and allowing no finite-difference override.
+ *Unified evaluation budget:* Compiled calls, pre-run and post-run oracle checks, any discarded run, and its fallback all count toward the total evaluation budget. If no budget remains for fallback after an audit failure, the run abstains.

Compiler-IR proofs verify the draw-release gate, audit-index schedule, and budget arithmetic. Floating-point comparisons are tested instead of proved, and a finite post-run audit cannot detect an error supported strictly outside the region the sampler visited.

#algorithm(title: "Layer-2 White-Box Structural Program Analysis")[
  *Input:* First-order oracle $(ell, nabla ell)$ on $RR^D$, model program (Stan MIR or native typed factor graph) and data, run configuration.
  *Output:* Transformed target on $RR^d$ (with optional native compiled density, exact HVP oracle, and conditional lift) passed to Layer 1.
  + Lower the program and data into a front-end-agnostic DAG-memoized factor graph under the five soundness guards (Appendix A.2), tracking conservative opaque-dependency sets (`L2` full, `L1` partial, `L0` opaque).
  + *Affine peeling:* Detect and invert leading affine maps $u = A z + b$ via @eq:peel.
  + *Conditional-Gaussian marginalization (tried first):* Check structural rules and IR-verified predicates. Attempt Woodbury collapse @eq:woodbury, pre-hoisted data-constant Gaussian fast paths (spectral, block-arrowhead, or diagonal-inverse trace), sparse AMD simplicial Cholesky with Takahashi selected-inverse log-det gradients @eq:takahashi and @eq:takahashi_trace, or grouped-diagonal Schur collapse @eq:schur screened via setup secant probes @eq:secant. On symbolic diagonal admission, evaluate reduced steps in 2 inner gradients via @eq:envelope and @eq:grouped_diag, monitor stationarity (Appendix A.2), and lift draws in 1 inner gradient via @eq:lift.
  + *Hierarchical non-centering fallback:* If marginalization declines, extract Kahn-ordered edges @eq:funnel and pass @eq:pullback to Layer 1.
  + *Native compiled density and exact HVP (when eligible):* Compile a batched reverse-mode density with stabilized floating-point kernels, mean-centered `OrderedSoftplus` bijectors, exact Gaussian summaries, and forward-over-reverse HVP @eq:hvp_rev (used directly under native execution; `CompiledTarget` delegates HVP requests to the original oracle). Certify at 8 random points before sampling and audit at up to 16 draws per chain afterward (enforcing @eq:collapsed_audit on collapsed runs). Discard all draws and rerun on the raw oracle without the graph on any failure.
]

= Black-Box Adaptive Inference (Layer 1)

When no program graph is supplied, or once Layer 2 hands off a simplified target on $RR^d$, Layer 1 must handle unknown modes, exact symmetries, heavy tails, funnels, and spatially varying curvature using only $(ell, nabla ell)$. It runs four phases in order: mode scouting and symmetry folding, delegated kernel dispatch, adaptive warmup, and frozen parallel production.

== Multi-start mode scouting and coordinate symmetries

=== Mode scouting and volume-adjusted scoring

Finding modes is not enough: raw peak height $ell(hat(z)_m)$ favors razor-thin spikes that carry almost no posterior mass. The analytic Laplace log-evidence at a mode $hat(z)_m$ with local precision $H_m = -nabla^2 ell(hat(z)_m) succ 0$,
$ cal(L)_m = ell(hat(z)_m) + d/2 log(2 pi) - 1/2 log det(H_m), $ <eq:laplace>
corrects for local volume. It is exact for Gaussians, though not a universal lower bound:

#proposition(title: "Exact Gaussian invariance and non-Gaussian overestimation of the Laplace score")[
  (i) For $tilde(p)(z) = Z (2 pi)^(-d/2) (det Sigma)^(-1/2) exp(-1/2 (z - mu)^top Sigma^(-1) (z - mu))$ with $Sigma succ 0$ and $Z > 0$, evaluating @eq:laplace at $hat(z) = mu$ and $H = Sigma^(-1)$ gives $cal(L) = log Z$, invariant to $Sigma$.
  (ii) For general densities, @eq:laplace is not a lower bound on $log Z$: for $ell(x) = -x^2 \/ 2 - x^4$ on $RR$, $x = 0$ is the strict mode with $H = -ell''(0) = 1$ and $0 < Z < sqrt(2 pi)$, so $cal(L) = 1/2 log(2 pi) > log Z$.
]

#proof[
  For (i), $ell(mu) = log Z - (d/2) log(2 pi) - (1/2) log det Sigma$ cancels $-1/2 log det H = 1/2 log det Sigma$. For (ii), $ell'(x) = -x - 4 x^3 = 0$ uniquely at $x = 0$ with $ell''(0) = -1$; since $ell(x) < -x^2 \/ 2$ for all $x != 0$, $0 < Z < sqrt(2 pi)$ and $log Z < 1/2 log(2 pi) = cal(L)$.
]

Layer 1 launches parallel dispersed L-BFGS scouts with running diagonal scale estimates $s$ (default start counts, probe counts, and thresholds appear in @tab:defaults). Three geometric steps build the basin catalog.

*Clustering, separating-hyperplane barriers, and ridge protection.* Endpoints are clustered by scale-normalized distance and a 3-point chord test. Constrained ascent on the hyperplane orthogonal to the chord between candidate basins estimates the barrier between them (any continuous path must cross that hyperplane, so $min(ell_a, ell_b) - sup_"plane" ell$ lower-bounds the true barrier when the supremum is reached). Tangential restarts around chord-midpoint saddles prevent curved annular ridges from fragmenting into fake modes, while a strong peak discovered on the separating hyperplane is promoted as a new candidate basin.

*Transverse-score mode discovery and cached anchor Cholesky.* Cascade projects scores orthogonal to the span of already-found modes and ascends in both directions along dominant residual transverse axes, uncovering modes missed by isotropic starts. In moderate dimensions ($d <= 32$), Cascade also caches the dense anchor Cholesky factor, with diagonal secant variances clamped to $[10^(-18), 10^18]$ (scales $[10^(-9), 10^9]$).

*Entropy-adjusted probe scoring and provisional dead-trap pruning.* At each anchor $(hat(z), s)$, Cascade averages $ell(hat(z) + m s dot.o zeta_r)$ over common standard-normal probes $zeta_r$ at two scales $m in {1.0, 0.35}$:
$ hat(cal(E))_m = 1/(k_"valid") sum_(r in "valid") ell(hat(z) + m s dot.o zeta_r) + sum_(j=1)^d log(m s_j) + d/2 (log(2 pi) + 1), $ <eq:probe_score>
retaining the higher finite score and falling back to analytic diagonal Laplace when needed. Basins trailing far behind the leader are provisionally marked as dead traps.

=== Coordinate symmetry discovery, Reynolds metrics, and orbit spreading

Many posteriors come in exact copies. Exchanging mixture components, flipping the sign of a latent factor together with its loadings, or permuting hidden units in a neural network leaves the density unchanged. Every copy holds equal posterior mass, yet Markov chains rarely cross between them, and a scout mistakes copies for separate basins.

Right after scouting and before selecting a kernel, when the evaluation budget is uncapped and the target did not pass the constant-Hessian screen, Cascade searches for signed permutations $g(x)_i = s_i x_(sigma(i))$ ($s_i in {-1, +1}$, $sigma in S_d$) of the unconstrained coordinates that leave $ell$ invariant. Because signed permutations are orthogonal, gradients transform equivariantly: $nabla ell(g(x)) = g(nabla ell(x))$. Partitioning coordinates by values and gradients at symmetric test points never separates coordinates that a symmetry can swap. Ruling out symmetry when none exists takes 2--4 gradient evaluations. Discovering generators takes up to roughly $40 d$ plus two calls per basin and coordinate, verifying every candidate against both $ell$ and $nabla ell$ at random points around the origin and inside every scouted basin.

Verified generators are closed into the finite group $G$ they generate, driving four steps.

*Basin folding.* Scouted basins in the same $G$-orbit collapse into one representative, turning a purely symmetric multimodal target into a unimodal one. When distinct non-equivalent basins remain, each basin's orbit size ($|G|$ divided by its stabilizer size) weights its mass and supplies charts to the multi-chart bridge (up to 24 charts).

*Single-copy alignment vs. connected symmetry and Reynolds-averaged metrics.* When symmetric copies are separated by barriers, warmup aligns chains into one representative copy so cross-copy spread does not inflate the fitted covariance. When chains already cross freely between copies (connected symmetry), Cascade skips forced alignment. Given any symmetric positive-definite inverse mass matrix $M^(-1)$, Cascade forms its exact Reynolds average over $G$:
$ M_G^(-1) = 1/(|G|) sum_(g in G) Q_g M^(-1) Q_g^top, $ <eq:reynolds>
where $Q_g$ is the signed-permutation matrix of $g$. Each term is congruent to $M^(-1) succ 0$, so $M_G^(-1)$ remains strictly positive definite, is $G$-invariant ($Q_g M_G^(-1) Q_g^top = M_G^(-1)$), preserves kinetic energy across copies, and makes preconditioned Hessians orthogonally similar across every copy.

*Uniform orbit spreading.* Under exact uniform sampling from $G$, because every $g in G$ preserves both Lebesgue measure and $p$, spreading transforms a draw law $Q$ into the exact posterior $p$ *if and only if* $Q$ already agrees with $p$ on every $G$-invariant set. Spreading therefore repairs imbalance between symmetric copies completely while leaving non-symmetric basin-weight errors untouched. After production sampling finishes, Cascade draws an independent element of $G$ for each sample via an IR-verified 32-bit multiply-shift index at each stabilizer-chain level (with bounded selection bias within $2^(-32)$ per choice). The sole exception is the frozen Student-$t$ IMH kernel, whose mixture proposal already unfolds all symmetric copies directly.

*Runtime audit and invariant diagnostics.* Cascade re-checks 64 draws and their symmetry images during warmup and up to 256 draws after production; any mismatch discards the symmetry and reruns without it. Because spreading moves permuted coordinates independently across draws, Cascade computes an invariant mixing diagnostic as the maximum rank-normalized split-$hat(R)$ over $G$-invariant polynomial summaries (orbit sums of squares and sign-adjusted orbit sums). Practitioners should likewise assess mixing on $G$-invariant functions such as log-densities or predictions. Only signed permutations of unconstrained coordinates are detected; component swaps under a stick-breaking simplex transform of three or more weights are not signed permutations and remain untouched.

== Delegated kernels for heavy-tailed, multimodal, and Gaussian targets

Standard HMC struggles on three common geometries: its gradients vanish in heavy tails, it crosses high barriers slowly between modes, and it spends unnecessary leapfrog work on nearly quadratic targets. Right after scouting and symmetry folding, Layer 1 checks whether the target qualifies for one of three specialized kernels, falling back to adaptive HMC whenever admission declines (exact numeric thresholds appear in @tab:defaults).

=== Frozen Student-$t$ IMH with pilot-calibrated thinning

On heavy-tailed elliptical posteriors (and clean light-tailed multimodal mixtures in low dimensions), Cascade probes up to 8 surviving basins whenever scouting encountered no pruned-trap clutter. At each basin, evaluating the radial score $s(r) = -r partial_r ell(c + r u)$ at two dimension-scaled radii exploits an exact Student-$t_nu$ identity: with $p = nu + d$ and any unknown whitening scale $c > 0$,
$ s(r) = (p r^2) / (c + r^2), $ <eq:radial_score>
so two radial scores recover both $p$ and $c$ algebraically regardless of scale. An IR-verified predicate enforces $s_2 >= s_1$ to reject decreasing radial scores caused by mode interference. Candidate peaks must also pass empirical far-field gradient residual checks across multiple shells and a 96-draw held-out pilot checking relative ESS, deterministic empirical stationary IMH acceptance, maximum-to-mean weight ratio, and Pareto $hat(k)$. Admitted targets build a frozen Student-$t$ mixture proposal with Laplace-matched scale $L_Sigma = sqrt((nu + d) / nu) L_"Laplace"$ (unfolding any discovered symmetry copies directly into the mixture) and conservative degrees of freedom $nu' <= nu$. Under an exact Student-$t_nu$ target, $nu' <= nu$ guarantees pointwise tail domination; on general posteriors, the radial, gradient, and pilot checks are empirical screens, not global tail proofs.

Unthinned IMH produces sticky runs whenever a draw lands at a high importance-weight excess $Delta_"max"$ @mengersen1996rates. Cascade therefore selects a frozen thinning stride $k in {1, dots, 8}$ strictly from the held-out pilot before production begins, combining three rules capped by the per-chain evaluation budget. First, bulk persistence $rho_"avg" = 1 - hat(a)_"pilot"$ (where $hat(a)_"pilot"$ is the deterministic empirical stationary acceptance on the held-out pilot) sets
$ k_"acc" = ceil((log(1\/32)) / (log rho_"avg")) $
when $rho_"avg" > 1\/9$, so $rho_"avg"^k <= 1\/32$ and geometric integrated autocorrelation time satisfies $"IAT" <= 5\/4$. Second, Mengersen--Tweedie tail persistence $rho_"tail" = 1 - exp(-Delta_"max")$ sets
$ k_"tail" = ceil((log(1\/3)) / (log rho_"tail")) $
when $rho_"tail" > 1\/3$ (geometric $"IAT" <= 2$). Third, pilot relative ESS adds $k_"ess" = ceil(1 / hat("rESS"))$ only when $hat("rESS") < 0.85$. Because $k$ is fixed before production, the $k$-step kernel $P^k$ preserves exact target invariance (with the geometric-IAT bounds holding under geometric lag-$t$ decay). Production interleaves 1-evaluation cached IMH moves with fixed-stride, state-independent random-walk Metropolis rescue steps every 16 recorded draws at substep 0. As proved in our companion formalization, empirical ESS on proposal draws alone cannot detect a completely missed mode, so this route relies on the preceding multi-start scout and symmetry unfolding for mode coverage.

=== Tempered multi-chart bridge

When at least two non-equivalent surviving basins have comparable mass, no pruned traps clutter three or more raw clusters, and a clear separating barrier exists ($d <= 96$), scouted basins and their local inverse-Hessian Cholesky factors $L_j$ hand off directly at zero extra evaluations. Each mode chart $T_j (z) = c_j + L_j F_j (z)$ applies a $C^2$ Johnson--Geyer radial tail map $F_j$ @johnson2012variable alongside one broad defensive chart (weight floored at $[2(B+1)]^(-1)$) to form a mixture reference $q = sum_j w_j q_j$ and residual $R(x) = ell(x) - log q(x)$. The tempered joint $Pi_beta (j, z) prop w_j phi(z) exp(beta R(T_j (z)))$ is exact at $beta = 0$ and has $x$-marginal $p$ at $beta = 1$. Cascade constructs an adaptive deterministic even-odd (DEO) ladder @syed2022nrpt $0 = beta_0 < dots < beta_M = 1$ ($M >= 2$), caches residual evaluations across bit-equivalent transitions, and pairs fixed-$z$ chart jumps and within-chart split-harmonic moves with conservative-$nu$ Student-$t$ IMH moves, returning unweighted draws from the $beta = 1$ chain.

=== Constant-Hessian split-harmonic kernel

On unimodal targets ($1 <= d <= 1024$, subject to evaluation budget), a 37-evaluation directional central-difference screen ($1 + 4(2 + 2 + 1 + 4) = 37$ gradient evaluations on a successful full screen) tests curvature constancy. When it passes, Cascade builds a frozen mode-centered diagonal-plus-low-rank harmonic potential $U_0 (z) = 1/2 (z - c)^top A (z - c)$ and integrates its exact linear flow inside a palindromic Strang splitting $"kick"(h/2) compose "harmonic"(h) compose "kick"(h/2)$ on the residual potential $R(z) = -ell(z) - U_0 (z)$. A random-origin Metropolis orbit preserves exact target invariance even when the target is only approximately quadratic; whitening or acceptance failure falls back to adaptive HMC.

== Adaptive warmup: basin screening, funnel conditioning, and Fisher preconditioning

When no delegated kernel applies, Layer 1 runs four synchronized expanding-window warmup stages across $C$ chains (IR-verified stage schedule in Appendix A.1). On rough posteriors with multiple raw clusters, warmup-only tempered explorers ($beta = 0.25 -> 1$) help seed chains into the main typical set before adaptation freezes.

=== Warmup basin tournament and e-value screening

Diagonal probe scores like @eq:probe_score work well on axis-aligned Gaussians, but in $d >= 3$ their bias relative to true log mass is unbounded over correlated covariances: a correlated ridge can outscore a heavier spherical basin by any margin. Chains stuck in separate basins can also look well-mixed individually even when one basin holds negligible mass.

Whenever adaptive warmup runs with an uncapped evaluation budget, $d <= 80$, at least two scouted basins (including provisionally pruned traps), and remaining warmup time, Cascade runs a basin tournament before main adaptation and re-checks chains between warmup stages. Exploratory chains start from tempered, dispersed, and scouted positions. To merge chains into a shared basin without letting a transient funnel-neck excursion split a connected component or letting disjoint low-ESS traps merge falsely, Cascade guards the 2-nat barrier check with a two-sample Mann--Whitney level test @mann1947test comparing each candidate chain's log-density trace $x$ against the median-height representative trace $y$ of each existing group. Using the tie-splitting kernel $K(x_i, y_j) = bold(1)_(y_j < x_i) + 1/2 bold(1)_(x_i = y_j)$, Cascade computes $hat(p)(x, y) = (m n)^(-1) sum_(i, j) K(x_i, y_j)$, rejects immediately if $hat(p) in.not (0, 1)$ (strict support overlap), and accepts the merge only when the McDiarmid-form criterion
$ 2 n_"eff" |hat(p)(x, y) - 1/2|^2 <= log(2 / delta_"split"), wide n_"eff" = (n_x n_y) / (n_x + n_y) <= min(n_x, n_y), $ <eq:mw_merge>
holds at $delta_"split" = 0.05$, where $n_x, n_y$ are the effective draw counts of the two traces. Because the harmonic sample size $n_"eff"$ is symmetric and bounded by the slower-mixing trace, a short neck excursion does not trigger a false split, while converged stragglers on shifted shoulders or disjoint traps remain separated.

For a basin $B$ with restricted normalized density $p_B (x) = (bold(1)_B (x) tilde(p)(x)) / Z_B$ and a local full-support reference density $q$, the exact scale-equivariant bridge identity relates $Z_B$ to expectations under $q$ and $p_B$:
$ Z_B = c dot (EE_q [ bold(1)_B r / (r + c) ]) / (EE_(p_B) [ c / (r + c) ]), wide r(x) = (tilde(p)(x)) / (q(x)), quad c > 0. $ <eq:bridge>
Because we do not have an oracle for the basin indicator $bold(1)_B$ on reference draws, dropping $bold(1)_B$ from the numerator only increases the nonnegative integrand, yielding a conservative upper bound on the basin's log mass:
$ log Z_B <= log c + log EE_q [ r / (r + c) ] - log EE_(p_B) [ c / (r + c) ]. $ <eq:bridge_upper>
Cascade estimates relative basin masses from the empirical plug-in ratio and uses @eq:bridge_upper to drop only provably negligible basins. A basin is dropped only when an upper bound on $log Z_B$ lies more than $tau = 15$ nats below a lower bound on the total log mass $log Z$, guaranteeing $Z_B / Z <= e^(-15) approx 3.1 times 10^(-7)$ (checked by an IR-verified integer-millinat predicate). Extending the numeric bracketing horizon of the upper-bound solver to $10^(12)$ nats (40 doublings) resolves deep dead traps to finite upper bounds instead of $+infinity$, preserving antitonicity in the horizon ($B_1 <= B_2 => U(B_2) <= U(B_1)$) and exact Markov soundness. Both bounds come from nonnegative *e-values* (products of per-draw betting factors whose expectation is at most $1$ under any candidate mass), so Markov's inequality bounds false-rejection probability at every sample size without variance estimates or tuned margins:
- *Lower bound on total mass:* Independent draws from $q$ satisfy $EE_q [tilde(p)/q] = Z$, yielding a lower bound on $log Z$ with no assumptions on the MCMC chains.
- *Upper bound on a single basin:* Betting against reference terms and on chain terms uses @eq:bridge_upper so the omitted indicator acts conservatively. Each chain in $B$ is judged individually and the widest bound counts, because pooling unmixed chains across different regions of $B$ can fail arbitrarily. Under idealized independent draws, each test drops a fixed non-negligible basin with probability at most $10^(-3)$.
- *Selected-window prefix trimming:* Before weighing a chain, Cascade repeatedly drops its older half whenever the two halves sit at different log-density levels. Because the retained window depends on the draws, each cut tightens the e-value threshold by a factor of $10$; by a geometric union bound, the total error probability across all possible windows remains within budget.

This procedure has two limitations. First, while the lower bound uses exact independent draws from $q$, the upper bound counts each autocorrelated chain by its estimated effective sample size as if those draws were independent. Simulations support that approximation, though no theorem covers it. Second, no test can weigh a basin that no chain ever entered. If the bounds do not settle a basin within budget, it is retained and production chains are allocated across surviving basins in proportion to their estimated masses.

=== Black-box funnel conditioning

When no white-box funnel transform was installed, Cascade can install one of four frozen, strictly bounded coordinate transports during warmup before fitting the final mass matrix. All dense $O(d^3)$ transport discovery and $O(d^2)$-per-step coordinate maps (`NeckPencil`, per-child local-scale transport, and `SubspaceFunnel`) are capped at $d <= 512$ so high-dimensional models (such as the 3,845-dimensional spatial BYM2 model) bypass quadratic and cubic warmup overhead with zero transport evaluations.

*Affine-invariant Hessian-pencil funnel discovery (`NeckPencil`, $64 < d <= 512$) with neck-mass discrimination.* Rotated multi-driver hierarchical posteriors have the scale-coupled form
$ ell(z) = F(z) - 1/2 sum_(k=1)^K exp(-2 a_k^top z) ||C_k z - d_k||_2^2 + "linear"(z), $ <eq:neck_target>
with driver covectors $a_k in RR^d$, child maps $C_k in RR^(n_k times d)$, and shifts $d_k in RR^(n_k)$. After a gradient-only super-linear growth pre-screen along warmup state differences (growth ratio $>= 20$, with candidate rays evaluated in parallel), Cascade forms the Hessian pencil $H_1^(-1) H_2$ at two points $x_1, x_2 = x_1 + Delta z$. When $-H_1$ is well-conditioned symmetric positive definite ($min_i L_(i i) > 10^(-6) max_i L_(i i)$), factoring $-H_1 = L L^top$ reduces $H_1^(-1) H_2 v = r v$ to the exact symmetric eigenproblem $(L^(-1)(-H_2) L^(-top)) u = r u$ ($v = L^(-top) u$), avoiding general nonsymmetric eigendecomposition. Under any invertible linear map $z = A u$, $(A^top H_1 A)^(-1) (A^top H_2 A) = A^(-1)(H_1^(-1) H_2) A$, so eigenvalues and geometric multiplicities are exactly affine-invariant. Under the isolated quadratic block and collinear-probe hypothesis (where background curvature $nabla^2 F$ is negligible on the child block and probes are aligned with $Delta z$), vectors $e$ in the $m_k$-dimensional child subspace orthogonal to $a_k$ and $P_k (x_2 - x_1)$ cancel rank-1 cross-derivatives identically. This yields an exact repeated eigenvalue $r_k = exp(-2 a_k^top Delta z)$ of geometric multiplicity at least $m_k - 1$ (admitted at cluster size $>= 3$). Second differences along normalized eigenspace vectors give $T = c a_k$ ($c > 0$), and rescaling via the pencil eigenvalue recovers the exact driver covector $a_k = (-log r_k) / (2 T dot Delta z) T$ with any leakage factor $c$ canceled. Under general smooth background curvature $F(z)$, the same procedure performs approximate numerical discovery via finite-tolerance eigenvalue clustering instead of exact algebraic recovery. Stepping along dual directions recovers $(n_k, C_k, d_k)$ for each block, assembles a unimodular lower block-unitriangular complement shear ($det = 1$), and bounds log-scales with a $C^2$ flat-top saturation map $phi_B (t)$ equal to the identity on $|t| <= (3/4) B$ and saturating smoothly via $tanh$ to $|phi_B (t)| < B = 13 log 2$ (ratio cap $2^(26)$).

Hessian curvature alone cannot distinguish a *true hierarchical scale prior* (which includes the log-normalizer $-n_k a_k^top z$ and creates a genuine neck funnel as $a_k^top z -> -infinity$) from a *scale-coupled likelihood block* (which omits the $-n_k a_k^top z$ term and carries exponentially vanishing mass in the neck). Attempting to non-center a likelihood block stretches an empty tail into a pathological geometry. Cascade therefore screens every candidate block with an exact affine-invariant *neck-mass discrimination gate*:

#proposition(title: "Neck-mass discrimination between hierarchical scale priors and likelihood blocks")[
  Consider a rank-$n$ scale-coupled quadratic block ($n >= 1$) with normalizer coefficient $alpha in RR$ and differentiable remainder $g(t)$:
  $ log p(t, x) = -alpha n t - 1/2 e^(-2 t) ||C x - d||_2^2 + g(t), $ <eq:neck_block>
  where $alpha = 1$ represents a hierarchical scale prior and $alpha = 0$ represents a likelihood block.
  (i) Integrating out the $n$-dimensional child fiber $s = C x - d$ yields marginal density $e^((1 - alpha) n t) e^(g(t)) Z_n$ ($Z_n = (2 pi)^(n/2)$); the *fiber scaling factor* $e^((1 - alpha) n t)$ converges to $1$ as $t -> -infinity$ if and only if $alpha = 1$, and vanishes exponentially whenever $alpha < 1$ (while the full marginal multiplies this factor by $e^(g(t)) Z_n$).
  (ii) At any point $x_0$ on the neck $C x_0 = d$ and any dual direction $v_"neck"$ satisfying $a^top v_"neck" = 1$, the quadratic energy has zero directional derivative ($dif / (dif tau) |_(tau = 0) 1/2 e^(-2 a^top (x_0 + tau v_"neck")) ||C(x_0 + tau v_"neck") - d||_2^2 = 0$), so the *normalized neck-mass rate*
  $ kappa / n := 1 + (v_"neck" dot nabla log p(x_0)) / n = (1 - alpha) + (g'(t)) / n $ <eq:neck_rate>
  is invariant under arbitrary invertible affine reparameterizations $z = A u$ and equals $g'(t) \/ n$ for a scale prior ($alpha = 1$) versus $1 + g'(t) \/ n$ for a likelihood block ($alpha = 0$).
  (iii) Whenever $abs(g'(t)) \/ n < 1\/2$, the midpoint $1\/2$ strictly separates priors ($kappa \/ n < 1\/2$) from likelihood blocks ($kappa \/ n > 1\/2$), while the one-sided gate $kappa \/ n < 1\/2$ also admits strongly regularized priors with $g'(t) \/ n <= -1\/2$.
]

#proof[
  Substituting $y = e^(-t) (C x - d)$ on the fiber has Jacobian determinant $e^(n t)$, yielding $e^(-alpha n t) e^(n t) e^(g(t)) Z_n = e^((1 - alpha) n t) e^(g(t)) Z_n$; as $t -> -infinity$, the fiber scaling factor $e^((1 - alpha) n t)$ converges to $1$ iff $(1 - alpha) n = 0$ (i.e., $alpha = 1$) and tends to $0$ iff $alpha < 1$. For (ii), expanding $||C(x_0 + tau v_"neck") - d||_2^2 = tau^2 ||C v_"neck"||_2^2 = O(tau^2)$ shows its derivative at $tau = 0$ vanishes regardless of $C v_"neck"$, leaving $v_"neck" dot nabla log p(x_0) = -alpha n + g'(t)$; substituting into @eq:neck_rate gives $(1 - alpha) + g'(t) \/ n$. Under $z = A u$, pulling back $a' = A^top a$, $v' = A^(-1) v_"neck"$, $C' = C A$, and $x'_0 = A^(-1) x_0$ preserves $a^top v_"neck"$, $C x_0$, and the entire 1D profile $tau |-> log p(x_0 + tau v_"neck")$. Part (iii) is immediate from @eq:neck_rate.
]

To guard against non-separable blocks (such as non-centered intercept likelihoods whose projection onto $C_k x = d_k$ inflates unrelated data residuals), Cascade pairs @eq:neck_rate at projected neck anchors $x_"proj"$ with the unprojected *analytic separability check* (valid when $C_k v_"neck" = 0$):
$ (kappa_"analytic" (z)) / n := 1 + (v_"neck" dot nabla log p(z) - exp(-2 a_k^top z) ||C_k z - d_k||_2^2) / n. $ <eq:neck_sep>
This quantity agrees identically with @eq:neck_rate on any separable block satisfying $C_k v_"neck" = 0$. The gate fails closed whenever the median projected-versus-analytic discrepancy is not strictly below $4.0$, the prior-to-total precision fraction fails $tr(M_b^(-1) P_"prior") / n_k >= 0.01$, or projector residuals fail.

*Per-child local-scale transport (`ChildFunnels`, $d <= 512$).* When many latent children each follow their own local scale drivers (as in rotated shrinkage hierarchies), warmup Hessians differ primarily along the common child eigenvectors. Cascade recovers this shared basis by joint diagonalization. For $p >= 32$, it switches to a parallel Brent--Luk block-tournament BLAS-3 joint diagonalizer with block size 16, exploiting upper-block symmetry in $4 p^3$ flops per sweep with $O(p)$ per-matrix panel scratch. It then fits a floor-plus-exponential log-precision law $phi_j (t) = -1/2 log(exp kappa_j + exp(a_j + b_j^top t))$ per child and admits the transport only when it at least halves held-out scale spread and is worth at least 1 nat of expected Kullback--Leibler reduction.

*Score-subspace conditional-Gaussian transport ($4 <= d <= 256$, subject to evaluation budget).* Exponential-precision hierarchical targets $ell(x) = q_0 (x) + exp(-2 a^top x) q_1 (x) + f(a^top x)$ (including single-driver rotated funnels and unknown-scale linear models) satisfy a rank-3 score signature along any line $x(s) = x_0 + s v$. Second differences along 7 equally spaced points cancel the affine term identically, producing a rank-3 projector $P_i$ containing the hidden driver $a$. Intersecting $m >= 3$ accepted lines recovers $a$ algebraically even if warmup chains never entered the narrow neck; three conditional score slices then build an exact inverse transport with a smooth $tanh$ log-scale bound (ratio cap $2^(26)$).

*Affine-equivariant subspace funnel flattening (`SubspaceFunnel`, $d <= 512$).* For scale--location children $U$ driven by an orthogonal direction $v$ under an unknown affine wrap, positions $x$ and scores $s$ satisfy $exp(-phi)(a^top x + c) + exp(phi)(s^top b) = 0$. Cascade recovers $(v, U)$ by canonical correlation. For $d >= 24$, it forms symmetric Gram matrices $A^top A$ via lower-triangular BLAS-3 SYRK (halving GEMM flops), and for $q >= 32$ it pre-screens Gauss--Newton line-search trials via an eigenvalues-only symmetric solve,
$ ||l + m|| = sqrt(2(1 - sqrt(lambda_"max" (C^top C)))), $
before running full eigendecomposition or back-solves. Cascade then orthogonalizes the frame by Householder QR and fits a bounded scale law $phi(t) = B tanh((a t + c)/B)$ ($B = 26 log 2$) via Huber iteratively reweighted least squares. Deployment is gated on a 3-fold chronological split of warmup chains: the first half fits, the third quarter selects children, and the final quarter accepts the *deployed bounded transform* only if it cuts central scale spread at least twofold.

=== Fisher and block-structured preconditioning

Standard Stan warmup estimates a mass matrix from position covariance alone, ignoring the gradients already computed at every leapfrog step. Following Seyboldt, Carlson, and Carpenter @seyboldt2026fisher, Cascade minimizes the Fisher divergence to a standard normal using both regularized position covariance $C_q succ 0$ and gradient covariance $C_g succ 0$ over $N_"pool"$ pooled warmup draws, selecting among four structural operators (dimension and sample-size gates in @tab:defaults):
- *Diagonal fallback:* Used when diagonal mode is requested, $d < 2$, sample size is too small, or factorization fails.
- *Regularized dense Fisher SPD:* Active at moderate dimension and sufficient sample size, with
  $ M^(-1) = C_q^(1/2) (C_q^(1/2) C_g C_q^(1/2))^(-1/2) C_q^(1/2). $ <eq:dense_fisher>
- *Plate-shared block metric:* When $d > 100$ and the program graph exposes uniform exchangeable plates of size $K$, Cascade pools across plate replicates to fit a shared block Fisher metric $I_K times.o B$ with $O(K b^2)$ storage.
- *Block-diagonal-plus-low-rank metric:* Used at higher dimensions whenever dense Fisher and plate-shared metrics do not apply:
  $ M^(-1) = S^(1/2) L_"blk" [I_d + U diag(lambda - 1) U^top] L_"blk"^top S^(1/2), $ <eq:bdlr>
  where $S$ is positive diagonal, $L_"blk"$ is an invertible block-triangular correlation factor, $U in RR^(d times r)$ has coherence-filtered orthonormal columns within an IR-verified rank budget, and $lambda in RR_(> 0)^r$ solves the subspace matrix geometric-mean Riccati equation.

#proposition(title: "Positive definiteness and kinetic whitening of the block-congruence metric")[
  Let $G in RR^(d times d)$ be invertible, $U in RR^(d times r)$ have orthonormal columns ($U^top U = I_r$), and $lambda in RR_(> 0)^r$. Define $A = I_d + U diag(lambda - 1) U^top$. Then $A$ and $M^(-1) = G A G^top$ are symmetric positive definite, and at momentum $p = G^(-top) A^(-1/2) z$ the kinetic energy satisfies
  $ 1/2 p^top M^(-1) p = 1/2 ||z||_2^2. $ <eq:bdlr_kinetic>
  Setting $G = S^(1/2) L_"blk"$ with positive diagonal $S$ and invertible $L_"blk"$ yields @eq:bdlr.
]

#proof[
  Write any nonzero $v in RR^d$ as $v = U w + v_perp$ with $U^top v_perp = 0$. Then $v^top A v = ||v_perp||_2^2 + sum_(j=1)^r lambda_j w_j^2 > 0$, so $A succ 0$. Invertibility of $G$ gives $G^top x != 0$ for every $x != 0$, hence $x^top G A G^top x > 0$. Substituting $p = G^(-top) A^(-1/2) z$ gives $p^top G A G^top p = z^top A^(-1/2) A A^(-1/2) z = ||z||_2^2$.
]

When a coordinate symmetry group $G$ is active, Cascade applies Reynolds averaging @eq:reynolds to the fitted inverse mass matrix so kinetic energy and preconditioned curvature stay invariant across copies.

== Bounded soft-randomized WALNUTS and smooth fast paths

Even after structural simplification and global preconditioning, some posteriors retain localized pockets of high curvature. Standard NUTS must shrink its single global step size $h$ to survive the tightest region, slowing movement everywhere else. Following WALNUTS @bourabee2026walnuts, Cascade selects dyadic local substep levels $k in {0, dots, K}$ ($2^k$ leapfrog substeps of size $h / 2^k$) inside each macro-step, capping $K$ via an IR-verified predicate (at most 5 under late divergences, 4 under uneven depth, and 3 otherwise).

Cascade replaces a hard energy-error cutoff with a smooth level-acceptance probability
$ a_j (x) = [1 + ((e_j (x)) / delta)^6]^(-1), quad c_j (x) = 1 - a_j (x), $ <eq:soft_walnuts>
for energy error $e_j (x) in RR$ and frozen positive tolerance $delta > 0$. Testing $k = 0, 1, dots, K$ sequentially until acceptance (or reaching $K$) defines the capped soft level law
$ p_k (x) = ( product_(j < k) (1 - a_j (x)) ) a_k (x) quad (k < K), wide p_K (x) = product_(j < K) (1 - a_j (x)). $ <eq:level_prob>

#theorem(title: "Continuous-state invariance of a labelled Metropolis kernel using the soft level law")[
  Let $(Omega, cal(F), mu)$ be a measurable space with reference measure $mu$, let $H : Omega -> RR$ be measurable with $H compose R = H$ under momentum flip $R(z, p) = (z, -p)$, and let $R$ and each integrator map $Phi_k$ ($k <= K$) be measurable and $mu$-preserving. Assume $T_k = R compose Phi_k$ is involutive ($T_k compose T_k = "id"$) for every $k <= K$, and let $e_j : Omega -> RR$ yield measurable level probabilities $p_k$ via @eq:soft_walnuts and @eq:level_prob with $delta > 0$. Define the transition kernel $P$ on nonnegative measurable extended-real functions $g$ by
  $ (P g)(x) = sum_(k=0)^K p_k (x) [ alpha_k (x) g(T_k (x)) + (1 - alpha_k (x)) g(x) ], $ <eq:soft_kernel>
  with acceptance probability
  $ alpha_k (x) = cases(min {1, exp(H(x) - H(T_k x)) dot (p_k (T_k x)) / (p_k (x))} & "if" p_k (x) > 0 "and" p_k (T_k x) > 0, 0 & "otherwise".) $ <eq:soft_accept>
  Let $nu(dif x) = exp(-H(x)) mu(dif x)$ be the unnormalized Boltzmann measure. Then:
  (i) $sum_(k=0)^K p_k (x) = 1$ for every $x in Omega$;
  (ii) for every $k <= K$, the accepted labelled flux is symmetric under $x |-> T_k (x)$, and $P$ leaves $nu$ invariant:
  $ integral_Omega (P g)(x) nu(dif x) = integral_Omega g(x) nu(dif x) $ <eq:boltzmann_inv>
  for every nonnegative measurable extended-real $g$;
  (iii) $e_0 (x) = 0$ implies $p_0 (x) = 1$ and $p_k (x) = 0$ for all $k > 0$; and
  (iv) for $k < K$, whenever $p_k (x) > 0$, $p_k (T_k x) > 0$, and $a_k (x) = a_k (T_k x)$, $(p_k (T_k x)) / (p_k (x)) = exp(sum_(j < k) [log c_j (T_k x) - log c_j (x)])$.
]

#proof[
  Set $P_0 (x) = 1$, $P_k (x) = product_(j < k) (1 - a_j (x))$ for $1 <= k <= K$, and $P_(K+1)(x) = 0$. Then $p_k (x) = P_k (x) - P_(k+1)(x)$ for every $k <= K$, telescoping to $sum_(k=0)^K p_k (x) = 1$. On the positive support, $f_k (x) = exp(-H(x)) p_k (x) alpha_k (x) = min {exp(-H(x)) p_k (x), exp(-H(T_k x)) p_k (T_k x)}$ satisfies $f_k (T_k x) = f_k (x)$ by involutivity of $T_k$; outside it, $f_k (x) = 0 = f_k (T_k x)$. Because $T_k$ preserves $mu$, change of variables gives $integral f_k (x) g(T_k x) mu(dif x) = integral f_k (x) g(x) mu(dif x)$. Summing over $k$ and adding the stay term proves @eq:boltzmann_inv. Parts (iii) and (iv) follow directly from @eq:soft_walnuts and @eq:level_prob.
]

The production sampler embeds @eq:level_prob inside a recursive multinomial NUTS orbit following Bou-Rabee et al. @bourabee2026walnuts (§§3--4; full specification in Appendix B). In exact real arithmetic when every dyadic trial along the orbit is finite, time-reversibility gives $e_k (z', -p') = e_k (z, p)$. By Theorem 2(iv), each edge log-ratio for $k < K$ equals $log [(p_k (T_k x)) / (p_k (x))] = sum_(j < k) [log c_j (T_k x) - log c_j (x)]$. At the capped level $k = K$, $p_K (x) = product_(j < K) c_j (x)$ omits the terminal factor $a_K$ directly, giving the same sum over $j < K$ and telescoping into the exact orbit Radon--Nikodym ratio under rerooting. Two implementation realities sit outside that idealized derivation: skipping an asymmetric nonfinite coarser trial at $j < k$ breaks forward/reverse support symmetry, and IEEE-754 rounding breaks exact involution of $T_k = R compose Phi_k$.

Three runtime mechanisms avoid paying micro-stepping overhead on smooth targets.

*Stage-3 WALNUTS escalation.* An IR-verified predicate turns WALNUTS on in Stage 3 when post-midpoint warmup divergences reach at least 3 or a 1% rate. It can also activate for high-dimensional stiffness without meeting the divergence threshold, pairing dual averaging on $h$ with energy-error targeting on $delta$.

*Evidence-gated smooth fast paths.* Two IR-verified gates end warmup early once metric stability, step-size alignment, energy tails, log-density $hat(R)$, and zero late divergences all pass simultaneously, and disable WALNUTS micro-stepping in production whenever warmup shows smooth geometry with even tree depths.

*Cached subtree velocities, lock-free parallelism, and strict serial parity.* NUTS subtree merges cache endpoint velocities $M^(-1) p$ for the generalized no-U-turn check instead of recomputing matrix--vector products, and parallel chain workers evaluate through lock-free thread-local scratch state. When configured for single-threaded execution, Cascade enforces strict serial execution across both warmup linear algebra and chain transitions (disabling internal worker-pool parallelism), guaranteeing deterministic single-thread parity.

#algorithm(title: "Layer-1 Black-Box Adaptive Inference")[
  *Input:* Target oracle $(ell, nabla ell)$ on $RR^d$, chains $C$, draws per chain $N_"draw"$, budget $B_"max"$, root seed $s$.
  *Output:* Production draws $[C][N'][d]$ ($N' <= N_"draw"$) or abstention if $N' < 2$.
  + *Scouting and coordinate symmetry:* Run parallel L-BFGS scouts with barrier checks, annular-ridge restarts, plane-peak promotion, transverse-score discovery, and probe scoring @eq:probe_score. When the budget is uncapped and the Hessian is not constant, search for signed-permutation symmetries and fold equivalent basins into one representative.
  + *Delegated routing:*
    - If up to 8 surviving basins (without pruned-trap clutter) pass Student-$t$ radial probes @eq:radial_score, far-field gradient residuals, and the 96-draw held-out pilot, run the frozen Student-$t$ IMH kernel (unfolding symmetry copies directly into the proposal) with fixed-stride RWMH rescue.
    - Else if separated comparable-mass basins survive ($d <= 96$, no pruned-trap clutter), hand off directly to the tempered multi-chart bridge with adaptive DEO ladder and conservative-$nu$ Student-$t$ IMH moves.
    - Else if unimodal ($1 <= d <= 1024$, subject to budget) and the 37-eval Hessian screen passes, run the split-harmonic Gaussian kernel (falling back to adaptive HMC on whitening or acceptance failure).
  + *Adaptive warmup:* When the budget is uncapped, $d <= 80$, at least two scouted basins (including provisionally pruned traps) exist, and warmup time remains, run the basin tournament with two-sample Mann--Whitney basin grouping @eq:mw_merge, trim climbing prefixes with geometric level tightening, and drop only basins proved negligible via extended-horizon @eq:bridge_upper ($> 15$ nats below total mass). Advance $C$ chains across the four IR-scheduled warmup stages (skipping single-copy alignment when symmetry is connected). When eligible, install bounded black-box funnel transports (capped at $d <= 512$: `NeckPencil` on $64 < d <= 512$ with one-sided $kappa/n < 1/2$ neck-mass discrimination @eq:neck_rate and @eq:neck_sep, `ChildFunnels` via parallel block-tournament joint diagonalization, score-subspace on $4 <= d <= 256$ subject to budget, or affine-equivariant `SubspaceFunnel`). Fit dense Fisher @eq:dense_fisher, plate-shared, or block-low-rank @eq:bdlr metrics (applying Reynolds averaging @eq:reynolds under symmetry), escalate to Stage-3 WALNUTS when divergences or high-dimensional stiffness warrant, and apply IR-verified smooth fast paths when eligible.
  + *Freeze, sample, and unfold:* Freeze all adaptation parameters, run $C$ parallel production chains with cached subtree velocities, spread draws uniformly across any verified symmetry group $G$ when applicable (auditing up to 256 draws), lift and map back to $RR^D$, or abstain if $N' < 2$.
]

= Output Contracts and Verification Boundaries

== Output contract separation

Variance-reduction methods such as randomized quasi-Monte Carlo and antithetic pairs can dramatically reduce expectation error, but their draws are negatively correlated and violate the assumptions behind standard posterior diagnostics and downstream uncertainty propagation. Cascade therefore separates posterior sampling from numerical integration through an IR-verified runtime gate with two contracts.

*Sample-batch contract (default).* Returns MCMC chains or exact conditional-Gaussian lifts and forbids digital-shift RQMC sequences and antithetic pairs from entering the batch.

*Integral-estimation contract (opt-in).* Supports two complementary frozen estimators. For coordinate moments and fast evidence screening without posterior chains, Cascade builds a two-round defensive mixture proposal $q$ combining a regularized pilot Gaussian with a heavy-tailed $t_3$ component (scale multiplier 2.5 and validation-selected weight $alpha in {0.02, 0.05, 0.12}$ bounded away from zero) @owen2000safe. It evaluates $R_0 = 8$ independent XOR digital-shift Sobol nets @joe2008sobol @dick2010digital with antithetic reflection, returning coordinate first and second moments, $log(R_0^(-1) sum_r hat(Z)_r)$, replicate-level Monte Carlo standard errors (delta method for $log hat(Z)$), descriptive Kish ESS, descriptive pooled PSIS $hat(k)$ @vehtari2024psis, and a normalization flag trusting target metadata.

When posterior chains are available, Cascade computes log-evidence via *cross-fitted two-fold Meng--Wong optimal bridge sampling* @bennett1976efficient @meng1996simulating @wong2020properties. Each chain is split into disjoint time halves $H_0, H_1$. For each fold $f in {0, 1}$, a defensive proposal $q_f$ (defensive weight $0.10$, upgrading to a two-component Student-$t_5$ neck-plus-mouth mixture on funnels or multimodal targets) is fitted strictly on $H_f$ and evaluated on held-out posterior draws $H_(1-f)$ against $R = 16$ independent digital-shift RQMC replicates from $q_f$. Solving the strictly antitone log-space Meng--Wong fixed point (with bracketed bisection fallback) for $c_0, c_1$ uses the bounded scores $f_1 (l; c) = (s_1 e^(l - c) + s_2)^(-1) in (0, 1/s_2]$ and $f_2 (l; c) = e^(l - c) f_1 (l; c) in [0, 1/s_1)$. Averaging gives $hat(log Z) = 1/2 (c_0 + c_1)$ without requiring finite second moments of $p / q_f$. Following Frühwirth-Schnatter @fruhwirth2004estimating, relative residuals are normalized in log space via $"expm1"(log a - log mu)$ before squaring so variance estimates survive $mu = 10^(-200)$ without underflow. Combining fold variances $v_(1,"ess")^((f)) = Var("rel"_a) / "ESS"_"bulk"$ and $v_(2,"rqmc")^((f)) = Var("rel"_b) / R$ via
$ v_(1,"pool") = 1/2 (v_(1,"ess")^((0)) + v_(1,"ess")^((1))), wide v_(2,"pool") = 1/4 (v_(2,"rqmc")^((0)) + v_(2,"rqmc")^((1))), $ <eq:crossfit_se>
and reporting $"MCSE"(hat(log Z)) = sqrt(max(max(v_(1,"pool"), v_(1,"chains")) + v_(2,"pool"), 1/4 (c_0 - c_1)^2))$ guards against arbitrary cross-fold autocorrelation via the correlation-safe inequality $Var((X_0 + X_1)/2) <= 1/2 (Var(X_0) + Var(X_1))$. In a companion study @scholz2026bridge, we analyze the minimax optimality of bridge sampling and its reversible-chain spectral-gap penalty once a reference $q$ is fixed after sample splitting; Cascade pairs that known-reference theory with the two-fold cross-fitting and correlation-safe variance combination above.

#proposition(title: "Two-point antithetic separation and finite-grid XOR digital-shift unbiasedness")[
  (i) On the uniform two-point distribution, a paired antithetic sample $(X, 1 - X)$ of size 2 has exact total variation distance $"TV" = 1/2$ from an i.i.d. pair $(X_1, X_2)$ of size 2.
  (ii) For any nonempty $N$-point set ${u_1, dots, u_N}$ on a uniform $k$-bit binary grid ${0, 1}^k$, XORing each point with a uniform random shift $s ~ "Unif"({0, 1}^k)$ yields a uniform marginal at each point, so $N^(-1) sum_(i=1)^N f(u_i xor s)$ is unbiased for the grid average of $f$ without assuming independence across points.
]

#proof[
  For (i), $(X, 1 - X)$ puts mass $1/2$ on $(0, 1)$ and $(1, 0)$ and $0$ on $(0, 0), (1, 1)$, whereas $(X_1, X_2)$ puts $1/4$ on each outcome, giving $"TV" = 1/2 (1/4 + 1/4 + 1/4 + 1/4) = 1/2$. For (ii), $s |-> u_i xor s$ is a bijection on ${0, 1}^k$ for every $u_i$, so each $u_i xor s$ is uniform on ${0, 1}^k$; linearity of expectation gives unbiasedness.
]

Four caveats apply to the integral-estimation contract. Mapping 32-bit unsigned words to unit-interval midpoints introduces deterministic quadrature discretization error. Neither self-normalized moment ratios, nor $log hat(Z)$, nor the nonlinear cross-fitted Meng--Wong bridge root inherit finite-sample unbiasedness from Proposition 6(ii). Finite second-moment conditions $integral (p^2 h^2 \/ q) dif z < infinity$ and $integral (p^2 \/ q) dif z < infinity$ are sufficient (not universally necessary) for finite i.i.d. ratio variance, and a $t_3$ defensive component does not dominate heavier tails such as Cauchy. Finally, replicate MCSE measures variability across shifts or folds conditional on fitted proposals and ignores missed modes.

== Mechanized verification and trust boundaries

Paper proofs and production code easily drift apart. Cascade pairs mechanized Lean 4 proofs of its mathematical claims with compiled compiler-IR verification of its discrete control predicates (@tab:verif).

*Mechanized Lean 4 specifications.* Companion Lean 4.37.0 specifications in the lockstep `pudding v0.9.0` proof release verify Cascade's adaptive sampling invariants: soft-randomized WALNUTS, Fisher/plate/BDLR preconditioning, affine peeling and non-centering, Schur and Takahashi selected-inverse log-determinant traces, pre-hoisted Stage-0 Gaussian fast paths, `NeckPencil` generalized eigenproblems and 14 neck-mass discrimination theorems, cross-fitted bridge bounds and frozen IMH thinning invariance, two-sample Mann--Whitney bounded-difference identities, extended-horizon basin bounds, chunked-lease budget safety, coordinate symmetry, and output contracts. They also verify the exact constrained-frame compiler rewrites: eight measure-preserving rewrites, centered `OrderedSoftplus` and dependent triangular bijectors, and Herbie-guided floating-point kernel equivalences, totaling 592 audited `NumenomicsPPL` compiler declarations alongside the sampler specifications. Across the full companion proof archive, 4,532 audited Lean 4.37.0 declarations span five `*Audit.lean` manifests (`Cascade` 3,058, `Foundations` 690, `Sbi` 131 + 61, `NumenomicsPPL` 592), joined by 115 Lean 4.24.0 `overlap/` declarations for *4,647 combined audited declarations* with zero `sorry` and strictly standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`). Thirty-one comparator specifications pin 755 theorems across namespaces (`Cascade` 610 theorems / 24 specs, `NumenomicsPPL` 88 / 4, `Sbi` 57 / 3, with zero `"local"` pins), and the proof artifacts are independently replayed across all six verification kernels (`Lean default`, `Lean paranoid`, `lean4lean`, `nanoda`, `con-leche`, and `con-ron`) in isolated `bwrap` sandboxes (18/18 green). Proofs cover exact real, measure-theoretic, finite-type, and bit-vector objects under their stated hypotheses. They do not bound IEEE-754 rounding, foreign-function calls, or unverified caller glue, and deterministic bounded-difference proofs for Mann--Whitney grouping do not formalize probabilistic McDiarmid or estimated-ESS calibration.

*Compiled compiler-IR verification, differential fuzzing, and undefined-behavior checks.* All discrete scheduling, indexing, bitmask, audit-gating, basin-exclusion, symmetry-selection, and heavy-tail admission predicates live in a shared zero-dependency discrete kernel module called directly by Layer 1 and Layer 2. Twenty-four compiler-IR verification units cover every function of that kernel, and twenty-nine seeded mutation controls (mutating both executable code and formal specifications @jain2020mcoq) are rejected as logical proof failures (29/29 killed) rather than resource timeouts. Nineteen kernel tests executed under an undefined-behavior interpreter @miri2025 @jung2020stacked detect no undefined behavior on those tested executions. A differential AST-to-IR fuzzer validates compiled primal log-densities against a reference interpreter while checking reverse-mode gradients and forward-over-reverse HVPs via finite differences with eligibility and smoothness filters. Finally, a 23-value IEEE-754 floating-point edge matrix checks subnormals, extremal finite scales, zeros, infinities, and `NaN`.

#figure(
  placement: top,
  {
    set text(size: 7.4pt)
    set par(justify: false, leading: 0.50em)
    set table(stroke: none, inset: (x: 3.0pt, y: 2.5pt))
    table(
      columns: (1.15fr, 0.85fr, 1.00fr, 3.00fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Verification Domain*], [*Tool & Scope*], [*Verified Scope*], [*Checked Properties (and Exclusions)*]),
      table.hline(stroke: 0.5pt),
      [Adaptive HMC, WALNUTS, split-harmonic & Fisher / plate metrics], [Lean 4 (exact $RR$, measures, finite types)], [4 core specs + reversibility module], [Soft-level labelled Metropolis Boltzmann invariance, partial-orbit WALNUTS--NUTS bridge, position-only leapfrog reversibility, split-harmonic reversibility, Fisher diagonal and subspace geometric-mean Riccati identity, plate-shared and block-congruence SPD/whitening, smooth-exit and smooth-disable equivalences (excludes IEEE-754 and asymmetric nonfinite trials)],
      [Structural IR, sparse Takahashi Schur, Stage-0 fast paths & `NeckPencil`], [Lean 4 (exact $RR$, measures, bit vectors)], [Core structural specs + Takahashi, Stage-0 (18 thms) & NeckPencil (+14 neck-mass thms)], [Affine peeling plus non-centering bijection and log-det, Horseshoe cancellation, Schur quadratic completion, Takahashi selected-inverse recurrence and support-restricted Jacobi log-det gradient, Woodbury and Stage-0 spectral/arrowhead/diagonal-trace fast paths, `NeckPencil` affine similarity, $(m-1)$ multiplicity (under isolated quadratic block / collinear-probe hypotheses), fiber scaling factor $e^((1-alpha) n t) -> 1$ iff $alpha = 1$, and affine-invariant $kappa/n$ separation (excludes graph extractor and floating-point solves)],
      [Basin evidence, Mann--Whitney grouping, budget leases & symmetry], [Lean 4 (exact $RR$, measures, groups)], [Core basin/symmetry specs + Mann--Whitney & lease/horizon (23 thms)], [Unbounded diagonal-score bias in $d >= 3$, bridge scale invariance and extended-horizon upper bound antitonicity, e-value bounds, geometric union bound for prefix trimming, two-sample Mann--Whitney symmetry/bounded differences, chunked-lease budget safety, zero-solve affine densities, equivariant symmetry search, uniform orbit spreading iff-theorem, Reynolds-averaged $G$-invariant SPD metric (excludes ESS approximation and McDiarmid calibration)],
      [Delegated kernels, cross-fitted bridge, IMH thinning & compiled audits], [Lean 4 (exact $RR$, measures)], [Core bridge/heavy-tail specs + cross-fit bridge & IMH thinning], [Rank-3 score-line signature, Johnson--Geyer $C^2$ radial map, compiled-density TV/KL/Hellinger and Richardson arbitration bounds, Student-$t$ two-radius recovery and IMH minorization, Meng--Wong pointwise identity and strict antitonicity, correlation-safe cross-fit variance bound, $k$-step Markov invariance and geometric-decay thinned IAT bounds (excludes finite-sample bridge unbiasedness and non-geometric chains)],
      [Exact compiler rewrites, `OrderedSoftplus` & FP64 kernel stability], [Lean 4 (exact $RR$, measures)], [8 certified `SoundRewrite` passes; 592 `NumenomicsPPL` decls (88 pinned / 4 specs)], [Exact unnormalized measure recovery ($nu."bind" K = mu$) for FP stabilization, HMM forward DP and deletion LOO, 1D/MV centered and non-centered `LogQuad` and multi-observation masked elimination, automatic non-centering; `OrderedSoftplus` unimodular Jacobian and curvature $<= 1/4$; Herbie-guided FP64 kernel value and derivative equivalences (excludes machine rounding)],
      [Output contracts, RQMC & discrete control predicates], [Lean 4 & compiler-IR proof checker + UB interpreter], [31 comparator specs / 755 pinned thms; 6-kernel replay (18/18); 24 MIR units; 29/29 mutants; 19 UB tests], [Antithetic $"TV" = 1/2$, XOR digital-shift unbiasedness, split-reference cross-risk unbiasedness; independent 6-kernel replay (`Lean default`, `Lean paranoid`, `lean4lean`, `nanoda`, `con-leche`, `con-ron`) in `bwrap` sandboxes; warmup stages, halving caps, low-rank budget, basin exclusion, divergence escalation, smooth fast-path gates, Schur/CPR admission, compiled-density release and budget gates, uniform symmetry index, heavy-tail admission, output-contract gate, 1-round Philox, SoA indexing (excludes caller rules and floating-point numerics)],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Mechanized verification inventory and trust boundaries (lockstep `pudding v0.9.0`). All audited Lean declarations (4,532 Lean 4.37.0 across five `*Audit.lean` manifests---`Cascade` 3,058, `Foundations` 690, `Sbi` 131 + 61, `NumenomicsPPL` 592---plus 115 Lean 4.24.0 `overlap/` declarations = 4,647 combined) depend strictly on standard axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorry`, with 31 comparator specs / 755 pinned theorems (`Cascade` 610/24, `NumenomicsPPL` 88/4, `Sbi` 57/3, zero `"local"` pins) replayed independently across six kernels (18/18 green). Twenty-four compiler-IR proof units cover every discrete kernel predicate (29/29 killed mutation controls, 19 kernel Miri undefined-behavior tests). Counts summarize checked scope rather than end-to-end floating-point sampler certification.],
) <tab:verif>

= Related Work

== Adaptive HMC, Fisher preconditioning, and local step sizes

Dynamic-trajectory HMC via NUTS @hoffman2014nuts @betancourt2017conceptual, as implemented in Stan @carpenter2017stan, adapts a global step size by dual averaging and fits a diagonal or dense mass matrix from warmup position variances. Seyboldt, Carlson, and Carpenter @seyboldt2026fisher showed that minimizing the Fisher divergence between the preconditioned posterior and a standard normal uses both draws and gradients, obtaining closed-form diagonal, dense, and diagonal-plus-low-rank estimators implemented in nutpie @seyboldt2025nutpie. Cascade builds directly on that Fisher geometric-mean estimator and extends it with coherence-gated subspace updates, exchangeable plate-shared block metrics, block-diagonal-plus-low-rank operators, and Reynolds averaging under discovered symmetries.

When curvature varies steeply across the typical set, as in Neal's funnel @neal2003slice @betancourt2015hamiltonian, any global step size trades divergences in narrow necks against slow movement in wide regions. Riemannian Manifold HMC @girolami2011rmhmc adapts the metric locally at the cost of higher-order derivatives and implicit integrators. Bou-Rabee, Carpenter, Kleppe, and Liu @bourabee2026walnuts introduced WALNUTS, choosing dyadic local step sizes along each orbit while preserving reversibility via level-selection weights (implemented in C++ in walnutpie @walnutpie2026). Other adaptive HMC and Langevin samplers target accelerator parallelism or non-reversible dynamics, including ChEES-HMC @hoffman2021chees, MEADS @hoffman2022meads, MALT @rioudurand2023malt, MCLMC @robnik2024mclmc, and MAMS @robnik2025mams, across JAX libraries such as NumPyro @phan2019numpyro and BlackJAX @cabezas2024blackjax. Quasi-Newton variational methods such as Pathfinder @zhang2022pathfinder offer fast Gaussian approximations and serve as standalone baselines. Cascade focuses on CPU inference: Layer 2 removes algebraic funnels first, Layer 1 flattens affine-obscured funnels during warmup, and bounded soft-randomized WALNUTS handles residual curvature changes.

== Automated reparameterization and conditional-Gaussian marginalization

Centered and non-centered parameterizations mix well in complementary data regimes @papaspiliopoulos2007general @yu2011center, and heavy-tailed shrinkage priors such as the Regularized Horseshoe @piironen2017sparsity create multi-level scale couplings that stall centered HMC. Black-box conditioning methods learn monotone transport maps @parno2018transport or neural normalizing flows (NeuTra @hoffman2019neutra) from pilot draws, paying variational fitting costs that can still under-cover sharp necks. White-box methods inspect the program directly: VIP @gorinova2020automatic tunes a continuous partial-centering family by variational inference, and Baudart et al. @baudart2021compiling showed that the Stan compiler's MIR supports compilation across backends. Cascade lowers Stan MIR into a front-end-agnostic dependency graph to build exact non-centering bijections with analytical VJP pullbacks and no variational loop.

For latent Gaussian models, INLA @rue2009inla @rue2005gaussian and TMB @kristensen2016tmb pair sparse precision matrices with Laplace approximations, and Margossian et al. @margossian2020hamiltonian embedded adjoint-differentiated Laplace approximations inside Stan's HMC. Closest to our marginalization pass are automatic marginalization systems for MCMC: Lai, Burroni, Guan, and Sheldon @lai2023marginalized extract graphical structure to marginalize discrete and conjugate Gaussian variables inside HMC, and Lai, Domke, and Sheldon @lai2024mixed derive $O(N)$ marginalized HMC for linear mixed-effects models in NumPyro. Both operate inside generative probabilistic programming languages with direct symbolic factor access and forward-pass autodiff. Cascade instead lifts compiled imperative programs or native factor graphs into a unified structural IR, exposing either a first-order oracle (BridgeStan @roualdes2023bridgestan) or an audited native compiled density with exact forward-over-reverse HVPs. On that IR, it combines distance-2 CPR coloring @curtis1974estimation @powell1979estimation @gebremedhin2005what, setup gradient secants, grouped symbolic diagonal precision tapes @griewank2008evaluating, sparse AMD simplicial Cholesky @amestoy1996approximate @davis2006direct with Takahashi selected-inverse log-determinant gradients @takahashi1973formation, Woodbury regression collapse, pre-hoisted Gaussian fast paths, and exact conditional Gaussian lifting.

== Multimodal exploration, symmetries, variance reduction, and verification

Gradient-based chains cross high energy barriers slowly @yao2022stacking. Sequential Monte Carlo (SMC) samplers @delmoral2006smc @chopin2020smc, non-reversible parallel tempering (NRPT) with deterministic even-odd swaps @syed2022nrpt @surjanovic2022varpt, tail-lightening variable transforms @johnson2012variable, and adaptive multimodal MCMC @pompe2020multimodal address multimodality and heavy tails, while defensive mixture proposals bound importance weight ratios under tail domination @owen2000safe and Mengersen--Tweedie geometric ergodicity governs IMH tail persistence @mengersen1996rates. Cascade separates exact signed-permutation symmetries from genuine asymmetric multimodality, folds copies before sampling, groups warmup chains with a two-sample Mann--Whitney test @mann1947test, and weighs genuinely distinct basins by bridge sampling @bennett1976efficient @meng1996simulating @fruhwirth2004estimating and e-value bounds.

For posterior expectations and normalizing constants, RQMC with scrambled or digitally shifted Sobol nets @owen1995randomly @owen1997scrambled @joe2008sobol @dick2010digital @owen2017rhalton, Sequential Quasi-Monte Carlo @gerber2015sqmc, antithetic coupling @craiu2005antithetic, zero-variance Stein control variates @mira2013zv @oates2017control, and sample-split bridge sampling @wong2020properties @scholz2026bridge can cut variance sharply, motivating Cascade's explicit output-contract boundary and cross-fitted bridge estimator.

On the verification side, interactive theorem proving in Lean 4 @demoura2021lean4 with Mathlib @mathlib2020lean and Coq's MathComp-Analysis @affeldt2023measure, alongside ProbCompCert @tassarotti2023verified, MLCert @bagnall2019certifying, and Herbie floating-point improvement @panchekha2015herbie, demonstrated mechanized reasoning for probabilistic compilation, generalization bounds, and numerical accuracy. Cascade follows translation-validation and verify-the-checker principles @pnueli1998translation @necula2000translation, checking discrete control predicates directly on compiler IR (complementing Aeneas @ho2022aeneas, Verus @lattuada2023verus, and Kani @vanhattum2022verifying) with mutation controls @jain2020mcoq and undefined-behavior testing @miri2025 @jung2020stacked. Our empirical protocol builds on split-reference risk estimation @scholz2026splitref, rank-normalized split-$hat(R)$ and bulk/tail ESS @vehtari2021rank, PosteriorDB @magnusson2025posteriordb, large-scale diagnostic and benchmark studies @modrak2025sbc @sountsov2024modern @blessing2024beyond, nested $hat(R)$ @margossian2025nested, and earlier Bayesian workflow studies @scholz2025prediction @scholz2023misspecification.

= Empirical Evaluation

== Experimental protocol, thermal audit, and suite design

We evaluate Cascade `v0.9.0` (single-commit fat-LTO release build) in white-box, black-box, and zero-C++ native `.num` modes through a metered multi-engine benchmark harness designed under an *experienced-practitioner fairness protocol* @scholz2026splitref. The complete benchmark spans *52 models and 1,860 cells* across four-threaded CPU execution (`cpu-4`, four random seeds per model, 600 s per-cell peer timeout):
+ *32-model Stan/BNN public suite (1,408 planned cells across 7 splits):* Twenty-three development-accessible models---core synthetic targets (5), classical applied hierarchies (3), compute-bound textbook models (7) @gelman2020workflow @mcelreath2020rethinking @gelman2020ros, PosteriorDB models (6) @magnusson2025posteriordb, and Bayesian neural networks (2)---plus a *nine-model canary and holdout split* kept strictly outside algorithm tuning: two PosteriorDB holdout models (Lotka--Volterra ODE and non-centered varying-intercept/slope Radon) and seven unsalted *orthogonal* model families (hierarchical logistic GLM, latent AR(1) stochastic volatility, zero-inflated negative binomial counts, R2D2M2 simplex-allocated multilevel regression, marker-identified heteroscedastic structural equation model, dual-LKJ multivariate regression, and hierarchical multinomial logit). On the locked benchmark host, `stanli` was unavailable across all 128 planned cells (`unavailable`), leaving *ten active metered engines* (1,280 active runs: white-box Cascade, black-box Cascade, diagonal CmdStan, dense CmdStan, `nutpie`, low-rank `nutpie`, NumPyro, BlackJAX NUTS, `walnutpie`, and BlackJAX SMC).
+ *13-model Cross-PPL community split (`v09_pymc_jax`, 312 cells):* Thirteen idiomatic models authored directly across native `.num` Cascade, PyMC (via `pymc_nutpie` and `pymc_nutpie_low_rank`), NumPyro, BlackJAX NUTS, and BlackJAX SMC (6 engines $times$ 4 seeds = 312 cells), spanning Gaussian-process approximations (Births HSGP), missing-data Brownian motion, coal-mining changepoints, Efron--Morris baseball, German credit probit and sparse logistic regression, Lorenz SDE bridging, marketing-mix modeling, semi-supervised HMMs, Six Nations rugby, 501D 2PL item-response theory, 102D spatial log-Gaussian Cox processes, and UCB admissions GLMM.
+ *Off-repo 7-model private holdout cohort (140 cells, aggregate only):* Seven unseen models evaluated outside the public repository under identical protocol and reported strictly in aggregate (zero private model identifiers).

Six controls govern every comparison.

*Flat-clock thermal audit and zero-missing provenance.* All 1,720 public cells across the eight public splits ran sequentially in isolated, uncontended four-thread batches on a dedicated AMD Ryzen 5 PRO 5650U Linux host locked flat at 2,270 MHz (`boost=0`, `governor=performance`, 4 threads per cell). Across all eight public splits, the collection ledger records *1,720/1,720 public cells collected*, *0 missing cells*, *0 quarantined batches* (maximum calibration drift $0.55\%$--$2.22\%$, strictly below the $5\%$ quarantine threshold), *0 thermal throttle events*, and *$0.24\%$--$0.50\%$ clock-frequency spread*. Four of the eight splits passed the harness's 3.0°C package-temperature spread heuristic (`dev` 0.50°C, `pymc_jax` 2.06°C, `bnn` 2.31°C, `posteriordb` 2.38°C). The remaining four splits (`orthogonal` 3.13°C, `applied_v06` 3.19°C, `applied` 3.31°C, `posteriordb_holdout` 5.19°C) exceeded the 3.0°C package-temperature heuristic due to benign load-induced temperature differences between single-threaded compilation/initialization phases and four-threaded sampling phases while remaining locked at 2,270 MHz ($0.28\%$--$0.47\%$ clock-frequency spread, zero throttling). Every white-box Cascade run on the 32-model suite also achieved exact metering parity (`meter_evals_diff == 0` on 32/32 models).

*Experienced-practitioner parity and natural-target fidelity.* Every peer runs idiomatic native model code (vectorized GLMs, exact 64-bit automatic differentiation, step-matched ODE tolerances, and non-oversubscribed four-thread pins) under its own *package-default schedule* (`package_defaults: True`). CmdStan, NumPyro, and BlackJAX NUTS run 4 chains $times$ (1,000 warmup + 1,000 production draws) = 4,000 draws (`adapt_delta = 0.8`, `max_treedepth = 10`). Both `nutpie` and low-rank `nutpie` (and their PyMC counterparts) run package-default 6 chains $times$ (400 warmup + 1,000 production draws) = 6,000 draws across 4 threads, with Bias-ESS still capped at $N_"tot" = 4,000$. The `walnutpie` sampler runs adaptive warmup of 50--1,000 transitions, adaptive sampling of 50--1,000 iterations per chain, and at most 5 trajectory doublings. BlackJAX SMC runs 4 independent clouds of 1,000 particles. Uncapped Cascade runs 4 chains $times$ 1,000 production draws with 640 or 768 adaptive warmup transitions and evidence-gated early-exit paths. Per-model manual reparameterization or bespoke mass-matrix tuning for any single engine is prohibited; automatic structural simplification is evaluated strictly in tagged white-box and native `.num` regimes. Alternative language specifications pass 64-bit differential log-density and gradient parity checks against the reference oracle.

*Orthogonal-family and holdout separation.* Compiler-assisted samplers can overfit fixed public suites or benefit disproportionately from synthetic affine wrappers. Separating the nine-model canary/holdout split (two PosteriorDB holdouts plus seven unsalted non-conjugate orthogonal families where Schur collapse does not fire), the 13-model Cross-PPL community split, and the off-repo 7-model holdout cohort isolates general-purpose inference from conjugate elimination and guards against benchmark tuning. White-box, native `.num`, and black-box Cascade remain separated in every table.

*Disjoint three-way reference pools.* Grade A targets provide exact analytic or quadrature references; Grade B targets use independent multi-chain reference pools with Benjamini--Hochberg split-half agreement ($alpha = 0.01$). Multi-chain pools partition whole chains into three mutually disjoint subsets (whitening/functional calibration, null-threshold bootstrap, and paired evaluation halves $(A, B)$), preventing cross-role reference covariance @scholz2026splitref.

*Split-reference Bias-ESS, bulk ESS throughput, accuracy rungs, and three-valued status rules.* Given 64 bounded test functionals $f$ with calibration variance $V_f > 0$, each replicate $r in {1, dots, R}$ produces estimate $Q_(r f)$ scored against disjoint reference halves $A_(r f), B_(r f)$:
$ M_f = 1/R sum_(r=1)^R (Q_(r f) - A_(r f))(Q_(r f) - B_(r f)), wide S = min_f min(N_"tot", V_f / max(M_f, V_f / N_"tot")), $ <eq:bias_ess>
capped at $N_"tot" = 4,000$. We report both *split-reference Bias-ESS/s* (`bias_ess / median_wall_s`) and *minimum bulk ESS/s* (`median_min_ess_bulk / median_wall_s`, plus compile-inclusive cold `median_min_ess_bulk / median_total_s` on the Cross-PPL split). Three diagnostic and reliability rules prevent silent inflation:
- *Accuracy ladder and per-run reliability:* Each completed run is graded on a four-rung multi-test accuracy ladder (Exploratory, Intermediate, Standard, Precision, corresponding to effective independent draw thresholds up to $N_"tot" = 4,000$) combining location, copula, sliced Wasserstein, maximum mean discrepancy, and target-specific checks. We report both `Std+` (at least Standard) and `Prec` (Precision), alongside overall per-run reliability (`Rel. ok`, distinguishing reliable runs from flagged runs, silent failures, timeouts, and errors).
- *Three-valued diagnostic cleanliness:* Clean runs require folded rank-normalized split-$hat(R) <= 1.05$ (with strict $hat(R) <= 1.01$ @vehtari2021rank tracked separately) and zero recorded divergences (or Pareto $hat(k) <= 0.5$ for unequal-weight SMC). Missing divergence counts stay null and never pass a clean-run gate; `walnutpie` does not emit a standard divergence count in the harness, yielding 0.0% diagnostic cleanliness under this three-valued rule.
- *Explicit failure separation:* Flagged runs (diagnostic alarms), silent failures (inaccurate runs passing without diagnostic flags), timeouts, and runtime errors are reported separately. Where a peer times out on a subset of seeds on a given model, `median_wall_s` and `median_total_s` still take the median across all four seeds (including timed-out durations) while `median_min_ess_bulk` summarizes completed seeds, so timeout-affected speed denominators (such as NumPyro on `v09_births_hsgp`, 3/4 timeouts at `600.14 s` median wall) reflect partial-completion wall cost rather than dropping timeouts silently.

*Phase-split wall-clock accounting.* Every benchmark record separates compilation/JIT time (`compile_s`), sampling wall time (`wall_s`, warmup plus production), and end-to-end total time (`total_s = compile_s + wall_s` per run; per-model summaries report independently computed seed medians) without double-counting setup compilation.

== Aggregate 32-model Stan/BNN scoreboard and canary/holdout split

@tab:suite summarizes all 128 runs per engine across the ten active metered engines on the 32-model Stan/BNN suite, complemented by the diagnostic-cleanliness Pareto frontier (@fig:pareto) and paired speedup distributions across all shared models (@fig:paired). @tab:canary isolates the nine-model canary/holdout split (36 runs per engine) kept strictly outside algorithm tuning.

Across all 32 models, white-box Cascade completes 128/128 runs with 99.2% Standard+ accuracy (96.1% Precision), 98.4% per-run reliability, 96.9% diagnostic cleanliness (124/128 runs), 425.2 median Bias-ESS/s (296.2 median Bias-ESS, 0.57 s median sampling wall time), and 2,922.4 median `min_ess_bulk/s`. Across all shared models, white-box Cascade beats `nutpie` on *32/32 models* in warm `min_ess_bulk/s` (*$34.77 times$ geometric mean / $24.24 times$ median*) and on *30/31 models* in split-reference Bias-ESS/s (*$18.52 times$ GM / $8.83 times$ median*; sole paired loss on `pdb_gdsem_heteroscedastic` at $0.57 times$, with `pdb_lotka_volterra` excluded where `nutpie` failed to complete all four seeds). Paired geometric-mean (median) speedups over every other engine are likewise decisive: $31.07 times$ ($15.79 times$, 32/32) in `min_ess_bulk/s` and $23.08 times$ ($15.18 times$, 31/31) in Bias-ESS/s over low-rank `nutpie`; $41.94 times$ ($32.67 times$, 32/32) and $19.49 times$ ($10.76 times$, 30/31) over diagonal CmdStan; $47.68 times$ ($22.28 times$, 30/30) and $31.45 times$ ($21.65 times$, 29/29) over dense CmdStan; $16.22 times$ ($10.15 times$, 27/32) and $7.29 times$ ($4.43 times$, 26/32) over NumPyro; $17.07 times$ ($15.21 times$, 27/32) and $8.11 times$ ($3.88 times$, 26/32) over BlackJAX NUTS; $6.68 times$ ($5.00 times$, 32/32) and $3.37 times$ ($4.50 times$, 29/32) over black-box Cascade; $210.88 times$ ($306.62 times$, 32/32) and $207.68 times$ ($146.04 times$, 30/31) over `walnutpie`; and $168.72 times$ ($118.91 times$, 30/30) and $460.97 times$ ($340.78 times$, 29/29) over BlackJAX SMC.

We explicitly disclose white-box Cascade's two non-`ok` runs out of 128: *1 silent failure* on `friends_hmm_regime` seed 0 (where diagnostics were clean with zero divergences and $hat(R) = 1.007$ despite severe split-reference disagreement, analyzed in Section 7.5) and *1 flagged run* on `pdb_radon_variable_intercept_slope_noncentered` seed 1 (where $hat(R) = 1.105$ with zero divergences despite reaching the Precision accuracy rung, while the other three seeds stayed at $hat(R) <= 1.0075$). Even without program access, black-box Cascade completes 128/128 runs at 100.0% Standard+ (87.5% Precision), 96.1% reliability (5 flagged, *zero silent failures*), 89.1% diagnostic cleanliness, 174.4 median Bias-ESS/s (251.9 median Bias-ESS, 1.83 s median wall time), and 483.4 median `min_ess_bulk/s`, exceeding every external baseline on both reliability and median throughput.

#figure(
  tab[
    #set text(size: 7.4pt)
    #table(
      columns: (1.30fr, 0.48fr, 0.86fr, 0.48fr, 0.48fr, 0.54fr, 1.24fr, 0.54fr, 0.62fr),
      align: (left, right, right, right, right, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Engine (4-thr.)*], [*OK*], [*Std+ / Prec*], [*Rel. ok*], [*Clean*], [*Flag / Sil.*], [*Comp / Wall / Tot (s)*], [*Med B/s*], [*Med ESS/s*]),
      table.hline(stroke: 0.5pt),
      [*Cascade (white-box)*], [128/128], [99.2 / *96.1*%], [*98.4*%], [*96.9*%], [1 / 1], [13.66 / *0.57* / 14.54], [*425.2*], [*2,922.4*],
      [Cascade (black-box)], [128/128], [*100.0* / 87.5%], [96.1%], [89.1%], [5 / 0], [13.66 / 1.83 / 16.74], [174.4], [483.4],
      [BlackJAX NUTS], [128/128], [79.7 / 62.5%], [82.8%], [61.7%], [22 / 0], [5.45 / 1.69 / *7.57*], [137.4], [339.8],
      [NumPyro], [128/128], [78.9 / 64.1%], [81.2%], [63.3%], [24 / 0], [6.32 / 1.70 / 8.00], [103.6], [347.6],
      [nutpie#super[a]], [127/128], [75.0 / 55.5%], [77.3%], [53.1%], [26 / 2], [13.76 / 3.49 / 17.48], [73.0], [291.7],
      [CmdStan (dense)#super[b]], [119/128], [74.2 / 54.7%], [75.8%], [46.1%], [22 / 0], [13.96 / 8.43 / 23.83], [47.6], [161.7],
      [CmdStan (diagonal)#super[c]], [127/128], [80.5 / 59.4%], [82.8%], [60.2%], [21 / 0], [13.96 / 5.28 / 19.00], [45.3], [139.4],
      [nutpie (low-rank)#super[d]], [126/128], [75.0 / 57.0%], [81.2%], [52.3%], [20 / 2], [13.76 / 3.44 / 19.78], [26.4], [214.0],
      [walnutpie#super[c]], [127/128], [26.6 / 20.3%], [31.2%], [0.0%], [87 / 0], [13.74 / 2.94 / 17.10], [3.5], [7.9],
      [BlackJAX SMC#super[e]], [118/128], [54.7 / 32.8%], [77.3%], [78.9%], [19 / 0], [4.83 / 71.65 / 76.02], [3.5], [25.1],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Aggregate four-threaded scoreboard across all 32 Stan/BNN models on the locked 2,270 MHz host (10 active engines, 128 runs/engine; `stanli` unavailable across all 128 cells). Columns show completed runs (`OK`), accuracy-ladder rates (`Std+ / Prec`), per-run reliability (`Rel. ok`), three-valued diagnostic cleanliness (`Clean`), flagged and silent-failure counts (`Flag / Sil.`), median phase-split compile / sampling wall / total times (s), median split-reference Bias-ESS/s (`Med B/s`), and median warm `min_ess_bulk/s` (`Med ESS/s`). Non-completion counts (`OK < 128`): #super[a]1 timeout; #super[b]8 timeouts, 1 error; #super[c]1 error; #super[d]2 timeouts; #super[e]10 timeouts.],
) <tab:suite>

#figure(
  placement: auto,
  image("../results/fig_suite_pareto.pdf", width: 92%),
  caption: [Diagnostic clean rate (% of 128 runs) versus median split-reference Bias-ESS/s across all 32 Stan/BNN models on `cpu-4` (ten active engines). White-box Cascade (96.9% clean, 425.2 Bias-ESS/s) occupies the speed--reliability Pareto frontier, strictly dominating black-box Cascade (89.1% clean, 174.4 Bias-ESS/s) on both axes, while black-box Cascade in turn dominates every external baseline on both axes with 128/128 completion.],
) <fig:pareto>

#figure(
  placement: auto,
  image("../results/fig_suite_paired_ratios.pdf", width: 98%),
  caption: [Paired speedup ratios (`Cascade (white-box) / peer`) across shared models in the 32-model Stan/BNN suite on `cpu-4` for split-reference Bias-ESS/s (left) and warm `min_ess_bulk/s` (right). Filled circles show medians, horizontal segments show interquartile ranges, open diamonds show geometric means, and labels report geometric mean and win counts (`>= 1x`).],
) <fig:paired>

#figure(
  tab[
    #set text(size: 7.5pt)
    #table(
      columns: (1.32fr, 0.44fr, 0.90fr, 0.50fr, 0.50fr, 0.54fr, 0.86fr, 0.56fr, 0.62fr),
      align: (left, right, right, right, right, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Engine (Canary / Holdout)*], [*OK*], [*Std+ / Prec*], [*Rel. ok*], [*Clean*], [*Flag / Sil.*], [*Comp / Wall (s)*], [*Med B/s*], [*Med ESS/s*]),
      table.hline(stroke: 0.5pt),
      [*Cascade (white-box)*], [36/36], [*100.0* / *100.0*%], [97.2%], [94.4%], [1 / 0], [15.38 / *0.82*], [*241.5*], [825.6],
      [Cascade (black-box)], [36/36], [*100.0* / 94.4%], [*100.0*%], [97.2%], [0 / 0], [15.38 / 1.65], [120.9], [730.4],
      [BlackJAX NUTS], [36/36], [*100.0* / 91.7%], [*100.0*%], [77.8%], [0 / 0], [6.12 / 1.30], [203.3], [858.4],
      [NumPyro], [36/36], [*100.0* / 97.2%], [*100.0*%], [83.3%], [0 / 0], [6.63 / 1.27], [182.3], [*876.5*],
      [nutpie], [35/36], [91.7 / 80.6%], [91.7%], [66.7%], [2 / 0], [15.39 / 2.04], [169.8], [545.2],
      [CmdStan (diagonal)], [35/36], [97.2 / 91.7%], [97.2%], [72.2%], [0 / 0], [15.69 / 3.38], [86.6], [440.4],
      [nutpie (low-rank)], [34/36], [88.9 / 80.6%], [88.9%], [66.7%], [2 / 0], [15.38 / 9.40], [27.3], [132.9],
      [CmdStan (dense)], [35/36], [94.4 / 88.9%], [94.4%], [72.2%], [1 / 0], [15.69 / 23.05], [6.1], [68.0],
      [walnutpie], [36/36], [41.7 / 36.1%], [44.4%], [0.0%], [20 / 0], [15.39 / 2.92], [3.5], [64.7],
      [BlackJAX SMC], [36/36], [88.9 / 55.6%], [*100.0*%], [*100.0*%], [0 / 0], [5.08 / 113.00], [1.5], [24.4],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Nine-model canary and holdout split (2 PosteriorDB holdout models + 7 unsalted orthogonal model families, 36 runs/engine) kept strictly outside algorithm tuning. Non-completions: 1 error each for diagonal and dense CmdStan; 1 timeout for `nutpie`; 2 timeouts for low-rank `nutpie`.],
) <tab:canary>

On the nine-model canary/holdout split (@tab:canary), white-box Cascade achieves *100.0% Standard+ and 100.0% Precision* (36/36) at the lowest median sampling wall time (0.82 s) and highest median Bias-ESS/s (241.5, with 825.6 median `min_ess_bulk/s`, 94.4% clean, 1 flagged run on Radon seed 1, zero silent failures). Black-box Cascade reaches 100.0% Standard+, 94.4% Precision, 100.0% reliability (zero flags, zero silent failures), and 97.2% diagnostic cleanliness (120.9 Bias-ESS/s, 730.4 `min_ess_bulk/s`). XLA-compiled NumPyro (182.3 Bias-ESS/s, 876.5 `min_ess_bulk/s`, 83.3% clean) and BlackJAX NUTS (203.3 Bias-ESS/s, 858.4 `min_ess_bulk/s`, 77.8% clean) are strong on smooth dense-algebra orthogonal models while trailing on cleanliness. Individual PosteriorDB and core models illustrate where these differences come from.

*High-dimensional spatial ICAR (`pdb_bym2_offset_only`, $D = 3,845$).* With dense $O(d^3)$ black-box transports capped at $d <= 512$, white-box Cascade finishes in 12.82 s (15.8 Bias-ESS/s, 28.4 `min_ess_bulk/s`, 4/4 Precision, 4/4 clean, median $hat(R) = 1.0089$) and black-box Cascade in 20.80 s (14.6 Bias-ESS/s, 23.0 `min_ess_bulk/s`, 4/4 Precision). Among external peers, NumPyro takes 15.83 s (15.8 Bias-ESS/s, 23.3 `min_ess_bulk/s`), BlackJAX NUTS 14.19 s (13.6 Bias-ESS/s, 20.6 `min_ess_bulk/s`), `nutpie` 20.10 s (8.7 Bias-ESS/s, 23.6 `min_ess_bulk/s`), diagonal CmdStan 36.51 s (7.9 Bias-ESS/s, 10.1 `min_ess_bulk/s`), and low-rank `nutpie` 330.07 s (0.5 Bias-ESS/s), while dense CmdStan and BlackJAX SMC time out on all 4/4 seeds.

*Correlated regression (`pdb_diamonds`, $D = 26$).* White-box Cascade finishes in 0.22 s (1,915.3 Bias-ESS/s, 15,972.1 `min_ess_bulk/s`, 4/4 Precision, 4/4 clean) and black-box Cascade in 2.54 s (275.9 Bias-ESS/s, 4/4 Precision). Low-rank `nutpie` takes 1.10 s (622.5 Bias-ESS/s, 6,668.4 `min_ess_bulk/s`), dense CmdStan 3.36 s (283.1), `nutpie` 26.55 s (16.9), diagonal CmdStan 90.94 s (8.0), BlackJAX NUTS 95.29 s (5.7), NumPyro 98.41 s (6.6), and BlackJAX SMC 288.65 s (0.7).

*Hierarchical funnels and multimodality.* On Centered Eight Schools (`pdb_eight_schools_centered`), white-box Cascade samples in 0.020 s (37,568.0 Bias-ESS/s, 188,133.3 `min_ess_bulk/s`, 4/4 Precision, 0 divergences) and black-box Cascade in 0.088 s (7,398.6 Bias-ESS/s, 41,114.5 `min_ess_bulk/s`, 4/4 Precision, 0 divergences). Every external HMC peer incurs 3--115.5 median divergences (`walnutpie` omits divergence counts and errors on 1/4 seeds), reaches 0/4 clean diagnostics, and scores 0/4 Precision (at most 2/4 Standard+ for diagonal CmdStan and 1/4 for NumPyro; dense CmdStan reaches 4/4 Standard+ at 9.0 median divergences). On the 10D Neal's funnel (`exact_funnel_10d`), white-box (0.025 s, 43,171.2 Bias-ESS/s, 4/4 Precision) and black-box Cascade (0.098 s, 6,458.4 Bias-ESS/s, 4/4 Standard+, 3/4 Precision) run with zero divergences, whereas all external peers score 0/4 Standard+. On `exact_multimodal_4d`, both white-box and black-box Cascade reach 4/4 Standard+ (3/4 Precision, 4/4 clean) in 0.030 s (24,078.3 and 28,161.6 Bias-ESS/s), versus 0/4 Standard+ across all external HMC baselines and 2/4 Standard+ in 1.28 s (11.5 Bias-ESS/s) for BlackJAX SMC. On the 100D ill-conditioned Gaussian (`ill_cond_gaussian_100d`), white-box (0.088 s, 11,071.8 Bias-ESS/s, 4/4 Precision) and black-box Cascade (0.108 s, 7,043.7 Bias-ESS/s, 3/4 Precision) outpace all external peers (3.09--38.58 s, 0/4 Precision across all external engines).

*PosteriorDB holdouts.* On `pdb_lotka_volterra`, white-box (1.22 s, 559.5 Bias-ESS/s, 3,196.5 `min_ess_bulk/s`) and black-box Cascade (1.99 s, 511.4 Bias-ESS/s, 1,901.3 `min_ess_bulk/s`) achieve 4/4 Precision and 4/4 clean with zero flags. In contrast, `nutpie` times out on 1/4 seeds and flags 2/4 (57.27 s, 0.3 `min_ess_bulk/s`), diagonal and dense CmdStan error on 1/4 seeds, while BlackJAX NUTS (5.44 s, 160.9 Bias-ESS/s) and NumPyro (5.37 s, 112.3 Bias-ESS/s) reach 4/4 Precision at $3.5 times$--$5.0 times$ lower Bias-ESS/s. On `pdb_radon_variable_intercept_slope_noncentered`, white-box Cascade finishes in 0.82 s (104.0 Bias-ESS/s, 484.3 `min_ess_bulk/s`, 4/4 Precision, 0 divergences, 1 seed flagged at $hat(R) = 1.105$) and black-box in 3.81 s (31.6 Bias-ESS/s, 4/4 clean, 0 flags), compared with NumPyro (0.96 s, 182.3 Bias-ESS/s, 3/4 clean), BlackJAX NUTS (0.95 s, 143.7, 4/4 clean), `nutpie` (2.26 s, 64.3), diagonal CmdStan (4.53 s, 23.9), and dense CmdStan (42.51 s, 3.3).

== Unsalted orthogonal model families

To test general-purpose inference outside conjugate elimination patterns and synthetic affine wraps, @tab:orthogonal reports all seven unsalted non-conjugate orthogonal model families (28 to 220 dimensions, all Grade B with disjoint multi-chain references). Both white-box and black-box Cascade maintain 4/4 Standard+ across all seven families (28/28 Precision for white-box, 27/28 clean runs, zero flags, zero silent failures). White-box Cascade leads all engines in Bias-ESS/s on Roaches Zero-Inflated Negative Binomial (1,730.0 vs 532.8 for low-rank `nutpie`, $3.25 times$ higher; 4,876.3 vs 773.7 `min_ess_bulk/s` for BlackJAX NUTS and 679.0 for low-rank `nutpie`) and Varying-Intercepts Logistic GLM (429.8 vs 328.3 for `nutpie`; 2,124.6 vs 1,150.5 `min_ess_bulk/s` for NumPyro and 676.2 for `nutpie`), and maintains clean convergence on Stochastic Volatility AR(1) (3/4 clean, 241.5 Bias-ESS/s, 1,928.2 `min_ess_bulk/s`) where XLA-compiled NumPyro (553.8 Bias-ESS/s) fails diagnostic cleanliness on 4/4 seeds (0/4 clean). On dense-algebra non-conjugate models where white-box Cascade cannot eliminate latent blocks (`pdb_gdsem_heteroscedastic`, `pdb_r2d2m2_multilevel`, `pdb_multinomial_hier`, and `pdb_mv_regression_lkj`), XLA-compiled BlackJAX NUTS and NumPyro edge ahead in Bias-ESS/s (and on `pdb_mv_regression_lkj`, white-box Cascade leads in `min_ess_bulk/s` at 646.2 vs 228.2 for BlackJAX NUTS while trailing slightly in Bias-ESS/s at 88.0 vs 91.1).

#figure(
  placement: auto,
  tab[
    #table(
      columns: (1.42fr, 0.30fr, 0.80fr, 0.56fr, 0.80fr, 0.42fr, 1.48fr),
      align: (left, right, right, right, right, center, left),
      table.hline(stroke: 1pt),
      table.header([*Orthogonal Target*], [*$D$*], [*WB B/s (Wall)*], [*WB ESS/s*], [*BB B/s (Wall)*], [*Clean*], [*Fastest Ext. Peer (B-ESS/s)*]),
      table.hline(stroke: 0.5pt),
      [Varying-Intercepts GLM], [57], [*429.8* (0.63~s)], [*2,124.6*], [183.8 (1.20~s)], [4/4], [nutpie 328.3 (1.12~s)],
      [Stochastic Volatility AR(1)], [203], [241.5 (0.52~s)], [1,928.2], [120.9 (1.12~s)], [3/4], [NumPyro 553.8#super[a] (0.37~s)],
      [Roaches Zero-Inflated NegBin], [28], [*1,730.0* (0.30~s)], [*4,876.3*], [303.2 (1.65~s)], [4/4], [nutpie LR 532.8 (1.84~s)],
      [R2D2M2 Multilevel], [51], [386.2 (0.69~s)], [825.6], [209.4 (0.76~s)], [4/4], [NumPyro 434.6 (0.83~s)],
      [Heteroscedastic Latent SEM], [220], [95.4 (1.27~s)], [812.3], [97.9 (1.52~s)], [4/4], [BlackJAX NUTS 268.8 (0.61~s)],
      [Multivariate Reg. (Dual LKJ)], [99], [88.0 (2.21~s)], [*646.2*], [21.5 (12.20~s)], [4/4], [BlackJAX NUTS 91.1 (3.01~s)],
      [Hier. Multinomial Logit], [75], [120.7 (1.65~s)], [586.2], [44.6 (4.44~s)], [4/4], [BlackJAX NUTS 131.2 (1.44~s)],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Four-threaded results on the seven unsalted orthogonal model families (part of the nine-model canary/holdout cohort), where conditional-Gaussian Schur collapse does not fire. White-box and black-box Cascade reach 4/4 Standard+ and zero flags on every model (`Clean` column reports white-box clean runs). #super[a]NumPyro reaches 0/4 clean diagnostics on Stochastic Volatility AR(1).],
) <tab:orthogonal>

== Cross-PPL community split (`v09_pymc_jax`) and off-repo private holdout cohort

To compare zero-C++ native `.num` compilation directly against Python probabilistic programming stacks without Stan/BridgeStan overhead, @tab:cross_ppl and @fig:cross_ppl report the 13-model Cross-PPL community split (`v09_pymc_jax`, 6 engines $times$ 4 seeds = 312 cells on the same flat-2,270 MHz host). Every model is authored idiomatically in native `.num`, PyMC (sampled with `pymc_nutpie` and `pymc_nutpie_low_rank`), NumPyro, and BlackJAX (NUTS and SMC), with compilation/JIT time separated cleanly from sampling wall time (`total_s = compile_s + wall_s` per run).

#figure(
  tab[
    #set text(size: 7.3pt)
    #table(
      columns: (1.28fr, 0.42fr, 0.78fr, 0.46fr, 0.46fr, 0.62fr, 1.18fr, 0.52fr, 1.04fr),
      align: (left, right, right, right, right, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Engine (13 Cross-PPL)*], [*OK*], [*Std+ / Prec*], [*Rel. ok*], [*Clean*], [*Flg / Sil / TO*], [*Comp / Wall / Tot (s)*], [*Med B/s*], [*Warm / Cold ESS/s*]),
      table.hline(stroke: 0.5pt),
      [*Cascade (native `.num`)*], [*52/52*], [82.7 / 11.5%], [*92.3*%], [*90.4*%], [4 / 0 / *0*], [*0.01* / 1.76 / *1.96*], [178.7], [*2,519.9* / *2,507.3*],
      [PyMC + `nutpie`], [52/52], [*86.5* / 11.5%], [84.6%], [59.6%], [8 / 0 / 0], [5.25 / 2.48 / 8.90], [168.3], [293.7 / 52.1],
      [PyMC + `nutpie` (LR)], [52/52], [76.9 / 7.7%], [80.8%], [44.2%], [10 / 0 / 0], [5.29 / *1.30* / 7.74], [44.5], [611.6 / 42.4],
      [NumPyro], [49/52], [80.8 / *19.2*%], [80.8%], [53.8%], [7 / 0 / 3], [6.62 / 2.18 / 10.45], [*341.4*], [523.4 / 70.1],
      [BlackJAX NUTS], [51/52], [82.7 / 9.6%], [82.7%], [53.8%], [8 / 0 / 1], [6.08 / 2.38 / 8.32], [299.9], [461.1 / 90.2],
      [BlackJAX SMC], [40/52], [46.2 / 13.5%], [61.5%], [61.5%], [8 / 0 / 12], [6.75 / 19.77 / 32.42], [44.4], [447.0 / 121.6],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Thirteen-model Cross-PPL community split (`v09_pymc_jax`, 6 engines $times$ 4 seeds = 312 cells, flat 2,270 MHz). Native `.num` Cascade eliminates XLA/PyTensor JIT latency (0.01 s median compile, 1.96 s median total time) while leading on reliability (92.3%), cleanliness (90.4%), and both warm and compile-inclusive cold `min_ess_bulk/s`.],
) <tab:cross_ppl>

#figure(
  placement: auto,
  image("../results/fig_cross_ppl_paired.pdf", width: 98%),
  caption: [Per-model warm (`min_ess_bulk / wall_s`, circles) and compile-inclusive cold (`min_ess_bulk / total_s`, diamonds) speedup ratios of zero-C++ native `.num` Cascade over the four primary Python HMC peers across all 13 `v09_pymc_jax` models. Strip headers list paired geometric means (warm $->$ cold) and cold win counts.],
) <fig:cross_ppl>

Native `.num` Cascade completes 52/52 runs with 90.4% diagnostic cleanliness (47/52 runs), 92.3% per-run reliability (4 flagged, *zero silent failures*, *zero timeouts*), 0.01 s median compile time, 1.76 s median sampling wall time, and 1.96 s median total time---compared with 5.25--6.75 s compile times and 7.74--32.42 s total times for PyMC and JAX peers. On warm sampling `min_ess_bulk/s`, native `.num` Cascade wins 10/13 models vs `pymc_nutpie` ($5.18 times$ GM / $3.99 times$ median), 11/13 vs `pymc_nutpie_low_rank` ($4.56 times$ GM / $3.60 times$ median), 10/13 vs NumPyro ($5.36 times$ GM / $3.15 times$ median), 10/13 vs BlackJAX NUTS ($4.85 times$ GM / $2.70 times$ median), and 10/10 vs BlackJAX SMC ($25.93 times$ GM / $18.43 times$ median). Including compilation (`cold_ess_bulk_per_s = min_ess_bulk / total_s`), native `.num` Cascade wins *13/13 (100%)* against `pymc_nutpie` ($29.68 times$ GM / $34.60 times$ median), NumPyro ($34.57 times$ GM / $36.69 times$ median), and BlackJAX NUTS ($26.98 times$ GM / $25.75 times$ median), 12/13 against `pymc_nutpie_low_rank` ($26.91 times$ GM / $21.46 times$ median), and 10/10 against BlackJAX SMC ($58.91 times$ GM / $33.01 times$ median). On difficult community models, structural compilation eliminates peer timeouts and divergences: on `v09_births_hsgp` ($D = 70$), native `.num` finishes 4/4 runs in 15.07 s with zero divergences (3/4 clean, 1 seed flagged by $hat(R)$, 1/4 reaching Standard+), whereas NumPyro times out on 3/4 seeds (median wall 600.14 s including timeouts; 1,218 divergences on the single completed seed that supplies its `min_ess_bulk`), BlackJAX NUTS times out on 1/4 seeds (181--1,227 divergences on the rest), BlackJAX SMC times out on 4/4 seeds, and both PyMC+`nutpie` modes flag 4/4 seeds (149.5 and 333.0 median divergences). Similarly, native `.num` leads sharply on `v09_brownian_motion_missing` (0.030 s wall, 69,769.1 warm `min_ess_bulk/s`), `v09_semi_supervised_hmm` (2.67 s vs 39.8--405.1 s for peers), and 501-dimensional `v09_synthetic_irt` (15.19 s, 240.7 `min_ess_bulk/s` vs 1.2--5.2 for peers).

On split-reference Bias-ESS/s across paired completed models, native `.num` Cascade achieves positive geometric-mean gains over all four HMC peers: $1.73 times$ GM ($1.65 times$ median, 8/13) vs `pymc_nutpie`, $1.96 times$ GM ($1.86 times$ median, 8/13) vs `pymc_nutpie_low_rank`, $1.61 times$ GM ($1.01 times$ median, 6/12) vs NumPyro, and $1.52 times$ GM ($1.09 times$ median, 8/12) vs BlackJAX NUTS ($54.61 times$ GM, 10/10 vs BlackJAX SMC). At the same time, NumPyro (341.4) and BlackJAX NUTS (299.9) record higher unpaired median Bias-ESS/s than native `.num` Cascade (178.7) on completed runs because dense XLA vectorization achieves strong warm step speed on uncollapsed low-to-moderate-dimensional GLMs such as `v09_six_nations_rugby` and `v09_german_credit_probit`, while incurring timeouts (3 for NumPyro, 1 for BlackJAX NUTS, 12 for BlackJAX SMC) and substantially lower diagnostic cleanliness (53.8% each versus 90.4% for native `.num`).

*Off-repo 7-model private holdout cohort (aggregate only).* To verify generalization on models never seen during development or public benchmarking, we also evaluated Cascade `v0.9.0` on an off-repo seven-model private holdout cohort under the same flat-2,270 MHz four-threaded protocol (28 Cascade runs across 4 seeds/model; 140 cohort cells total). Reported strictly in aggregate without disclosing private target identities, Cascade completes *28/28 runs (100%)*, achieves *27/28 divergence-free runs (96.4%)* with *0 silent failures*, and wins *6/7 paired models* against `nutpie` (*$4.53 times$ geometric mean / $8.52 times$ median*).

== Compute-bound textbook, classical applied, and BNN cohorts

@tab:textbook and @fig:textbook detail the seven compute-bound textbook models (`applied_v06`), and @tab:classic details the three classical applied hierarchies and two non-identifiable Bayesian neural networks scored in held-out predictive function space. Across the seven textbook models, white-box Cascade achieves 96.4% diagnostic cleanliness (27/28 clean runs; sole non-clean run is 2 divergences on `friends_horseshoe_sparse` seed 3, which still reaches Precision), 0.95 s median wall time, 254.3 median Bias-ESS/s (187.2 median Bias-ESS), and 1,181.1 median `min_ess_bulk/s`, compared with 57.1% clean / 32.4 Bias-ESS/s for NumPyro, 50.0% / 17.2 for BlackJAX NUTS, 42.9% / 10.2 for `nutpie`, and 53.6% / 8.8 for diagonal CmdStan. White-box Cascade reaches *4/4 Precision* on six of the seven textbook models (including Sparse Horseshoe, Measurement Error, Dyadic Network, Crossed MRP, Hierarchical PK ODE, and Weibull Survival).

On Three-Regime HMM (`friends_hmm_regime`), white-box Cascade illustrates an important failure mode that we disclose in full: seeds 1, 2, and 3 all reach Precision with zero divergences and $hat(R) <= 1.007$ (`seed_bias_ess` = 311.0, 77.7, and 123.7), but *seed 0 suffers a silent failure* (`rung = none`, `seed_bias_ess = 0.063`) with clean within-run diagnostics ($hat(R) = 1.007$, zero divergences, `min_ess_bulk = 575.8`, 4/4 clean diagnostics) alongside severe split-reference disagreement—consistent with a missed regime or label-switching trapping event, though the aggregate ledger does not archive per-chain basin assignments. Because split-reference Bias-ESS aggregates worst-group error across all four seeds, that seed-0 failure pulls white-box Cascade's aggregate Bias-ESS down to 0.25 (0.3 Bias-ESS/s) despite 1,181.1 `min_ess_bulk/s` in 0.95 s median wall time. Black-box Cascade reaches 4/4 Precision on `friends_hmm_regime` (163.8 Bias-ESS, 1.6 Bias-ESS/s in 99.79 s, 1 flagged seed), whereas every external engine stalls at 0/4 Standard+ ($<= 0.01$ Bias-ESS/s, $hat(R) > 1.7$ for external HMC peers).

#figure(
  placement: auto,
  tab[
    #table(
      columns: (1.30fr, 0.30fr, 0.48fr, 0.54fr, 0.60fr, 0.48fr, 0.42fr, 0.48fr, 1.48fr),
      align: (left, right, right, right, right, right, center, right, left),
      table.hline(stroke: 1pt),
      table.header([*Textbook Target*], [*$D$*], [*WB B*], [*WB B/s*], [*WB ESS/s*], [*Wall*], [*Clean*], [*$hat(R)$*], [*Fastest Ext. Peer (B/s)*]),
      table.hline(stroke: 0.5pt),
      [Sparse Horseshoe], [244], [187.2], [*152.9*], [*555.6*], [1.22~s], [3/4], [1.007], [BlackJAX NUTS 0.4 (47.5~s)],
      [Hier. PK ODE], [49], [181.7], [*19.9*], [*39.4*], [9.14~s], [4/4], [1.009], [nutpie LR 3.2 (32.3~s)],
      [Three-Regime HMM#super[a]], [42], [0.3#super[a]], [0.3#super[a]], [*1,181.1*], [0.95~s], [4/4], [1.007], [nutpie LR 0.0#super[b] (54.9~s)],
      [Crossed MRP], [95], [412.4], [*254.3*], [*518.7*], [1.62~s], [4/4], [1.006], [NumPyro 32.4 (13.8~s)],
      [Measurement Error], [199], [243.2], [*420.5*], [*5,739.5*], [0.58~s], [4/4], [1.003], [NumPyro 85.8 (2.74~s)],
      [Dyadic Network], [188], [251.8], [*313.2*], [*2,648.2*], [0.80~s], [4/4], [1.005], [NumPyro 70.9 (3.01~s)],
      [Weibull Survival], [57], [177.9], [*317.5*], [*2,300.8*], [0.56~s], [4/4], [1.005], [BlackJAX NUTS 118.5 (1.35~s)],
      table.hline(stroke: 0.5pt),
      [*Suite median (7)*], [---], [187.2], [*254.3*], [*1,181.1*], [*0.95~s*], [27/28], [1.006], [NumPyro 32.4],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Compute-bound textbook cohort (`applied_v06`, four-threaded flat-2,270 MHz lane, 4 seeds/model). White-box Cascade reaches 4/4 Precision on six of seven targets. #super[a]On Three-Regime HMM, seeds 1--3 reach Precision (`seed_bias_ess` 77.7--311.0) while seed 0 suffers a diagnostically clean silent failure (`0.063`), pulling aggregate Bias-ESS down to 0.25 (`0.3` Bias-ESS/s) despite 1,181.1 `min_ess_bulk/s`. #super[b]Every external peer scores 0/4 Standard+ on Three-Regime HMM.],
) <tab:textbook>

#figure(
  placement: auto,
  image("../results/fig_textbook_pointrange.pdf", width: 98%),
  caption: [Per-model performance across the seven compute-bound textbook models (`applied_v06`, nine active HMC/NUTS engines, four seeds). Left: seed-level Bias-ESS ranges and 4-seed aggregates; center: aggregate Bias-ESS/s; right: warm `min_ess_bulk/s`. Filled symbols denote 4/4 diagnostically clean seeds; open circles mark `<4/4` clean seeds.],
) <fig:textbook>

On the classical applied and BNN benchmarks (@tab:classic), white-box Cascade achieves 19/20 clean runs (zero flags, zero silent failures) and leads every external engine on all five models in both Bias-ESS/s and `min_ess_bulk/s`. On GP Lengthscale Funnel, white-box Cascade reaches 4,410.1 Bias-ESS/s (18,714.5 `min_ess_bulk/s`) in 0.17 s ($23.0 times$ faster than dense CmdStan at 191.7, $50.4 times$ faster than BlackJAX NUTS at 87.5, $52.1 times$ faster than NumPyro at 84.7, and $60.4 times$ faster than `nutpie` at 73.0). On the 259-parameter Breast Cancer BNN (`friends_breast_cancer_bnn`), white-box Cascade finishes in 27.30 s with 4/4 Precision, zero flags, 3/4 clean (one single divergence on seed 2), median $hat(R) = 1.013$, 1.0 Bias-ESS/s (26.9 Bias-ESS), and 15.0 `min_ess_bulk/s`. By comparison, BlackJAX NUTS takes 99.95 s (0.5 Bias-ESS/s, 3/4 flags, $hat(R) = 1.104$), NumPyro 91.61 s (0.4, 4/4 flags, $hat(R) = 1.083$), `nutpie` 327.80 s (0.1, 3/4 flags, $hat(R) = 1.100$), diagonal CmdStan 355.11 s (0.1, 3/4 flags), low-rank `nutpie` 385.16 s (0.1, 3/4 flags), and dense CmdStan times out on all 4/4 seeds.

#figure(
  placement: auto,
  tab[
    #set text(size: 7.6pt)
    #table(
      columns: (1.42fr, 0.28fr, 0.50fr, 0.58fr, 0.68fr, 0.40fr, 0.54fr, 0.58fr, 0.62fr, 0.54fr),
      align: (left, right, right, right, right, center, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Applied / BNN Model*], [*$D$*], [*WB Wall*], [*WB B/s*], [*WB ESS/s*], [*Clean*], [*Stan*], [*nutpie*], [*NumPyro*], [*BJX*]),
      table.hline(stroke: 0.5pt),
      [Ordinal Regression], [17], [0.15 s], [*2,147.6*], [*12,274.4*], [4/4], [278.0], [323.6], [348.5], [577.5],
      [Hier. Signal Detection], [22], [0.40 s], [*985.5*], [*4,223.8*], [4/4], [46.9], [113.8], [41.1], [71.9],
      [GP Lengthscale Funnel], [27], [0.17 s], [*4,410.1*], [*18,714.5*], [4/4], [45.3], [73.0], [84.7], [87.5],
      [Diabetes tanh-3 BNN (pred.)], [38], [1.98 s], [*118.6*], [*231.3*], [4/4], [14.2], [13.4], [37.5], [38.3],
      [Breast Cancer BNN (pred.)], [259], [27.30 s], [*1.0*], [*15.0*], [3/4], [0.1], [0.1], [0.4], [0.5],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Classical applied hierarchies and predictive-space Bayesian neural network benchmarks on the four-threaded flat-2,270 MHz lane under package-default schedules (external columns report split-reference Bias-ESS/s; `Stan` = diagonal CmdStan, `BJX` = BlackJAX NUTS). White-box Cascade attains 4/4 Standard+ and zero flags across all five models; on Breast Cancer BNN every external HMC peer flags 3/4--4/4 seeds or times out.],
) <tab:classic>

== Mechanistic ablation of first-order Schur evaluation

#figure(
  placement: auto,
  image("../results/fig_schur_ablation.pdf", width: 84%),
  caption: [Dedicated C-ABI metered Schur evaluation ablation (4 seeds) comparing non-centering only, finite-difference HVP (FD-HVP, measured on Measurement Error only), and unit-step secant plus symbolic diagonal precision. The Measurement Error secant-plus-symbolic arm ran solo on the ablation reference pool; matched concurrent reruns are needed to separate host-load effects from algorithmic speedup.],
) <fig:schur>

@fig:schur isolates the first-order Schur evaluation mechanism across four seeds in a dedicated C-ABI metering ablation. On Measurement Error ($D = 199$, $d_w = 180$ eliminated in one CPR color), enabling Schur collapse with BridgeStan's finite-difference HVP raises evaluation efficiency $1.65 times$ (0.307 to 0.506 Bias-ESS/1k) but lowers wall-clock throughput to $0.69 times$ (13.08 to 8.99 Bias-ESS/s; wall time 2.74 to 5.71 s) because each reduced request costs 16 inner gradient calls. Replacing FD-HVP with unit-step gradient secants and symbolic diagonal precision raises throughput to 24.91 Bias-ESS/s ($1.90 times$ over non-centering only, 2.52 s) and 0.563 Bias-ESS/1k ($1.83 times$). On Centered Eight Schools ($D = 10$, $d_w = 8$ eliminated), secant-plus-symbolic Schur lifts Bias-ESS from 464.1 to 821.3, Bias-ESS/s from 4,907 to 11,448 ($2.33 times$), and Bias-ESS/1k from 7.058 to 10.534 ($1.49 times$). In the `v0.9.0` 32-model flat-clock suite, structural simplification likewise cuts sampling wall time substantially on sparse spatial fields (`pdb_bym2_offset_only`: 12.82 s white-box vs 20.80 s black-box) and hierarchical varying-slopes models (`pdb_radon_variable_intercept_slope_noncentered`: 0.82 s white-box vs 3.81 s black-box, with zero false neck-mass activations).

= Discussion and Limitations

Coupling front-end-agnostic white-box structural program analysis with black-box adaptive inference removes hierarchical funnels, conditionally Gaussian blocks, and exact coordinate symmetries before sampling starts, while adapting geometry, basin allocation, and local step sizes to whatever difficulty remains. Across our 52-model / 1,860-cell flat-2,270 MHz Cascade `v0.9.0` evaluation, white-box Cascade completes 128/128 runs on the 32-model Stan/BNN suite with 99.2% Standard+ (96.1% Precision), 98.4% reliability, 96.9% diagnostic cleanliness, 425.2 median Bias-ESS/s, and 2,922.4 median `min_ess_bulk/s`, winning 32/32 models over `nutpie` on warm `min_ess_bulk/s` ($34.77 times$ GM) and 30/31 on Bias-ESS/s ($18.52 times$ GM). Black-box Cascade reaches 100.0% Standard+, 96.1% reliability (zero silent failures), and 174.4 Bias-ESS/s. On the 13-model Cross-PPL community split, zero-C++ native `.num` compilation cuts compile latency to 0.01 s (1.96 s total), reaching 90.4% cleanliness, 92.3% reliability (zero silent failures, zero timeouts), and 13/13 (100%) compile-inclusive cold `min_ess_bulk/s` wins over `pymc_nutpie`, NumPyro, and BlackJAX NUTS ($26.98 times$--$34.57 times$ GM). On the off-repo 7-model private holdout cohort, Cascade completes 28/28 runs (27/28 divergence-free, zero silent failures) and wins 6/7 paired models against `nutpie` ($4.53 times$ GM / $8.52 times$ median). Gains narrow on uncollapsed dense-algebra models where XLA vectorization shines (`pdb_gdsem_heteroscedastic`, `pdb_r2d2m2_multilevel`, `v09_six_nations_rugby`, `v09_german_credit_probit`). Cascade's largest structural advantages therefore arise on funnels, multimodal and regime-switching posteriors, high-dimensional spatial or hierarchical blocks, and zero-C++ end-to-end latency.

Six limitations bound these methods and evaluation.

*Diagnostically clean silent failure on discrete regime-switching posteriors.* White-box Cascade's sole silent failure across all 128 Stan/BNN runs occurred on `friends_hmm_regime` seed 0, where diagnostics stayed clean ($hat(R) = 1.007$, zero divergences) despite severe disagreement with the split reference—consistent with trapped-regime or label-switching failure (though the aggregate ledger does not retain per-chain basin assignments). This confirms a fundamental diagnostic boundary: within-run $hat(R)$ and divergence counts cannot flag missed modes when all chains agree on an incomplete support. Stronger multi-basin seeding or mandatory discrete-HMM marginalization on Stan MIR lifts remains important future work.

*Salted versus natural parameterization, XLA vectorization, and thermal telemetry.* Synthetic affine wrappers test whether a sampler resists coordinate rotation, whereas unsalted PosteriorDB, orthogonal, Cross-PPL, and off-repo holdout cohorts measure gains on natural model code. On uncollapsed models dominated by dense linear algebra, XLA-compiled NumPyro and BlackJAX NUTS can exceed Cascade in unpaired warm Bias-ESS/s even while incurring timeouts and lower diagnostic cleanliness. In addition, although all eight public splits ran at locked 2,270 MHz with zero throttling ($0.24\%$--$0.50\%$ clock-frequency spread), four splits exceeded the harness's 3.0°C package-temperature spread heuristic (3.13°C--5.19°C) due to 1-thread versus 4-thread load deltas; separating per-phase temperature baselines would sharpen thermal gating further.

*Black-box funnel limits and non-separable blocks.* Without program access, `NeckPencil` relies on repeated Hessian-pencil eigenvalues (requiring child block rank at least 4) and separable scale-coupled quadratics. High-dimensional multi-scale shrinkage models with many one-dimensional local scales, such as centered Regularized Horseshoe, still require white-box non-centering. `NeckPencil`'s reference-metric eigenvalue floor ($10^(-2)$) also makes the dual projector only approximately affine-covariant when curvatures approach zero, and blocks failing separability or projector residuals fall back conservatively to standard warmup.

*Approximate statistical calibration in warmup screens and bridge roots.* Two-sample Mann--Whitney basin grouping and e-value basin upper bounds replace autocorrelated Markov traces by estimated effective sample sizes instead of exact Markov concentration bounds. Deterministic Lean proofs of Mann--Whitney bounded differences do not formalize probabilistic McDiarmid calibration. Similarly, the frozen IMH thinning IAT bounds assume geometric lag-$t$ decay, and cross-fitted Meng--Wong bridge estimation does not enjoy finite-sample unbiasedness for the nonlinear log-evidence root.

*Weighted WALNUTS edge cases and finite post-run audits.* Theorem 2 certifies the labelled Metropolis kernel using the soft level law, while the production weighted WALNUTS tree relies on finite-trial rerooting assumptions that break if a coarser trial fails asymmetrically. Compiled-density audits cannot detect discrepancies supported strictly outside the visited region. Enforcing symmetric rejection on nonfinite reverse trials and running simulation-based calibration @modrak2025sbc across delegated routing and conditional lifts remain open work.

*Front-end and hardware scope.* Layer 2 in `v0.9.0` supports both compiled Stan MIR and the zero-C++ native `.num` compiler (backed by 592 audited `NumenomicsPPL` Lean 4 declarations and evaluated directly across the 13-model Cross-PPL split), while still restricting Schur and Woodbury collapse to zero-opaque quadratic blocks and declining exact HVP on matrix-factorization or ODE primitives. Connecting automatic Python array-tracing front-ends (JAX and PyTensor) directly to the factor-graph interface and extending bounded adaptive-leapfrog NUTS across GPU architectures are left for future work.

= Software and Reproducibility

The reference implementation of Cascade is released under the Apache-2.0 license as an open-source library with Rust, Python, R, Julia, C, BridgeStan, and WebAssembly bindings. All companion Lean 4 specifications, axiom audits, and compiler-IR verification suites reside in a public proof archive, and the metered evaluation harness, fairness-protocol configuration, differential parity receipts, and reference pools reside in a public benchmark archive. A versioned reproducibility supplement accompanying this manuscript archives exact build identifiers, target and reference-pool fingerprints, extraction and figure-generation scripts, seed manifests, and proof build receipts.

#heading(level: 1, numbering: none)[Appendix A: Implementation Details, Default Thresholds, and Structural Rules]

#heading(level: 2, numbering: none)[A.1 Default thresholds, dimension caps, and admission screens]

@tab:defaults collects the default tuning parameters, dimension caps, and admission gates used across Layer 2 and Layer 1.

#figure(
  placement: auto,
  {
    set text(size: 7.4pt)
    set par(justify: false, leading: 0.50em)
    set table(stroke: none, inset: (x: 3.0pt, y: 2.5pt))
    table(
      columns: (1.10fr, 1.05fr, 3.45fr),
      align: (left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Component*], [*Scope / Trigger*], [*Default Parameters and Admission Gates*]),
      table.hline(stroke: 0.5pt),
      [Schur diagonal & sparse AMD+Takahashi], [Zero opaque leaves], [Diagonal: $d_w >= 4$, $2 d_w >= D$, $d_u >= 1$, $d_w <= 4096$, $<= 4$ precision parents, bit-plane + Rademacher probes ($10^(-7)$ tol). Sparse AMD+Takahashi: $16 <= d_w <= 4096$, $2 thin "nnz"_"upper" (H) <= (d_w (d_w + 1)) \/ 2$, $2 thin "nnz"(L) <= (d_w (d_w + 1)) \/ 2$, $4 sum_j |L_(dot,j)|^2 <= d_w^3$, conditioning $tr(H^(-1)) ||Delta H||_infinity <= 10^(-7)$],
      [Woodbury & Stage-0 fast paths], [Zero opaque leaves], [Woodbury: $N < P <= 256$; Spectral 2-group: $H = tau_y G + tau_w I$; Block-arrowhead: plate blocks $b_j <= 8$, hubs $H_"hub" <= 16$; Multi-group diag-inverse trace],
      [Compiled density audit], [Complete lowered model], [Pre-run: 8 random probes at scales $[0.1, 2.0]$, $>= 4$ pass; contradiction precedence across both Richardson stencil sides/radii (incl. one-sided rounding), with $m_i = max(|g_(O,i)|, |g_(C,i)|)$ and residual after subtracting $16 u (1 + log max(1, m_i)) m_i$ within the combined log-density-plus-scaled-norm budget, and stencil discrepancies $<= 64 u max(|ell_O|, |ell_C|)$ classified as unresolved; Post-run: 100% strict (no ULP/rounding excuses), up to 16 evenly spaced draws/chain (incl. last), $|Delta ell| <= 10^(-4)$; collapsed runs enforce @eq:collapsed_audit],
      [Multi-start scout], [All Layer-1 runs], [$n_"starts" = 16$ ($d <= 64$), $12$ ($65 <= d <= 128$), $8$ ($d > 128$); $s_j in [10^(-2), 10^2]$ (secant variance clamped to $[10^(-18), 10^18]$, scales $[10^(-9), 10^9]$); $k_"probes" = min(max(d, 8), 24)$ at $m in {1.0, 0.35}$ (requiring $>= floor(k_"probes" \/ 2)$ finite); dead-trap gap $> max(15, 0.35 d)$ nats; cached anchor Cholesky $d <= 32$],
      [Coordinate symmetry], [Uncapped budget, non-constant Hessian], [Signed permutations of unconstrained coordinates; up to 24 unfolded bridge charts; 64 warmup and up to 256 post-run audit draws; excluded from post-run spreading under frozen Student-$t$ IMH],
      [Frozen Student-$t$ IMH & thinning], [$d <= 96$ (light-tailed mixtures $d <= 16$), no pruned-trap clutter], [Probes up to 8 surviving basins; two-radius radial score ($s_2 >= s_1$); far-field gradient residual $<= 0.25$; 96-draw pilot: rel. ESS $>= 0.35$, deterministic empirical stationary acceptance $>= 0.70$, max/mean weight $<= 5.0$, Pareto $hat(k) <= 0.50$; frozen thinning stride $k in [1, 8]$ from bulk/tail persistence and pilot ESS (ESS thinning only when pilot rel. ESS $< 0.85$); RWMH rescue every 16 recorded draws at substep 0],
      [Multi-chart bridge / Split-harmonic], [Bridge: $d <= 96$, barrier $> 2.0$ nats; Split-harm.: $1 <= d <= 1024$ (subject to budget)], [Bridge: adaptive DEO ladder $M >= 2$, defensive weight $>= [2(B+1)]^(-1)$, Pareto-$hat(k)$ cap on $nu$ when $hat(k) > 0.35$; Split-harmonic: 37-eval directional central-difference screen ($1 + 4(2 + 2 + 1 + 4)$)],
      [Warmup schedule & basin tournament], [4 synchronized stages; tournament: uncapped, $d <= 80$, $>= 2$ basins], [Default $n_"warm" = 640$; stage endpoints $floor(n_"warm" \/ 8)$, $3 floor(n_"warm" \/ 8)$, $n_"warm" - floor(n_"warm" \/ 4)$, $n_"warm"$; two-sample Mann--Whitney grouping ($delta_"split" = 0.05$, strict overlap $hat(p) in (0, 1)$, 2-nat barrier); basin drop gap $tau = 15$ nats, upper-bound horizon $10^(12)$ nats, $10 times$ tightening per prefix cut],
      [Black-box transports & metrics], [Dense transports: $d <= 512$, no WB funnel; Metrics: $N_"pool" >= 48$], [`NeckPencil` ($64 < d <= 512$): SPD Cholesky-congruence fast path ($min_i L_(i i) > 10^(-6) max_i L_(i i)$), growth ratio $>= 20$, pencil cluster size $>= 3$, one-sided $kappa \/ n < 1\/2$, separability median gap $< 4.0$ with prior fraction $>= 0.01$ and $C_k v_"neck" = 0$, flat-top cap $B = 13 log 2$; `ChildFunnels` ($d <= 512$): parallel Brent--Luk BLAS-3 joint diag (block size 16, $p >= 32$), $>= 1$ nat KL, $>= 2 times$ spread cut; Score-subspace ($4 <= d <= 256$, subject to budget) / `SubspaceFunnel` ($d <= 512$, SYRK $d >= 24$, eigval pre-screen $q >= 32$): cap $B = 26 log 2$, 3-fold holdout $>= 2 times$ spread cut; Dense Fisher: $d <= min("cap", 200)$ (default 100), $N_"pool" >= max(64, 6 d)$; Plate-shared: $d > 100$; Block-low-rank: $r <= min(r_"max", floor(d \/ 2), floor(N_"pool" \/ 8))$],
      [Cross-fitted bridge & WALNUTS], [Bridge: opt-in evidence ($>= 16$ draws); WALNUTS: Stage 3 if divs $>= 3$ or $>= 1\%$, or high-dim. stiffness], [2-fold disjoint time halves, defensive weight $0.10$ ($t_5$ 2-component on funnels/bimodal), $R = 16$ RQMC replicates/fold, correlation-safe pooled SE @eq:crossfit_se; WALNUTS halving cap $K <= 5$ (late divs), $<= 4$ (uneven depth), $<= 3$ (calm); smooth fast-path gates],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Default parameters, dimension caps, and admission gates across Cascade's white-box and black-box layers.],
) <tab:defaults>

#heading(level: 2, numbering: none)[A.2 MIR lowering soundness guards and stationarity screening]

Five soundness guards protect Layer-2 Stan MIR lowering against misrepresenting imperative semantics:
+ *Additive factor splitting:* Summands in `target +=` statements split into independent factor nodes so a non-quadratic or opaque term disqualifies only the coordinates it touches.
+ *Mutation, shadowing, and transform guards:* Variable bindings track writes in statement order; intervening mutations, non-identity Stan parameter transforms (`offset`/`multiplier`), and nested local declarations shadowing outer identifiers block unsafe hoisting while preserving outer bindings outside the block.
+ *Conservative overload handling:* User-defined functions with multiple overloaded signatures are marked ambiguous rather than guessed.
+ *Target side-effect tracking:* Expressions and functions ending in `_lp` (or transitively invoking `_lp`, ambiguous, or unknown callees) are tracked as potentially mutating the target, blocking reordering or dead-code elimination across them.
+ *Mixture flags and loop caps:* Log-sum-exp mixture flags are recorded and expression growth across recursive loops (such as HMM forward recursions) is capped.

During Schur sampling, Cascade monitors conditional-mode stationarity with an $h_"max"$-scaled floating-point certificate:
$ ||nabla_w ell_"peel" (u, w^*)||_infinity <= 10^(-3) (1 + ||g_W (u, 0)||_infinity) + epsilon_"mach" dot 10^4 dot h_"max" (1 + ||u||_infinity + ||x^*||_infinity), $ <eq:stat_cert>
where $h_"max"$ is the largest precision magnitude and $epsilon_"mach"$ is IEEE-754 double machine epsilon. Scaling the roundoff term by $h_"max"$ prevents extreme funnel points ($h_"max" tilde 10^(13)$ after affine peeling) from tripping false structural alarms while rejecting genuine quadratic mismatches at moderate curvature. A preflight affordability check precedes setup probes, and conditional lifting reserves its full evaluation cost atomically, clearing the batch on failure rather than silently returning truncated draws.

#heading(level: 2, numbering: none)[A.3 Structural graph factor rules and worked 7-variable example]

After affine peeling, each statement contributing to the target log-density is classified as *Gaussian-quadratic* in a candidate block $w$, *core-only* (touching only $u$), or *non-quadratic / unresolved (opaque)*:

+ *Admissible factors:* A factor touching $w$ is admissible for Schur collapse only if it is a normal log-density (or equivalent quadratic form) whose location is affine in $w$ and whose scale depends only on $u$ and data. Any nonlinear link (such as Bernoulli-logit), unsupported distribution, control-flow branch depending on $w$, or unparsed expression is marked *unresolved (opaque)*, excluding every touched $w$ coordinate from elimination.
+ *Worked 7-variable example:* Let $u_0 = (mu, log tau)$ govern five latent variables $w_1, dots, w_5$ via $w_i | u_0 ~ cal(N)(mu, tau^2)$ ($i = 1, dots, 5$), with Gaussian observations $y_i | w_i ~ cal(N)(w_i, sigma_i^2)$ for $i = 1, dots, 4$ and a Bernoulli-logit observation $y_5 | w_5 ~ "BernoulliLogit"(w_5)$. The nonlinear factor moves $w_5$ into the core $u = (mu, log tau, w_5)$ ($d_u = 3$), leaving $w = (w_1, dots, w_4)$ ($d_w = 4$, meeting the diagonal fast-path thresholds $d_w >= 4$ and $2 d_w = 8 >= D = 7$). Summing precision contributions gives diagonal precisions $H_i (u) = exp(-2 log tau) + sigma_i^(-2)$ with precision-parent set ${log tau}$ (cardinality $1 <= 4$). Structural hashing merges identical expressions into one tape of multiplicity $m_1 = 4$ when $sigma_1 = dots = sigma_4$.
+ *Single-call symbolic lift:* Given a marginal draw $u$, Cascade evaluates the oracle once at $(u, 0)$ to read $g_W (u, 0)$, evaluates the grouped diagonal precision tape $H(u)$, computes $w^*(u) = H(u)^(-1) g_W (u, 0)$, draws $xi ~ cal(N)(0, I_4)$, and returns $w = w^*(u) + H(u)^(-1/2) xi$. On a non-symbolic constant-precision $K$-color block, recovering $H$ requires $K$ color probes ($1 + K$ gradient calls per lift).

#heading(level: 1, numbering: none)[Appendix B: Production Weighted Soft-Randomized WALNUTS Tree]

At each post-warmup transition from $(z_0, ell_0, g_0)$ with frozen metric $M$, step size $h$, tolerance $delta > 0$, halving cap $K$, and energy-diameter guard $Delta_"max"$:

+ *Momentum refresh and root state:* Sample $p_0 ~ cal(N)(0, M)$, set $H_0 = -ell_0 + 1/2 p_0^top M^(-1) p_0$, and initialize backward and forward endpoints to $(z_0, p_0, g_0, ell_0, H_0)$ with cumulative path log-weights $W_"path"^(-) = W_"path"^(+) = 0$, orbit bounds $H_"min" = H_"max" = H_0$, momentum sum $p_"sum" = p_0$, and log-sum weight $log W_"main" = 0$.
+ *Dyadic doubling:* For depth $m = 0, dots, m_"max" - 1$, draw $v_m in {-1, +1}$ uniformly and build a subtree of $2^m$ macro-steps extending from the backward ($v_m = -1$) or forward ($v_m = +1$) endpoint.
+ *Leaf macro-step (depth 0):* Starting from $(z, p, H_"start", W_"path")$, initialize $log_"fwd" = 0$ and iterate $k = 0, dots, K$:
  - Integrate $2^k$ leapfrog substeps of step $v_m h / 2^k$ to obtain $(z', p', H_"end")$. If nonfinite, skip to $k + 1$.
  - Compute $e_k = |H_"end" - H_"start"|$. If $k < K$, draw $U ~ "Unif"[0, 1)$; if $U >= [1 + (e_k / delta)^6]^(-1)$, add $log(1 - [1 + (e_k / delta)^6]^(-1))$ to $log_"fwd"$ and continue to $k + 1$.
  - Once accepted at level $k$, recompute reverse trials $j = 0, dots, k - 1$ from $(z', p')$ with step $-v_m h / 2^j$; for each finite reverse trial with error $e_j^"rev" = |H_j^"rev" - H_"end"|$, add $log(1 - [1 + (e_j^"rev" / delta)^6]^(-1))$ to $log_"rev"$.
  - Set $W_"path"' = W_"path" + (log_"rev" - log_"fwd")$. Mark the leaf divergent ($log w = -infinity$) if $H_"end"$ is nonfinite or $|H_"end" - H_"start"| > Delta_"max"$; otherwise set $log w = -(H_"end" - H_0) + W_"path"'$.
+ *Subtree merge, stopping, and progressive selection:* Recursive merges select the second half's proposal with probability $w_"second" / (w_"first" + w_"second")$ when valid, reject the subtree if $max H - min H > Delta_"max"$, and apply the generalized momentum no-U-turn check using cached endpoint velocities $M^(-1) p$. At the top level, valid subtrees update the incumbent proposal with probability $min(1, w_"sub" / w_"main")$, enforce $max H - min H <= Delta_"max"$, and terminate on any U-turn or divergence violation.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
Automated coding, literature-search, and review tools assisted with implementation, formalization, and drafting of this manuscript. The author bears full responsibility for all mathematical claims, empirical validation, and scientific conclusions.
