#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo",
  subtitle: "White-Box Reparameterization, First-Order Schur and Woodbury Collapse, and Bounded Adaptive Preconditioning",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hierarchical Bayesian models frequently embed scale--location funnels and conditionally Gaussian latent blocks directly in the model program, yet standard first-order Hamiltonian Monte Carlo (HMC) interfaces expose only a black-box log-density and gradient oracle. We present *Cascade*, a two-layer Bayesian inference method that couples white-box structural program analysis with black-box geometric conditioning and adaptive HMC. When a lowered program dependency graph is supplied, Layer 2 peels leading affine transformations, attempts exact conditional-Gaussian Schur or Woodbury marginalization, and falls back to Kahn-ordered hierarchical non-centering. On screened diagonal conditional-Gaussian blocks, pairing deterministic bit-plane and Rademacher probes with grouped symbolic precision tapes evaluates the reduced log-density and envelope-theorem gradient in two inner gradient calls per request and lifts each marginal draw back to the joint space in one call. Layer 1 operates as a standalone black-box sampler combining multi-start plane-barrier and transverse-score mode discovery (routing constant-Hessian targets to a split-harmonic Gaussian kernel and separated multimodal targets to a tempered multi-chart bridge with Student-$t$ independent Metropolis--Hastings moves), warmup-only conditional-Gaussian and subspace-funnel conditioning, Fisher and plate-shared or block-diagonal-plus-low-rank preconditioning, bounded soft-randomized within-orbit adaptive leapfrog NUTS with frozen post-warmup plans, and a runtime output-contract gate separating sample batches from randomized quasi-Monte Carlo integral estimates. Companion formalization checks 327 comparator theorems across 16 Lean 4 specifications (777 audited declarations under standard axioms, zero unfinished proofs) alongside 16 compiled compiler-IR verification units with 19/19 rejected mutation controls. Across 40 single- and four-threaded core and PosteriorDB benchmarks (320 runs), white-box Cascade reaches 320/320 diagnostic clean runs ($hat(R) <= 1.05$, zero divergences; 313/320 at $hat(R) <= 1.01$), a $5.61 times$ median Bias-ESS gain over nutpie (winning 32/40), and $20.66 times$ median Bias-ESS/s (winning 37/40); black-box Cascade reaches 314/320 clean runs ($4.67 times$ Bias-ESS, $5.21 times$ Bias-ESS/s over nutpie). Across 14 applied and Bayesian neural network models, white-box Cascade passes all 14 reliability screens, while black-box Cascade exposes clear failure boundaries on centered sparse shrinkage priors and silent concentration in a single posterior basin on regime-switching hidden Markov models.
  ],
  keywords: (
    "Bayesian computation",
    "Hamiltonian Monte Carlo",
    "automated reparameterization",
    "conditional-Gaussian marginalization",
    "sparse Hessian coloring",
    "adaptive preconditioning",
    "formal verification",
  ),
  bib-path: "/23-cascade-v06/manuscript/references.bib",
)

#let EE = math.bb("E")
#let RR = math.bb("R")
#let NN = math.bb("N")
#let Var = math.op("Var")
#let Cov = math.op("Cov")
#let diag = math.op("diag")
#let tr = math.op("tr")
#let tab(body) = {
  set text(size: 8.0pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 3.5pt, y: 3.2pt))
  body
}

= Introduction

Applied Bayesian workflows need posterior samplers that work across irregular geometries without manual reparameterization of every model @gelman2020workflow. Under the PAD taxonomy of Bürkner, Scholz, and Radev @buerkner2023pad, a posterior approximator is a triple $A = (cal(A), cal(I), cal(H))$ combining an algorithm $cal(A)$, a software implementation $cal(I)$, and hyperparameters $cal(H)$. Sampling failures arise in all three parts. Global Euclidean mass matrices struggle when curvature varies across space. Black-box log-density oracles hide hierarchical structure already written in the model source. Output interfaces can mix dependent variance-reduction draws with standard Markov chain samples, and executable code can drift from the mathematical conditions proved on paper.

Consider a 199-dimensional measurement-error model with 180 conditionally Gaussian latent variables. A black-box Hamiltonian Monte Carlo (HMC) sampler must integrate 199 coupled coordinates even though 180 of them integrate out analytically given the remaining 19 parameters. Evaluating the reduced Schur marginal through a first-order interface such as BridgeStan @roualdes2023bridgestan (without second-order automatic differentiation) naively requires two-pass finite-difference Hessian-vector products (HVPs). With one Hessian color class and three precision-parent hyperparameters, naive finite-difference evaluation takes 2 baseline calls at $(u, 0)$ and $(u, w^*)$, 2 calls for the color HVP, and 2 perturbations of each of the 3 precision parents at 2 gradient calls each, for $2 + 2 + 2 times 3 times 2 = 16$ inner gradient passes per reduced request. That multiplier erodes wall-clock efficiency even after removing 90% of the parameter space.

We present *Cascade*, a two-layer Bayesian inference method implemented in the open-source Rust library Numenomics. Cascade separates white-box structural program analysis from black-box adaptive inference and states its mathematical, software, and empirical boundaries explicitly:

+ *Layer-2 white-box structural program analysis.* When a Stan program's middle intermediate representation (MIR) and data are supplied, Cascade lowers the program into a front-end-agnostic dependency graph with additive factor splitting, shadowing and mutation guards, conservative handling of overloaded functions, and side-effect tracking. After peeling leading invertible affine maps ($u = A z + b$), Layer 2 attempts exact conditional-Gaussian Schur or Woodbury marginalization and falls back to Kahn-ordered @kahn1962topological lower-triangular non-centering (covering nested hierarchies, Regularized Horseshoe priors @piironen2017sparsity, and bivariate Cholesky blocks). On screened diagonal conditional-Gaussian blocks, pairing deterministic bit-plane and Rademacher probes with grouped symbolic precision tapes evaluates the reduced log-density and envelope-theorem gradient in two inner gradient calls per request and lifts each marginal draw back to the joint space in one call.
+ *Layer-1 black-box adaptive inference.* When no program graph is supplied or Layer 2 declines, Layer 1 runs multi-start L-BFGS scouting with 3-point clustering, separating-hyperplane barrier checks, annular-ridge saddle restarts, plane-peak promotion, and transverse-score mode discovery. It routes constant-Hessian targets to a split-harmonic Gaussian kernel, separated multimodal targets to a tempered multi-chart bridge with conservative-$nu$ Student-$t$ independent Metropolis--Hastings (IMH) moves, and remaining targets to bounded adaptive-leapfrog NUTS. Warmup combines black-box conditional-Gaussian transport and affine-equivariant subspace funnel flattening with draw-and-gradient Fisher @seyboldt2026fisher, plate-shared, and block-diagonal-plus-low-rank preconditioning, bounded soft-randomized within-orbit adaptive leapfrog NUTS (WALNUTS) @bourabee2026walnuts, and evidence-gated smooth fast paths. All adaptation freezes before production.
+ *Explicit runtime output-contract separation.* A runtime gate isolates the default sample-batch contract (MCMC chains and exact conditional-Gaussian lifts) from an opt-in integral-estimation contract (frozen two-round defensive importance sampling over XOR digital-shift Sobol nets @joe2008sobol @dick2010digital with antithetic pairs).
+ *Mechanized verification and explicit trust boundaries.* Exact real, measure-theoretic, finite-type, and bit-vector results are checked in Lean 4 across 16 comparator specifications (327 theorems; 777 audited declarations under standard axioms only, zero unfinished proofs). Sixteen compiled compiler-IR verification units check discrete control predicates directly on Rust compiler IR with 19/19 rejected mutation controls and 9 undefined-behavior tests under Miri. Invariance of the production weighted WALNUTS tree is derived under finite-trial rerooting assumptions matching Bou-Rabee et al. @bourabee2026walnuts, with remaining floating-point and asymmetric nonfinite-trial gaps stated explicitly.
+ *Metered evaluation across 34 benchmark models.* We evaluate white-box and black-box Cascade on 20 core and PosteriorDB @magnusson2025posteriordb targets (single- and four-threaded lanes, 8 seeds each), 7 compute-bound textbook models @gelman2020workflow @mcelreath2020rethinking @gelman2020ros (4 seeds each), and 7 applied and Bayesian neural network (BNN) models (8 seeds each) with zero quarantined shards and zero calibration-drift violations. We compare against CmdStan (diagonal, dense, and Pathfinder @zhang2022pathfinder), nutpie, BlackJAX (NUTS and Tempered SMC), NumPyro, and walnutpie, keeping white-box and black-box contracts distinct, reporting ordinary bulk and tail ESS alongside split-reference Bias-ESS, separating $hat(R) <= 1.05$ from $hat(R) <= 1.01$, and documenting every failure mode.

= Related Work

== Adaptive HMC, Fisher preconditioning, and local step sizes

Dynamic-trajectory HMC via the No-U-Turn Sampler (NUTS) @hoffman2014nuts @betancourt2017conceptual, as implemented in Stan @carpenter2017stan, adapts a global step size by dual averaging and fits a diagonal or dense mass matrix from warmup position variances. Position covariance ignores gradient vectors already evaluated at every leapfrog step. Seyboldt, Carlson, and Carpenter @seyboldt2026fisher minimize the Fisher divergence between the preconditioned posterior and a standard normal distribution, obtaining closed-form diagonal, dense, and diagonal-plus-low-rank estimators implemented in nutpie @seyboldt2025nutpie. Cascade adopts this draw-and-gradient Fisher geometric-mean formulation and extends it with coherence-gated subspace updates, exchangeable plate-shared block metrics, and block-diagonal-plus-low-rank operators at higher dimensions.

When curvature varies steeply across the typical set, as in Neal's funnel @neal2003slice @betancourt2015hamiltonian, any single global step size forces a trade-off between divergences in narrow necks and slow movement in wide regions. Riemannian Manifold HMC @girolami2011rmhmc uses position-dependent metrics at the cost of higher-order derivatives and implicit integrators. Bou-Rabee, Carpenter, Kleppe, and Liu @bourabee2026walnuts introduced WALNUTS, which selects dyadic local step sizes along each orbit while maintaining reversibility via level-selection weights (implemented in C++ in walnutpie @walnutpie2026). Other adaptive HMC and Langevin samplers target accelerator parallelism or non-reversible dynamics, including ChEES-HMC @hoffman2021chees, MEADS @hoffman2022meads, MALT @rioudurand2023malt, MCLMC @robnik2024mclmc, and MAMS @robnik2025mams, across JAX libraries such as NumPyro @phan2019numpyro and BlackJAX @cabezas2024blackjax. Quasi-Newton variational methods such as Pathfinder @zhang2022pathfinder provide fast Gaussian approximations and serve as standalone baselines. Cascade focuses on CPU inference where Layer 2 removes algebraic funnels first, Layer 1 removes affine-obscured black-box funnels during warmup, and bounded WALNUTS handles residual curvature variation.

== Automated reparameterization and conditional-Gaussian marginalization

Centered and non-centered parameterizations mix well in complementary data regimes @papaspiliopoulos2007general @yu2011center, and heavy-tailed shrinkage priors such as the Regularized (Finnish) Horseshoe @piironen2017sparsity create multi-level scale couplings that stall centered HMC. Black-box conditioning methods learn monotone transport maps @parno2018transport or neural normalizing flows (NeuTra @hoffman2019neutra) from pilot draws, paying variational fitting costs that can still under-cover sharp necks. White-box methods inspect the probabilistic program itself: VIP @gorinova2020automatic tunes a continuous partial-centering family via variational inference, while Baudart et al. @baudart2021compiling showed that the Stan compiler's MIR supports compilation across probabilistic backends. Cascade lowers the Stan MIR into a front-end-agnostic dependency graph to build exact non-centering bijections with analytical vector--Jacobian product (VJP) pullbacks and no variational loop. When no program graph is available, Layer 1 uses algebraic score-subspace intersection and canonical-correlation funnel discovery to build frozen, bounded transports without neural training.

For latent Gaussian models, deterministic marginalization removes latent coordinates altogether. INLA @rue2009inla and TMB @kristensen2016tmb combine sparse precision matrices with Laplace approximations, and Margossian et al. @margossian2020hamiltonian embedded adjoint-differentiated Laplace approximations inside Stan's HMC. Closest to our marginalization pass are automatic marginalization systems for MCMC: Lai, Burroni, Guan, and Sheldon @lai2023marginalized extract graphical structure from probabilistic programs to marginalize discrete and conjugate Gaussian variables inside HMC, and Lai, Domke, and Sheldon @lai2024mixed derive $O(N)$ marginalized HMC for linear mixed-effects models in NumPyro. Both systems run inside generative probabilistic programming languages with direct symbolic access to factor matrices, forward-pass automatic differentiation through the marginal likelihood, and closed-form conditional reconstruction. Cascade instead targets compiled imperative Stan programs exposed only through a first-order oracle (BridgeStan @roualdes2023bridgestan). It supports arbitrary smooth nonlinear dependencies on retained core coordinates while requiring zero-opaque quadratic structure on the eliminated block, combining distance-2 Curtis--Powell--Reid (CPR) sparse Hessian coloring @curtis1974estimation @powell1979estimation @gebremedhin2005what, deterministic bit-plane and Rademacher probes, grouped symbolic diagonal precision tapes @griewank2008evaluating, Woodbury regression collapse, and exact conditional Gaussian lifting.

== Multimodal exploration, variance reduction, and output contracts

Gradient-based Markov chains cross separated energy barriers slowly @yao2022stacking. Sequential Monte Carlo (SMC) samplers @delmoral2006smc @chopin2020smc, non-reversible parallel tempering (NRPT) with deterministic even-odd swaps @syed2022nrpt @surjanovic2022varpt, tail-lightening variable transforms @johnson2012variable, and adaptive multimodal MCMC @pompe2020multimodal address multimodality and heavy tails, while defensive mixture proposals bound importance weight ratios under tail domination @owen2000safe.

For posterior expectations and normalizing constants, independent Monte Carlo achieves $O(1/N)$ variance ($O(N^(-1/2))$ standard error). Randomized quasi-Monte Carlo (RQMC) with scrambled or digitally shifted Sobol nets @owen1995randomly @owen1997scrambled @joe2008sobol @dick2010digital @owen2017rhalton, Sequential Quasi-Monte Carlo @gerber2015sqmc, antithetic coupling @craiu2005antithetic, and zero-variance Stein control variates @mira2013zv @oates2017control can cut variance below $O(1/N)$ for smooth integrands (whereas antithetic coupling on nonsmooth or non-monotone integrands may reduce only the leading constant). Because dependent RQMC points and antithetic pairs break standard i.i.d. and Markov-chain sample assumptions, Cascade isolates them behind a runtime output-contract gate and reports descriptive Pareto-smoothed importance sampling diagnostics @vehtari2024psis.

== Mechanized verification and empirical evaluation

Interactive theorem proving in Lean 4 @demoura2021lean4 with Mathlib @mathlib2020lean and Coq's MathComp-Analysis @affeldt2023measure supports mechanized reasoning about probability and numerical algorithms. Tassarotti and Tristan @tassarotti2023verified verified density compilation for a Stan subset in Coq (ProbCompCert), and Bagnall and Stewart @bagnall2019certifying mechanized generalization bounds (MLCert). To reduce drift between paper proofs and executable code, Cascade follows translation-validation and verify-the-checker principles @pnueli1998translation @necula2000translation: discrete control predicates are checked directly on compiled Rust compiler IR (complementing Aeneas @ho2022aeneas, Verus @lattuada2023verus, and Kani @vanhattum2022verifying), audited with mutation-based negative controls @jain2020mcoq, and tested under an undefined-behavior interpreter (Miri @miri2025 @jung2020stacked).

Our implementation calls Stan Math @carpenter2015stanmath via BridgeStan @roualdes2023bridgestan and generates deterministic parallel streams with counter-based Philox-4x32 @salmon2011parallel. Our empirical protocol draws on rank-normalized split-$hat(R)$ and bulk/tail ESS @vehtari2021rank, PosteriorDB @magnusson2025posteriordb, large-scale diagnostic and benchmark studies @modrak2025sbc @sountsov2024modern @blessing2024beyond, and earlier Bayesian workflow studies @scholz2025prediction @scholz2023misspecification. Nested $hat(R)$ @margossian2025nested addresses many-short-chain regimes; our benchmarks run four chains per replicate and evaluate folded rank-normalized split-$hat(R)$ alongside split-reference functional risk.

= Methodology

== Two-layer composition and notation

Let $tilde(p)(z) = exp(ell(z))$ be an unnormalized posterior density on $RR^D$ with finite positive normalizing constant $Z = integral_(RR^D) tilde(p)(z) dif z$ and normalized posterior $p(z) = tilde(p)(z) / Z$. Throughout the paper we fix non-overlapping notation:
- $D$ is the original model dimension (input oracle space $RR^D$), and $d <= D$ is the sampling dimension entering Layer 1 ($d = D$ without marginalization; $d = d_u$ when $d_w = D - d_u$ coordinates are integrated out).
- $pi$ denotes the circle constant exclusively, and $nu$ denotes either the unnormalized Boltzmann measure on phase space $(z, p) in RR^d times RR^d$ (Section 3.3.3) or Student-$t$ degrees of freedom (Section 3.3.1), clear from context.
- $b in RR^D$ denotes an affine translation in $u = A z + b$, while $delta > 0$ denotes the WALNUTS energy-error tolerance.
- $C$ is the number of parallel chains, $n_"warm"$ the per-chain warmup transition count, $N_"pool"$ the pooled warmup draw count used for metric fitting, $N_"draw"$ the post-warmup draws per chain, and $N_"tot" = C N_"draw"$ the pooled post-warmup draw count (4,000 in our benchmarks).
- $G in RR^(d times d)$ is an invertible congruence factor in the preconditioning metric, specializing to $G = S^(1/2) L_"blk"$ with positive diagonal $S$.

Cascade takes a first-order oracle returning $(ell(z), nabla ell(z))$, an optional program dependency graph lowered from Stan MIR, a run configuration, and an output contract. @fig:arch shows the execution flow.

#figure(
  image("../results/fig_architecture.pdf", width: 100%),
  caption: [Two-layer architecture and execution flow of Cascade. When a program dependency graph is supplied, Layer 2 peels affine maps ($u = A z + b$), attempts checked conditional-Gaussian Schur or Woodbury collapse (evaluating the reduced target in 2 inner gradient calls on the symbolic diagonal route), and falls back to Kahn-ordered hierarchical non-centering ($T_1$). Layer 1 runs multi-start scouting with plane-barrier and transverse-score mode discovery, delegates constant-Hessian targets to a split-harmonic Gaussian kernel or multimodal targets to a tempered multi-chart bridge with Student-$t$ IMH moves, and otherwise runs geometric warmup (conditional-Gaussian transport, subspace-funnel flattening, and Fisher or plate-shared / block-low-rank preconditioning) followed by frozen parallel production chains. A runtime output-contract gate separates posterior sample batches from opt-in integral estimates.],
) <fig:arch>

When a program graph is supplied, Layer 2 transforms the target before Layer 1 starts; otherwise, or when structural admission declines, the raw oracle enters Layer 1 directly. All adaptation state (mass matrices, step sizes, WALNUTS halving caps, and any Layer-1 transport) is fitted during warmup on dedicated Philox substreams and frozen before production. Production chains draw from independent Philox substreams conditional on this frozen warmup plan (and a shared evaluation budget when capped); they are neither unconditionally independent nor initialized at exact stationarity.

== Layer 2: White-box structural program analysis

=== Sound Stan MIR lowering and dependency graph construction

When a Stan program's MIR and data are supplied, Cascade lowers the program into a front-end-agnostic dependency graph using DAG-memoized expression lifting so shared subexpressions are traversed once rather than expanded exponentially. Five soundness guards protect lowering against misrepresenting imperative Stan semantics:
+ *Additive factor splitting.* Because target log-densities sum over independent terms, Cascade splits additive summands in `target +=` statements into separate factor nodes. A non-quadratic or opaque summand disqualifies only the parameters it touches, leaving clean conditional-Gaussian or hierarchical factors elsewhere in the program intact.
+ *Intervening mutation and shadowing guards.* Variable bindings track writes across statement order. Any intervening mutation to a source variable, any non-identity Stan parameter transform (`<offset=...>`, `<multiplier=...>`), or any nested local `Decl` that shadows an outer identifier within a block invalidates unsafe hoisting while preserving outer bindings outside the block.
+ *Conservative overloaded-function analysis.* User-defined functions with multiple overloaded signatures are marked `Ambiguous` rather than guessed, preventing mis-inlining when argument types differ.
+ *Target side-effect tracking (`_lp`).* Expressions and functions ending in `_lp` (or transitively invoking `_lp`, ambiguous, or unknown callees) are tracked as potentially mutating `target`, blocking dead-code elimination or reordering across target side effects.
+ *Mixture flags and loop caps.* The lifter records log-sum-exp mixture flags and enforces an expression-size cap on recursive loops (such as hidden Markov model forward recursions) so lowering stays bounded in time and memory.

Layer 2 applies three structural stages in fixed order: *affine peeling* first, *exact conditional-Gaussian marginalization* (Schur or Woodbury collapse, with funnels disabled) second, and *Kahn-ordered hierarchical non-centering* as fallback whenever marginalization declines.

=== Affine peeling and Kahn-ordered hierarchical non-centering

Models and benchmark harnesses can wrap parameters inside an invertible affine map $u = A z + b$ ($A in RR^(D times D)$ nonsingular, $b in RR^D$) that hides axis-aligned conditional structure. Affine peeling detects and inverts this map to expose $u$ with peeled log-density
$ ell_"peel" (u) = ell(A^(-1)(u - b)) - log |det A|. $ <eq:peel>

When marginalization declines, the non-centering stage traverses the peeled dependency graph in Kahn topological order @kahn1962topological and extracts a set $cal(E) subset.eq {1, dots, D}$ of uniquely assigned acyclic scale--location children:
$ u_c = mu_c (u_("pa"(c))) + exp(phi_c (u_("pa"(c)))) dot v_c quad (c in cal(E)), wide u_i = v_i quad (i in.not cal(E)), $ <eq:funnel>
where every parent in $"pa"(c)$ precedes $c$ in topological order and each $mu_c, phi_c : RR^(|"pa"(c)|) -> RR$ is globally $C^1$ and finite on $RR^(|"pa"(c)|)$ (compiled into reverse-mode scalar tapes). Defining $T_1 : v |-> u$ recursively via @eq:funnel and $T_0^(-1) : u |-> z = A^(-1)(u - b)$, the composite map $T = T_0^(-1) compose T_1$ maps sampling coordinates $v in RR^D$ back to original oracle coordinates $z in RR^D$. An optional Stage-1 partial non-centering hook can also adjust centering weights $(alpha_c in [0, 1])$ once initial warmup draws reveal likelihood informativeness.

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

To evaluate $nabla_v ell_"pull" (v)$ in one oracle call, Cascade computes $g_z = nabla ell(z)$ at $z = T(v)$, forms the peeled adjoint $g_u = A^(-top) g_z$, and sweeps $c in cal(E)$ in reverse topological order: it sets $(nabla_v ell_"pull")_c = g_(u,c) exp(phi_c)$ and accumulates $g_(u,c) nabla mu_c + [1 + g_(u,c)(u_c - mu_c)] nabla phi_c$ onto parent adjoints, where $+1$ differentiates the log-Jacobian $phi_c$.

A key hierarchical case handled by non-centering is the Regularized (Finnish) Horseshoe @piironen2017sparsity with global scale $tau > 0$, local scales $lambda_j > 0$, and slab scale $c > 0$. Setting $a = log c^2$ and $b_j = 2(log tau + log lambda_j)$, the effective log-scale is
$ phi_j = 1/2 [ min(a, b_j) - log(1 + exp(-|a - b_j|)) ], $ <eq:horseshoe_phi>
with variance $exp(2 phi_j) = (c^(-2) + (tau lambda_j)^(-2))^(-1)$. Under $beta_j = exp(phi_j) v_j$, @eq:pullback cancels the conditional Gaussian prior scale $-phi_j$ against $+phi_j$, leaving $-sum_j v_j^2 / 2$ up to constants while keeping likelihood coupling and hyperpriors on $(tau, lambda_j, c)$ intact.

=== Exact conditional-Gaussian Schur and Woodbury marginalization

Partition peeled coordinates $u_"peel" in RR^D$ into core coordinates $u in RR^(d_u)$ ($d = d_u >= 1$) and an eliminated block $w in RR^(d_w)$ ($d_u + d_w = D$). Write $g_W (u, w) := nabla_w ell_"peel" (u, w)$. Whenever $ell_"peel" (u, w)$ is strictly quadratic in $w$ across $RR^(d_w)$ with symmetric positive-definite conditional precision $H(u) = -nabla_(w w)^2 ell_"peel" (u, w) succ 0$ and $C^1$ coefficients,
$ ell_"peel" (u, w) = ell_"peel" (u, 0) + g_W (u, 0)^top w - 1/2 w^top H(u) w, $ <eq:quad>
completing the square integrates $w$ out analytically to give the exact marginal log-density
$ ell_"marg" (u) = ell_"peel" (u, w^*(u)) + d_w/2 log(2 pi) - 1/2 log det H(u), wide w^*(u) = H(u)^(-1) g_W (u, 0). $ <eq:schur>

#proposition(title: "Envelope differentiation and grouped-diagonal gradient for the Schur marginal")[
  Fix $u_0 in RR^(d_u)$ and a coordinate direction $e_j$, and let $u(t) = u_0 + t e_j$. Assume $H(u(t))$ is symmetric positive definite and differentiable at $t = 0$, $ell_"peel" (u(t), 0)$ and $g_W (u(t), 0)$ are differentiable at $t = 0$, and $w^*(u(t))$ is differentiable at $t = 0$ with $H(u_0) w^*(u_0) = g_W (u_0, 0)$. Writing $partial_j ell_"peel" (u, w)$ for the partial derivative with respect to $u_j$ holding $w$ fixed:
  (i) the implicit derivative $(dif w^*) / (dif t)$ cancels, and Jacobi's identity gives
  $ partial_j ell_"marg" (u_0) = partial_j ell_"peel" (u_0, w^*(u_0)) - 1/2 tr(H(u_0)^(-1) partial_j H(u_0)); $ <eq:envelope>
  (ii) if $H(u) = diag(H_1 (u), dots, H_(d_w)(u))$ has positive differentiable group expressions $h_g (u)$ of multiplicities $m_g$ ($sum_g m_g = d_w$), then
  $ -1/2 partial_j log det H(u_0) = -1/2 sum_g m_g (partial_j h_g (u_0)) / (h_g (u_0)). $ <eq:grouped_diag>
]

#proof[
  Differentiating $ell_"peel" (u(t), w^*(u(t)))$ at $t = 0$ yields $partial_j ell_"peel" (u_0, w^*(u_0)) + nabla_w ell_"peel" (u_0, w^*(u_0))^top (dif w^*) / (dif t)$. From @eq:quad and symmetry of $H(u_0)$, $nabla_w ell_"peel" (u_0, w^*(u_0)) = g_W (u_0, 0) - H(u_0) w^*(u_0) = 0$. Applying $dif log det H = tr(H^(-1) dif H)$ to $-1/2 log det H(u(t))$ gives @eq:envelope. For grouped diagonal precisions, $log det H(u) = sum_g m_g log h_g (u)$, giving @eq:grouped_diag.
]

Given any marginal draw $u$ and independent $xi ~ cal(N)(0, I_(d_w))$, stochastic conditional lifting
$ w = w^*(u) + L(u)^(-top) xi, wide H(u) = L(u) L(u)^top, $ <eq:lift>
reconstructs exact joint posterior draws whenever $u$ follows the exact marginal, preserving serial dependence across core MCMC draws.

*Woodbury linear-regression collapse (`WoodburyCollapsedTarget`).* In high-dimensional linear regression with $N$ Gaussian observations and $P$ conditionally Gaussian coefficients ($N < P <= 256$), the conditional precision has diagonal-plus-low-rank form $H(u) = D(u)^(-1) + X^top Sigma(u)^(-1) X$, where $D(u)$ and $Sigma(u)$ are positive diagonal and $X in RR^(N times P)$ is the design matrix. Factoring the $N times N$ matrix $M(u) = Sigma(u) + X D(u) X^top = L_M L_M^top$ via the Woodbury identity and matrix determinant lemma yields
$ H(u)^(-1) = D - D X^top M^(-1) X D, wide log det H(u) = log det M - log det D - log det Sigma $ <eq:woodbury>
in $O(N^2 P + N^3)$ time per evaluation instead of $O(P^3)$. Exact stochastic leaf reconstruction draws $xi_1 ~ cal(N)(0, D)$ and $xi_2 ~ cal(N)(0, Sigma)$ and solves only the $N times N$ Cholesky system $L_M$ to sample $w | u$ without forming $H(u)^(-1)$ densely.

*Setup probing, two-gradient evaluation, and stationarity certification.* Because $g_W (u, w) = g_W (u, 0) - H(u) w$ is affine in $w$, any probe vector $v$ satisfies the unit-step gradient secant identity
$ H(u) v = g_W (u, 0) - g_W (u, v) $ <eq:secant>
in exact real arithmetic. At setup on diagonal blocks ($d_w >= 4$, $2 d_w >= D$, $d_u >= 1$, at most four precision parents), Cascade checks the extracted symbolic diagonal precision against @eq:secant along deterministic non-constant probes: bit-plane $plus.minus 1$ vectors for $k = 0, dots, min(ceil(log_2 d_w), 8) - 1$ (guaranteeing that for all $d_w <= 256$, every distinct coordinate pair $(i, j)$ disagrees on at least one probe and therefore catches hidden graph-Laplacian coupling $(e_i - e_j)(e_i - e_j)^top$) plus one deterministic splitmix64 Rademacher vector for $d_w >= 3$. Each probe is screened against a $10^(-7)$ relative tolerance.

Once symbolic diagonal precision passes setup screening, sampling requests issue no secant probes. Each reduced value-and-gradient request calls the inner oracle twice: at $(u, 0)$ to read $g_W (u, 0)$ and solve $w^* = H(u)^(-1) g_W (u, 0)$, and at $(u, w^*)$ to read $ell_"peel" (u, w^*)$ and $partial_j ell_"peel" (u, w^*)$, adding the reverse-mode tape gradient of @eq:grouped_diag at $O(d_w)$ arithmetic cost. Each conditional lift @eq:lift needs one inner gradient call at $(u, 0)$. On constant-precision blocks without symbolic activation across $K$ CPR colors, each reduced request costs $2 + K$ inner gradients and each lift costs $1 + K$; general non-default blocks finite-difference $-1/2 log det H(u)$ across declared precision parents.

*Numerical screening and failure policy.* During sampling, Cascade monitors conditional-mode stationarity with an $h_"max"$-scaled floating-point certificate:
$ ||nabla_w ell_"peel" (u, w^*)||_infinity <= 10^(-3) (1 + ||g_W (u, 0)||_infinity) + epsilon_"mach" dot 10^4 dot h_"max" (1 + ||u||_infinity + ||x^*||_infinity), $ <eq:stat_cert>
where $h_"max"$ is the largest precision magnitude and $epsilon_"mach"$ is IEEE-754 double machine epsilon. Scaling the roundoff term by $h_"max"$ prevents extreme funnel points ($h_"max" tilde 10^(13)$ after affine peeling) from tripping false structural alarms while rejecting genuine quadratic mismatches at moderate curvature. Three compiled-IR predicates verify zero-opaque flags, dimension partition ($d_w <= 4096$), and pairwise CPR color conflicts; caller rules enforce $2 d_w >= D$ and precision-parent limits. A preflight affordability check precedes setup probes, runtime stationarity or recovery faults discard the Schur run and fall back to non-centering or abstention, and conditional lifting reserves its full evaluation cost atomically, clearing the batch on failure rather than silently truncating draws.

#algorithm(title: "Layer-2 White-Box Structural Program Analysis")[
  *Input:* First-order oracle $(ell, nabla ell)$ on $RR^D$, lowered program dependency graph, run configuration.
  *Output:* Transformed target on $RR^d$ (and optional conditional lift specification) passed to Layer 1.
  + Lower Stan MIR and data into a DAG-memoized dependency graph with additive factor splitting, mutation/shadowing guards, conservative `Ambiguous` overload handling, and `_lp` side-effect tracking.
  + *Affine peeling:* Detect and invert leading affine maps $u = A z + b$ via @eq:peel.
  + *Conditional-Gaussian marginalization (tried first, funnels disabled):* Check structural rules and IR-verified admission predicates. Attempt `WoodburyCollapsedTarget` @eq:woodbury for eligible $N < P <= 256$ regression blocks, or Schur collapse @eq:schur screened via bit-plane $plus.minus 1$ and Rademacher secant probes @eq:secant.
    - On symbolic diagonal admission, evaluate reduced requests in 2 inner gradients via @eq:envelope and @eq:grouped_diag, monitor the $h_"max"$-scaled stationarity certificate @eq:stat_cert, and lift draws in 1 inner gradient via @eq:lift. Discard and fall back or abstain on numerical or lift faults.
  + *Hierarchical non-centering fallback:* If marginalization declines, extract Kahn-ordered edges @eq:funnel, compile reverse-mode scalar tapes, and pass @eq:pullback to Layer 1.
]

== Layer 1: Black-box adaptive inference

=== Multi-start scouting, multimodal discovery, and delegated kernels

Raw peak density $ell(hat(z)_m)$ favors narrow funnel spikes with negligible posterior mass. The analytic Laplace log-evidence at a mode $hat(z)_m$ with local precision $H_m = -nabla^2 ell(hat(z)_m) succ 0$,
$ cal(L)_m = ell(hat(z)_m) + d/2 log(2 pi) - 1/2 log det(H_m), $ <eq:laplace>
motivates volume-adjusted basin scoring, though @eq:laplace is exact for Gaussians and is not a general lower bound:

#proposition(title: "Exact Gaussian invariance and non-Gaussian overestimation of the Laplace score")[
  (i) For $tilde(p)(z) = Z (2 pi)^(-d/2) (det Sigma)^(-1/2) exp(-1/2 (z - mu)^top Sigma^(-1) (z - mu))$ with $Sigma succ 0$ and $Z > 0$, evaluating @eq:laplace at $hat(z) = mu$ and $H = Sigma^(-1)$ gives $cal(L) = log Z$, invariant to $Sigma$.
  (ii) For general densities, @eq:laplace is not a lower bound on $log Z$: for $ell(x) = -x^2/2 - x^4$ on $RR$, $x = 0$ is the strict mode with $H = -ell''(0) = 1$ and $0 < Z < sqrt(2 pi)$, so $cal(L) = 1/2 log(2 pi) > log Z$.
]

#proof[
  For (i), $ell(mu) = log Z - (d/2) log(2 pi) - (1/2) log det Sigma$ cancels $-1/2 log det H = 1/2 log det Sigma$. For (ii), $ell'(x) = -x - 4 x^3 = 0$ uniquely at $x = 0$ with $ell''(0) = -1$; since $ell(x) < -x^2/2$ for all $x != 0$, $0 < Z < sqrt(2 pi)$ and $log Z < 1/2 log(2 pi) = cal(L)$.
]

*Multi-start scout and multimodal discovery.* Layer 1 launches parallel dispersed L-BFGS scouts ($n_"starts" = 16$ for $d <= 64$, $12$ for $65 <= d <= 128$, and $8$ for $d > 128$, scaled under tight finite warmup budgets) with running diagonal secant scale estimates $s_j in [10^(-2), 10^2]$. Three geometric discovery stages turn raw endpoints into a basin catalog:
+ *3-point clustering, separating-hyperplane barriers, and annular-ridge protection.* Valid endpoints are clustered greedily by scale-normalized distance and a 3-point chord check, followed by constrained ascent on the separating hyperplane orthogonal to the chord between candidate basins. Because every continuous path between two basins crosses the separating hyperplane, $min(ell_a, ell_b) - sup_"plane" ell$ lower-bounds the path barrier when the plane supremum is found (finite-query ascent is a geometric screen rather than a global upper bound). If the chord midpoint sits on a stationary saddle (such as the center of an annular ridge), up to two tangential restarts on the separating hyperplane probe around the saddle so connected curved ridges are not fragmented into fake modes. Conversely, if constrained plane ascent finds a strong third peak between $a$ and $b$, *plane-peak promotion* promotes that point as a new candidate basin.
+ *Transverse-score mode discovery.* When $d <= 32$ and local Cholesky factors $L$ are available at discovered modes, Cascade projects scores orthogonal to the current mode span and launches $plus.minus$ ascents along dominant residual transverse directions from the mode centroid, uncovering hidden modes that axis-aligned or isotropic starts miss (such as rotated elliptical mixtures).
+ *Entropy-adjusted probe scoring and dead-trap pruning.* At each anchor $(hat(z), s)$, Cascade draws $k_"probes" = min(max(d, 8), 24)$ common random standard-normal vectors $zeta_r ~ cal(N)(0, I_d)$ and evaluates
  $ hat(cal(E))_m = 1/(k_"valid") sum_(r in "valid") ell(hat(z) + m s dot.o zeta_r) + sum_(j=1)^d log(m s_j) + d/2 (log(2 pi) + 1) $ <eq:probe_score>
  at $m in {1.0, 0.35}$, retaining the higher finite score with at least $floor(k_"probes"/2)$ finite probes (fallback: analytic diagonal Laplace). Basins trailing the leading score by more than $max(15, 0.35 d)$ nats (checked by an IR-verified integer-millinat predicate) are pruned as spurious traps, and surviving weights are normalized via softmax clipped at $-50$ nats.

*Delegated Layer-1 routing.* Before running adaptive HMC, Layer 1 checks two specialized kernels:
+ *Tempered multi-chart bridge (`MultiChartBridge`):* Triggered when $d <= 96$, at least two surviving basins have comparable mass and a separating barrier exceeding the merge threshold (2.0 nats on the separating hyperplane, with post-pruning protection against dead-trap clutter). Scout basins hand off directly into `MultiChartBridge`, reusing local inverse-Hessian Cholesky factors $L_j$ at zero extra evaluations. Each mode chart $T_j (z) = c_j + L_j F_j (z)$ applies a $C^2$ Johnson--Geyer radial tail map $F_j$ @johnson2012variable alongside one broad defensive chart (weight floored at $[2(B+1)]^(-1)$) to define a mixture reference $q = sum_j w_j q_j$ and residual $R(x) = ell(x) - log q(x)$. The tempered joint $Pi_beta (j, z) prop w_j phi(z) exp(beta R(T_j (z)))$ is exact at $beta = 0$ and has $x$-marginal $p$ at $beta = 1$. Cascade builds an adaptive deterministic even-odd (DEO) ladder @syed2022nrpt $0 = beta_0 < dots < beta_M = 1$ with $M >= 2$ (allowing a lightweight $M = 2$ two-rung ladder when overlap is high), caches residual evaluations across bit-equivalent cached transitions, and pairs fixed-$z$ chart jumps and within-chart split-harmonic updates with conservative-$nu$ Student-$t$ independent Metropolis--Hastings (IMH) moves (estimating chart tail index $nu$ conservatively and capping $nu$ via the Pareto $hat(k)$ index when $hat(k) > 0.35$). The bridge returns unweighted draws from the $beta = 1$ chain.
+ *Constant-Hessian split-harmonic fast path (`RowMhmc`):* For unimodal targets with $d <= 256$, a 16-evaluation directional central-difference Hessian screen tests curvature constancy. When it passes, Cascade builds a frozen mode-centered diagonal-plus-low-rank harmonic model $U_0 (z) = 1/2 (z - c)^top A (z - c)$ and integrates its flow analytically inside a palindromic Strang splitting $"kick"(h/2) compose "harmonic"(h) compose "kick"(h/2)$ on the residual potential $R(z) = -ell(z) - U_0 (z)$. A random-origin Metropolis orbit preserves exact target invariance even when the target is only approximately quadratic; whitening or acceptance failure falls back to adaptive HMC.

=== Black-box geometric conditioning and Fisher preconditioning

When neither delegated kernel applies, Layer 1 runs four-stage synchronized expanding-window warmup across $C$ chains (stage endpoints $floor(n_"warm"/8)$, $3 floor(n_"warm"/8)$, $n_"warm" - floor(n_"warm"/4)$, and $n_"warm"$, checked by an IR-verified predicate; default $n_"warm" = 640$ uncapped). On rough posteriors with at least three raw clusters and $d <= 80$, warmup-only tempered explorers ($beta = 0.25 -> 1$) seed chains into the leading basin before adaptation freezes.

During warmup, Cascade optionally installs frozen, strictly bounded black-box coordinate transports before the final metric fit:
+ *Score-subspace intersection and conditional-Gaussian transport (`CondGaussianTransport`).* Targets in the exponential-precision hierarchical family $ell(x) = q_0 (x) + exp(-2 a^top x) q_1 (x) + f(a^top x)$ (covering rotated and translated hierarchical funnels and unknown-scale linear models) satisfy a universal rank-3 score signature along any line $x(s) = x_0 + s v$: taking second differences along 7 equally spaced points removes the affine term identically, yielding a rank-3 orthogonal projector $P_i$ containing the hidden driver $a$. Intersecting $m >= 3$ accepted lines via $M = sum_i P_i$ recovers $a$ algebraically even if warmup chains never entered the narrow neck. Slicing the conditional score $U^top g(x_0 + a t + U y) = h(t) - P(t) y$ on three equally spaced slices plus an origin probe recovers $(A, B, k, h_0, dots, h_3)$, verifies proportionality and independent-slice residuals, and builds a smooth, exact inverse transport $T(t, z)$ with a smooth $tanh$ log-domain bound $|2 k tilde(t)| <= B = 26 log 2$ (ratio cap $2^(26)$).
+ *Affine-equivariant subspace funnel flattening (`SubspaceFunnel`).* When a target contains scale--location children $U$ driven by an orthogonal direction $v$ through an unknown affine map, positions $x$ and scores $s$ satisfy the noiseless child equation $exp(-phi) (a^top x + c) + exp(phi) (s^top b) = 0$. Cascade discovers $(v, U)$ via canonical correlation, orthogonalizes the frame by Householder QR ($"frame"^top = Q R$, avoiding Gram--Schmidt drift), estimates max-scaled block-norm log-scales ($r >= 2$ avoids 1D zero-crossing spikes), fits the scale law $phi(t) = B tanh((a t + c) / B)$ with Jacobian cap $B = 26 log 2$ via Huber iteratively reweighted least squares (IRLS, resistant to heavy-tailed drivers) plus an optional tempered GLS center refit (weights $exp(-2 phi_"clamped")$), and gates deployment on a 3-fold chronological split of warmup chains: the first half fits, the third quarter selects children, and the final quarter accepts the *actual deployed bounded transform* only if it reduces central scale spread by at least $2 times$.

After any warmup transport is installed and re-equilibrated, Cascade fits the inverse mass matrix from regularized position covariance $C_q succ 0$ and gradient covariance $C_g succ 0$ @seyboldt2026fisher over $N_"pool"$ pooled warmup draws:
- *Diagonal fallback:* Used when diagonal-only mode is requested, $d < 2$, $N_"pool" < 48$, or factorization fails.
- *Regularized dense Fisher SPD:* Active for $d <= min("cap", 200)$ (default cap 100) and $N_"pool" >= max(64, 6 d)$, with
  $ M^(-1) = C_q^(1/2) (C_q^(1/2) C_g C_q^(1/2))^(-1/2) C_q^(1/2). $ <eq:dense_fisher>
- *Plate-shared block metric:* When $d > 100$ and the program graph exposes uniform exchangeable plates of size $K$, Cascade pools across plate replicates to fit a shared block Fisher metric $I_K times.o B$ with $O(K b^2)$ storage and positive definiteness guaranteed by $B succ 0$.
- *Block-diagonal-plus-low-rank (`BdLr`) metric:* Used whenever dense Fisher and plate-shared metrics do not apply and $N_"pool" >= 48$, forming
  $ M^(-1) = S^(1/2) L_"blk" [I_d + U diag(lambda - 1) U^top] L_"blk"^top S^(1/2), $ <eq:bdlr>
  where $S$ is positive diagonal, $L_"blk"$ is an invertible block-triangular correlation factor, $U in RR^(d times r)$ has orthonormal columns filtered by coherence with rank bounded by an IR-verified budget $r <= min(r_"max", floor(d/2), floor(N_"pool"/8))$ (returning 0 when $d < 4$ or $N_"pool" < 32$; default cap 36, high-dimensional cap 48), and $lambda in RR_(> 0)^r$ solves the subspace matrix geometric-mean Riccati equation.

#proposition(title: "Positive definiteness and kinetic whitening of the block-congruence metric")[
  Let $G in RR^(d times d)$ be invertible, $U in RR^(d times r)$ have orthonormal columns ($U^top U = I_r$), and $lambda in RR_(> 0)^r$. Define $A = I_d + U diag(lambda - 1) U^top$. Then $A$ and $M^(-1) = G A G^top$ are symmetric positive definite, and at momentum $p = G^(-top) A^(-1/2) z$ the kinetic energy satisfies
  $ 1/2 p^top M^(-1) p = 1/2 ||z||_2^2. $ <eq:bdlr_kinetic>
  Setting $G = S^(1/2) L_"blk"$ with positive diagonal $S$ and invertible $L_"blk"$ yields @eq:bdlr.
]

#proof[
  Write any nonzero $v in RR^d$ as $v = U w + v_perp$ with $U^top v_perp = 0$. Then $v^top A v = ||v_perp||_2^2 + sum_(j=1)^r lambda_j w_j^2 > 0$, so $A succ 0$. Invertibility of $G$ gives $G^top x != 0$ for every $x != 0$, hence $x^top G A G^top x > 0$. Substituting $p = G^(-top) A^(-1/2) z$ gives $p^top G A G^top p = z^top A^(-1/2) A A^(-1/2) z = ||z||_2^2$.
]

=== Bounded soft-randomized WALNUTS, smooth fast paths, and systems execution

Let $(z, p) in RR^d times RR^d$ denote phase space with Hamiltonian $H(z, p) = -ell(z) + 1/2 p^top M^(-1) p$ and momentum flip $R(z, p) = (z, -p)$. Each NUTS macro-step of size $h$ searches dyadic substep levels $k in {0, dots, K}$ ($2^k$ leapfrog substeps of size $h / 2^k$). An IR-verified predicate caps $K$ at 5 when late divergences occur, 4 under uneven depth, and 3 otherwise (intersected with dimension caps). Note that $K$ caps accepted substeps per macro-step at $2^K$, while rejected forward and reverse trials can reach $(2^(K+1) - 1) + (2^K - 1)$ substeps when all trials up to level $K$ are finite.

Rather than the hard energy threshold of @bourabee2026walnuts, Cascade uses a smooth level-acceptance probability
$ a_j (x) = [1 + ((e_j (x)) / delta)^6]^(-1), quad c_j (x) = 1 - a_j (x), $ <eq:soft_walnuts>
for energy error $e_j (x) in RR$ and frozen positive tolerance $delta > 0$. Drawing $k in {0, dots, K}$ sequentially until acceptance (or reaching $K$) defines the capped soft level law
$ p_k (x) = ( product_(j < k) (1 - a_j (x)) ) a_k (x) quad (k < K), wide p_K (x) = product_(j < K) (1 - a_j (x)). $ <eq:level_prob>

#theorem(title: "Continuous-state invariance of a labelled Metropolis kernel using the soft level law")[
  Let $(Omega, cal(F), mu)$ be a measurable space with reference measure $mu$, let $H : Omega -> RR$ be measurable with $H compose R = H$, and let $R$ and each integrator map $Phi_k$ ($k <= K$) be measurable and $mu$-preserving. Assume $T_k = R compose Phi_k$ is involutive ($T_k compose T_k = "id"$) for every $k <= K$, and let $e_j : Omega -> RR$ yield measurable level probabilities $p_k$ via @eq:soft_walnuts and @eq:level_prob with $delta > 0$. Define the transition kernel $P$ on nonnegative measurable extended-real functions $g$ by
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
  Set $P_0 (x) = 1$, $P_k (x) = product_(j < k) (1 - a_j (x))$ for $1 <= k <= K$, and $P_(K+1)(x) = 0$. Then $p_k (x) = P_k (x) - P_(k+1)(x)$ for every $k <= K$, telescoping to $sum_(k=0)^K p_k (x) = 1$. On the positive support, $f_k (x) = exp(-H(x)) p_k (x) alpha_k (x) = min {exp(-H(x)) p_k (x), exp(-H(T_k x)) p_k (T_k x)}$ satisfies $f_k (T_k x) = f_k (x)$ by involutivity of $T_k$; outside it, $f_k (x) = 0 = f_k (T_k x)$. Because $T_k$ preserves $mu$, change of variables gives $integral f_k (x) g(T_k x) mu(dif x) = integral f_k (x) g(x) mu(dif x)$. Summing over $k$ and adding the stay term proves @eq:boltzmann_inv. Parts (iii) and (iv) follow from @eq:soft_walnuts and @eq:level_prob.
]

*Production weighted soft-WALNUTS tree, Stage-3 adaptation, and fast paths.* The production sampler embeds @eq:level_prob inside a recursive multinomial NUTS orbit following Bou-Rabee et al. @bourabee2026walnuts (§§3--4) (full specification in Appendix A.2). Under exact real arithmetic when every dyadic trial along the orbit is finite, time-reversibility gives $e_k (z', -p') = e_k (z, p)$, so Theorem 2(iv) makes each edge log-ratio $log_"rev" - log_"fwd"$ equal $log [(p_k (T_k x)) / (p_k (x))]$, telescoping into the exact orbit Radon--Nikodym ratio under rerooting. Two implementation details lie outside this idealized derivation: skipping an asymmetric nonfinite coarser trial at $j < k$ breaks forward/reverse support symmetry, and IEEE-754 rounding breaks exact involution of $Phi_k$.

Three operational mechanisms govern adaptation and runtime overhead in production:
+ *Reachable Stage-3 WALNUTS and macro-acceptance dual averaging.* Exact pooled warmup statistics track post-midpoint divergences across chains; an IR-verified escalation predicate activates WALNUTS in Stage 3 whenever divergences reach $3$ or a $1\%$ rate (so one stray warmup divergence does not escalate unnecessarily), pairing macro-acceptance dual averaging on $h$ with energy-error targeting on $delta$.
+ *Evidence-gated smooth fast paths.* Two IR-verified predicates remove wasted warmup and micro-step work on genuinely smooth posteriors: an early-warmup exit gate terminates warmup once metric stability, step-size alignment, bounded energy tails, absence of accepted funnels, clean log-density $hat(R)$, and zero late divergences all hold simultaneously; a smooth WALNUTS disable gate falls back to standard single-step leapfrog NUTS whenever Stage 2 and Stage 3 show zero roughness, zero late divergences, even tree depths, and clean energy tails.
+ *Cached subtree velocities and lock-free thread-local evaluation.* NUTS subtree merges cache endpoint velocities $M^(-1) p$ for the generalized no-U-turn check rather than recomputing matrix--vector products at every merge, and per-chain Rayon workers evaluate oracles and transformation scratch buffers through lock-free thread-local state.

#algorithm(title: "Layer-1 Black-Box Adaptive Inference")[
  *Input:* Target oracle $(ell, nabla ell)$ on $RR^d$, chains $C$, draws per chain $N_"draw"$, budget $B_"max"$, root seed $s$.
  *Output:* Production draws $[C][N'][d]$ ($N' <= N_"draw"$) or abstention if $N' < 2$.
  + *Multi-start scouting:* Run parallel L-BFGS scouts; apply 3-point clustering, separating-hyperplane barrier checks with tangential saddle restarts (annular-ridge protection) and plane-peak promotion, transverse-score mode discovery ($d <= 32$), and entropy-adjusted probe scoring @eq:probe_score. Prune dead traps trailing by $> max(15, 0.35 d)$ nats.
  + *Delegated routing:*
    - If separated comparable-mass basins survive ($d <= 96$), hand off directly (reusing local Cholesky factors) to `MultiChartBridge` with adaptive $M >= 2$ DEO ladder, cached residual transitions, and conservative-$nu$ Student-$t$ IMH moves.
    - Else if unimodal ($d <= 256$) and the 16-eval directional Hessian screen passes, delegate to `RowMhmc` (falling back to adaptive HMC on whitening or acceptance failure).
  + *Geometric warmup and preconditioning:* Advance $C$ pooled chains across the four IR-scheduled warmup stages (with tempered explorer seeding when rough and $d <= 80$). Optionally install gated `CondGaussianTransport` or 3-fold-validated `SubspaceFunnel` ($B = 26 log 2$). Fit dense Fisher @eq:dense_fisher, plate-shared $I_K times.o B$, or `BdLr` @eq:bdlr. Escalate to Stage-3 WALNUTS when divergences warrant; apply IR-verified early-exit or smooth-disable fast paths when evidence supports smoothness.
  + *Freeze and sample:* Freeze metric, transform, per-chain step sizes, tolerance $delta$, and halving cap $K$. Run $C$ parallel chains with cached subtree velocities and lock-free thread-local scratch buffers; push draws back to $RR^D$, or abstain if $N' < 2$.
]

== Output contract separation

Cascade separates posterior sampling from numerical integration through an IR-verified runtime output-contract gate:
- *Sample-batch contract (default):* Returns MCMC chains or exact conditional-Gaussian lifts and blocks digital-shift RQMC sequences and antithetic pairs from entering the batch. Returned MCMC chains retain within-chain autocorrelation and share a frozen warmup plan.
- *Integral-estimation contract (opt-in):* Fits a frozen two-round defensive mixture proposal $q$ combining a regularized pilot Gaussian with a heavy-tailed Student-$t$ component (3 degrees of freedom, scale multiplier 2.5, validation-selected weight $alpha in {0.02, 0.05, 0.12}$ bounded away from zero) @owen2000safe. Round 2 evaluates $R_0 = 8$ independent XOR digital-shift Sobol nets @joe2008sobol @dick2010digital with antithetic reflection, returning coordinate first and second moments, $log(R_0^(-1) sum_r hat(Z)_r)$, replicate-level Monte Carlo standard errors (delta method for $log hat(Z)$), descriptive Kish ESS, descriptive pooled PSIS $hat(k)$ @vehtari2024psis, and a normalization flag trusting target metadata.

#proposition(title: "Two-point antithetic separation and finite-grid XOR digital-shift unbiasedness")[
  (i) On the uniform two-point distribution, a paired antithetic sample $(X, 1 - X)$ of size 2 has exact total variation distance $"TV" = 1/2$ from an i.i.d. pair $(X_1, X_2)$ of size 2.
  (ii) For any nonempty $N$-point set ${u_1, dots, u_N}$ on a uniform $k$-bit binary grid ${0, 1}^k$, XORing each point with a uniform random shift $s ~ "Unif"({0, 1}^k)$ yields a uniform marginal at each point, so $N^(-1) sum_(i=1)^N f(u_i xor s)$ is unbiased for the grid average of $f$ without assuming independence across points.
]

#proof[
  For (i), $(X, 1 - X)$ puts mass $1/2$ on $(0, 1)$ and $(1, 0)$ and $0$ on $(0, 0), (1, 1)$, whereas $(X_1, X_2)$ puts $1/4$ on each outcome, giving $"TV" = 1/2 (1/4 + 1/4 + 1/4 + 1/4) = 1/2$. For (ii), $s |-> u_i xor s$ is a bijection on ${0, 1}^k$ for every $u_i$, so each $u_i xor s$ is uniform on ${0, 1}^k$; linearity of expectation gives unbiasedness.
]

Four caveats apply to the integral-estimation contract. Mapping 32-bit unsigned words to unit-interval midpoints adds deterministic quadrature discretization error. Neither self-normalized moment ratios nor $log hat(Z)$ inherit linear unbiasedness from Proposition 4(ii). Finite second-moment conditions $integral (p^2 h^2 / q) dif z < infinity$ and $integral (p^2 / q) dif z < infinity$ are sufficient (not universally necessary) for finite i.i.d. ratio variance, and a $t_3$ defensive component does not dominate heavier tails such as Cauchy. Finally, replicate MCSE captures variability across the $R_0 = 8$ shifts conditional on Round 1 and ignores pilot uncertainty or missed modes.

= Mechanized Verification and Trust Boundaries

To limit drift between mathematical specifications and executable control logic, Cascade pairs Lean 4 formalization with compiled compiler-IR verification (@tab:verif):

+ *Mechanized Lean 4 specifications.* Sixteen comparator specifications in the companion proof repository (`Pudding`) contain 327 comparator theorems backed by 777 audited declarations in `Cascade/Audit.lean`. Every audited declaration compiles with zero `sorry` and depends solely on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`). Proofs cover exact real, measure-theoretic, finite-type, and bit-vector objects under their stated hypotheses; they do not bound IEEE-754 rounding, foreign-function translation, or unverified caller glue.
+ *Compiled Rust compiler-IR verification and Miri tests.* Discrete scheduling, indexing, bitmask, and admission predicates live in a shared zero-dependency crate (`numenomics-kernels`) called directly by Layer 1 and Layer 2. Sixteen compiler-IR proof units verified via `cargo-anneal` cover stage scheduling, halving caps, low-rank budgets, basin pruning, divergence escalation, smooth early-warmup exit and WALNUTS disable gates, Schur admission and CPR coloring, output contracts, 1-round Philox bijection, structure-of-arrays indexing, and slot-pool bitmasks. Nineteen seeded mutation controls (mutating both Rust code and Lean specifications @jain2020mcoq) are rejected as logical proof failures (19/19 killed) rather than resource timeouts. Nine tests executed under Miri @miri2025 @jung2020stacked detect no undefined behavior on those tested discrete-kernel executions.

#figure(
  tab[
    #table(
      columns: (1.68fr, 1.02fr, 1.12fr, 1.98fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Verification Domain*], [*Tool & Scope*], [*Verified Inventory*], [*Checked Properties (and Exclusions)*]),
      table.hline(stroke: 0.5pt),
      [Adaptive HMC, WALNUTS & Fisher / plate metrics], [Lean 4 (exact $RR$, measures, finite types)], [4 specs; 97 theorems], [Soft-level labelled Metropolis Boltzmann invariance, partial-orbit WALNUTS--NUTS bridge, Fisher diagonal/subspace geometric-mean Riccati identity, plate-shared & block-congruence SPD/whitening, smooth-exit & smooth-disable equivalences (excludes IEEE-754 & asymmetric nonfinite trials)],
      [Structural IR, Schur, Woodbury & non-centering], [Lean 4 (exact $RR$, bit vectors)], [4 specs; 110 theorems], [Affine peeling + non-centering bijection & log-det, partial centering optimum, Horseshoe cancellation, Schur quadratic completion, grouped-diagonal log-det gradient, Woodbury conditional covariance & matrix determinant lemma, CPR masked decoding (excludes graph extractor & floating-point solves)],
      [Black-box transport, scouting & multi-chart bridges], [Lean 4 (exact $RR$, measures)], [5 specs; 100 theorems], [Rank-3 score-line signature, projector intersection, conditional-Gaussian transport inverse & log-det, Householder QR orthogonality/determinant, block-norm funnel log-scale & holdout gate, Gaussian Laplace $= log Z$ & quartic counterexample, separating-hyperplane barrier bound, Johnson--Geyer $C^2$ radial map, split-harmonic reversibility, cached-residual bridge equality (excludes finite-query mode-finding completeness)],
      [Output contracts, RQMC & evaluation risk], [Lean 4 (exact $RR$, bit vectors, finite types)], [3 specs; 20 theorems], [Antithetic $"TV" = 1/2$ & variance reduction, XOR digital-shift grid unbiasedness, sharp truncated-TV bounds, split-reference cross-risk unbiasedness (excludes continuous-grid quadrature error & self-normalized ratio bias)],
      [Discrete control predicates & UB tests], [`cargo-anneal` (Rust MIR -> Lean 4) & Miri], [16 MIR units; 19/19 mutants killed; 9 Miri tests], [Warmup stages, halving caps, low-rank budget, basin pruning, divergence escalation, early-exit & smooth-disable gates, Schur/CPR admission, output-contract gate, 1-round Philox, SoA indexing & slot-pool bitmasks (excludes caller rules & floating-point numerics)],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Mechanized verification inventory and trust boundaries. Across 16 Lean 4 comparator specifications (327 comparator theorems; 777 audited declarations in `Cascade/Audit.lean`, standard axioms `[propext, Classical.choice, Quot.sound]` only, zero `sorry`) and 16 `cargo-anneal` compiler-IR units (19/19 killed mutants, 9 Miri tests), counts summarize checked scope rather than end-to-end floating-point sampler certification.],
) <tab:verif>

= Empirical Evaluation

== Experimental protocol, scoring, and audit controls

We evaluate white-box and black-box Cascade through a metered multi-engine evaluation harness across 34 benchmark models spanning three suites: 20 core and PosteriorDB models on single-threaded and four-threaded lanes (40 targets, 8 seeds each), 7 compute-bound textbook models on the four-threaded lane (4 seeds each), and 7 applied and Bayesian neural network models on the four-threaded lane (8 seeds each). Five methodological controls govern every comparison below:

+ *Zero quarantined shards and zero calibration-drift violations.* Every evaluation ledger enforces a 5% host-calibration drift limit and quarantines shards that exceed it. Across all 12 ledgers analyzed here (textbook, 5 single-threaded core/PosteriorDB splits, 5 four-threaded core/PosteriorDB splits, and the applied/BNN suite), *zero shards were quarantined* and *zero shards exceeded the 5% drift limit* (maximum observed calibration drift across all 69 shard records is 4.96%). All 8 samplers on the 7-model textbook suite were run fresh on the same host configuration.
+ *Benchmark parameterization and affine salting.* The 12 synthetic models in the 20-model suite, the 7 textbook models, and the 7 applied and BNN models are wrapped by the harness in a block-specific affine transformation $A = Q diag(s)$ (orthogonal $Q$, log-uniform scales $s in [0.5, 2]$) plus translation before exposing them to all samplers, mapping returned draws back to natural coordinates for scoring. The 8 PosteriorDB models run their original unsalted Stan programs. White-box Cascade's affine peeling can remove the added affine wrap from the program graph, whereas black-box engines sample in the salted coordinates directly. We therefore keep white-box and black-box Cascade strictly separated in every table and figure; on the 8 unsalted PosteriorDB models, white-box gains come purely from native model structure.
+ *Gold-standard reference pools.* Reference draws come from analytically equivalent reparameterized Stan models verified against natural log-densities across 32 test points to maximum scaled discrepancy $<= 3.98 times 10^(-16)$. Reference runs use 16 chains (48,000--160,000 draws, target acceptance 0.99--0.995, 0 divergences, $max hat(R) <= 1.0020$, $min "ESS"_"bulk" >= 10,809$), split into a calibration pool $A$ and disjoint evaluation halves from pool $B$.
+ *Split-reference Bias-ESS, ordinary bulk/tail ESS, and convergence criteria.* Given 64 bounded test functionals $f$ generated deterministically from the benchmark plan with calibration variance $V_f > 0$, each replicate $r in {1, dots, R}$ produces estimate $Q_(r f)$ scored against disjoint reference halves $A_(r f), B_(r f)$:
  $ M_f = 1/R sum_(r=1)^R (Q_(r f) - A_(r f))(Q_(r f) - B_(r f)), wide S = min_f min(N_"tot", V_f / max(M_f, V_f / N_"tot")), $ <eq:bias_ess>
  capped at $N_"tot" = 4,000$. Because $S$ takes the minimum over 64 functionals and caps at $N_"tot"$, it measures worst-case functional risk rather than chain autocorrelation. Alongside $S$, $S / "median"("wall_s")$, and $1000 S / "median"("evals")$, we report ordinary chain minimum bulk and tail ESS (`median_min_ess_bulk`, `median_min_ess_tail`) wherever recorded, and keep three status criteria distinct:
  - *Reliability pass (`ok`):* A multi-test accuracy ladder at $N_"tot" = 4,000$ combining location, copula, sliced Wasserstein, maximum mean discrepancy, and target-specific checks with a floor at $S <= 2$.
  - *Lenient diagnostic cleanliness (`diag_clean`):* Folded rank-normalized split-$hat(R) <= 1.05$ with zero divergences (or missing divergence counts, as in walnutpie), or Pareto $hat(k) <= 0.5$ for unequal-weight SMC.
  - *Strict $hat(R) <= 1.01$:* Folded rank-normalized split-$hat(R) <= 1.01$ @vehtari2021rank.
+ *Metering reconciliation and like-denominator comparisons.* BridgeStan evaluations are metered at the C ABI (charging 2 gradient equivalents per HVP). Across all 54 white-box comparisons, median meter-minus-worker evaluation difference is 0 on 43/54 cases and slightly negative on 11/54 (ranging from $-0.5$ to $-141.0$, meaning the worker reported slightly more calls than the C-ABI meter). Because CmdStan counts CSV leapfrogs and JAX engines count logical sampler steps, cross-engine per-1k-evaluation ratios in @fig:textbook and @fig:paired are restricted strictly to BridgeStan-metered engines (Cascade white-box, Cascade black-box, nutpie, and walnutpie), and per-1k columns are never bolded across heterogeneous denominators.

== Core and PosteriorDB suite (20 models $times$ 2 lanes = 40 targets)

We evaluate 20 models spanning development (6), validation (3), holdout (3), PosteriorDB (6), and PosteriorDB-holdout (2) splits across 8 seeds per model on single-threaded and four-threaded lanes (320 runs per full-coverage sampler). Because one holdout model (64D Skew Anisotropic) was inspected during development, the holdout split is a post-freeze confirmation split rather than a blind test. JAX engines (BlackJAX NUTS, BlackJAX SMC, NumPyro) cover the 12 salted synthetic models (96 runs per lane); Stan and BridgeStan engines cover all 20 models (including the 8 unsalted PosteriorDB models).

On each lane, modal white-box Layer-1 routing selected `MultiChartBridge` on 5/20 models (all 5 multimodal targets: 2D Bimodal, 4D Multimodal, 10D Student-$t$ Mixture, 8D Bimodal Logistic Mixture, and 10D Rotated Logit-Beta Mixture), `RowMhmc` on 5/20 models (100D Ill-Conditioned Gaussian plus four hierarchical/banana targets rendered constant-Hessian after Layer-2 marginalization or non-centering: 10D Funnel, 16D Rotated Multi-Driver Funnel, 12D Twisted Banana, and 20D Crossed Hierarchy), and `AdaptiveWalnuts` on the remaining 10/20 models. Black-box Layer-1 routing selected `MultiChartBridge` on the same 5/20 multimodal targets, `RowMhmc` on 1/20 (100D Ill-Conditioned Gaussian), and `AdaptiveWalnuts` on 14/20.

#figure(
  image("../results/fig_suite_paired_ratios.pdf", width: 100%),
  caption: [Paired performance ratios relative to white-box Cascade across shared cases in the 20-model core and PosteriorDB suite (8 seeds per case) on single-threaded and four-threaded lanes. Points show medians and bars show unclipped interquartile ranges across shared cases (12 cases for JAX peers, 20 for Stan and BridgeStan peers). Column 3 restricts /1k ratios strictly to BridgeStan-metered engines sharing a common evaluation unit. Values left of 1x favor white-box Cascade.],
) <fig:paired>

#figure(
  image("../results/fig_suite_pareto.pdf", width: 100%),
  caption: [Lenient diagnostic clean rate (% of runs passing `diag_clean`) versus median Bias-ESS/s across evaluated cases on single-threaded (left) and four-threaded (right) lanes. Triangles with asterisks denote JAX peers evaluated on the 12-case synthetic subset (BlackJAX SMC uses Pareto $hat(k) <= 0.5$ rather than chain $hat(R)$). Pathfinder is omitted because its diagnostic clean rate is unavailable. Both white-box and black-box Cascade occupy the top-right frontier on both lanes.],
) <fig:pareto>

@tab:suite, @fig:paired, and @fig:pareto summarize the 40 targets. Pooled across both lanes (320 runs), *white-box Cascade* passes 40/40 reliability screens, reaches *320/320 (100.0%)* `diag_clean` (313/320 at strict $hat(R) <= 1.01$: 154/160 single-threaded, 159/160 four-threaded), and achieves median Bias-ESS 1,099.3 (1,132.6 single-threaded, 1,088.6 four-threaded), median Bias-ESS/s 8,383.8 (5,444.6 and 11,725.2), median BridgeStan-metered Bias-ESS/1k 22.012, and ordinary chain median minimum bulk/tail ESS of 3,648 / 2,977. Paired against nutpie across all 40 targets, white-box Cascade delivers a median *5.61$times$ Bias-ESS ratio* (winning 32/40; 7.49$times$ single-threaded, 4.27$times$ four-threaded) and a median *20.66$times$ Bias-ESS/s ratio* (winning 37/40; 24.20$times$ single-threaded, 18.04$times$ four-threaded).

*Black-box Cascade* also passes 40/40 reliability screens and reaches *314/320 (98.1%)* `diag_clean` (301/320 at strict $hat(R) <= 1.01$), with median Bias-ESS 989.9 (982.8 single-threaded, 1,015.3 four-threaded), median Bias-ESS/s 5,756.2 (5,144.8 and 8,601.5), median Bias-ESS/1k 15.444, and ordinary chain median minimum bulk/tail ESS of 3,430 / 2,579. Paired against nutpie, black-box Cascade delivers a median *4.67$times$ Bias-ESS ratio* (winning 32/40) and *5.21$times$ Bias-ESS/s ratio* (winning 38/40). Closest full-coverage external peers are CmdStan diagonal (32/40 passes, 52.8% clean) and nutpie (30/40 passes, 43.4% clean). On the exact 12-case synthetic subset shared with JAX engines, white-box Cascade reaches 12/12 passes and 96/96 (100.0%) clean on both lanes (median Bias-ESS 1,311.5 / 1,118.3), and black-box Cascade reaches 12/12 passes with 96.9% / 99.0% clean (median Bias-ESS 1,010.9 / 846.6), ahead of BlackJAX SMC (10/12 and 9/12 passes; 89.6% / 91.7% Pareto-$hat(k)$ clean; median Bias-ESS 96.4 / 133.3).

#figure(
  tab[
    #table(
      columns: (1.42fr, 0.38fr, 0.60fr, 0.86fr, 1.06fr, 1.14fr, 0.90fr),
      align: (left, center, center, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Engine (1-thr. / 4-thr.)*], [*Cases*], [*Pass*], [*Clean %*], [*Med B-ESS*], [*Med /s*], [*Med /1k#super[m]*]),
      table.hline(stroke: 0.5pt),
      [*Cascade (white-box)*#super[b]], [20], [*20* / *20*], [*100.0* / *100.0*], [*1,132.6* / *1,088.6*], [*5,444.6* / *11,725.2*], [23.837 / 20.552],
      [Cascade (black-box)#super[b]], [20], [*20* / *20*], [97.5 / 98.8], [982.8 / 1,015.3], [5,144.8 / 8,601.5], [15.831 / 15.208],
      [CmdStan (diagonal)], [20], [16 / 16], [52.5 / 53.1], [317.5 / 334.9], [186.4 / 383.2], [1.029 / 0.928],
      [CmdStan (dense)], [20], [13 / 13], [51.9 / 50.6], [241.2 / 197.6], [231.0 / 382.8], [1.082 / 0.977],
      [nutpie#super[b]], [20], [16 / 14], [42.5 / 44.4], [181.4 / 271.8], [249.0 / 814.2], [0.855 / 1.763],
      [walnutpie#super[b]], [20], [7 / 6], [33.8 / 31.9], [16.1 / 16.3], [121.6 / 266.0], [0.364 / 0.296],
      [Pathfinder-8 @zhang2022pathfinder], [20], [6 / 6], [--- / ---], [2.4 / 3.4], [162.4 / 180.7], [--- / ---],
      table.hline(stroke: 0.4pt),
      [BlackJAX NUTS#super[a]], [12], [8 / 9], [43.8 / 41.7], [181.4 / 194.8], [19.5 / 29.7], [0.573 / 0.651],
      [BlackJAX SMC#super[a]], [12], [10 / 9], [89.6 / 91.7], [96.4 / 133.3], [15.7 / 39.8], [0.062 / 0.125],
      [NumPyro#super[a]], [12], [9 / 8], [41.7 / 39.6], [108.7 / 101.2], [10.8 / 19.5], [0.609 / 0.471],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Aggregate metrics on the 20-model core and PosteriorDB suite (8 seeds/case), reported as single-threaded / four-threaded. Bold marks the leading full-coverage engine in comparable columns; #super[m]Med /1k is left unbolded because evaluation denominators differ across ecosystems (only #super[b]BridgeStan-metered rows share a common evaluation unit). Pathfinder cleanliness and evaluation efficiency are unavailable (---). #super[a]JAX peers ran on the 12 salted synthetic models (BlackJAX SMC uses Pareto $hat(k) <= 0.5$); on that same 12-case subset, white-box Cascade scored 12/12 passes, 100.0% / 100.0% clean, and median Bias-ESS 1,311.5 / 1,118.3. Ordinary chain median minimum bulk/tail ESS is 3,637 / 2,977 (1-thr.) and 3,648 / 2,977 (4-thr.) for white-box Cascade, and 3,442 / 2,579 and 3,430 / 2,548 for black-box Cascade.],
) <tab:suite>

Three case-level behaviors illustrate how Layer 2 and Layer 1 interact:
+ *Multimodal discovery and bridging.* Separating-hyperplane barrier checks, transverse-score discovery, and direct basin handoff into `MultiChartBridge` solve all five multimodal targets in both white-box and black-box modes. On 8D Bimodal Logistic Mixture (4.623-nat midpoint barrier), white-box Cascade reaches 1,406.6 (1-thr.) and 1,188.8 (4-thr.) Bias-ESS with 8/8 clean and 8/8 $hat(R) <= 1.01$ on both lanes (black-box: 1,037.3 and 1,035.5, 8/8 clean), ahead of BlackJAX SMC (742.7 and 730.8) and nutpie (159.7 and 164.4). On 10D Rotated Logit-Beta Mixture, white-box reaches 761.6 and 953.8 (8/8 clean) versus BlackJAX SMC's 510.1 and 636.5 and nutpie's 33.5 and 11.8.
+ *Black-box vs. white-box on centered hierarchies.* On unsalted Centered Eight Schools, white-box Schur collapse eliminates 8 coordinates and reaches 1,123.1 (1-thr.) and 946.8 (4-thr.) Bias-ESS (8/8 clean, 8/8 $hat(R) <= 1.01$). Black-box Cascade's warmup conditional-Gaussian / subspace-funnel conditioning also solves the centered funnel without program access, reaching 1,385.2 (1-thr.) and 1,158.4 (4-thr.) with 8/8 clean, compared with nutpie's 50.0 and 37.7 (0/8 clean). On salted 10D Funnel, white-box non-centering renders the target Gaussian (`RowMhmc`, 8/8 clean, 1,315.0 / 907.6), whereas black-box reaches 984.5 / 565.5 (7/8 clean on both lanes).
+ *Smooth unimodal targets where nutpie achieves higher raw Bias-ESS.* On the 8/40 targets where nutpie exceeds white-box Cascade in raw Bias-ESS (notably 100D Ill-Conditioned Gaussian: 1,755.2 vs 1,536.8 on 1-thr., 1,555.9 vs 1,225.2 on 4-thr.; 64D Skew Anisotropic: 1,545.5 vs 1,476.0 and 1,750.4 vs 1,089.0; GP Regression: 1,064.2 vs 847.8 and 1,368.2 vs 1,076.6; and four-threaded Bayesian Linear Regression 1,045.2 vs 822.0 and 4D Student-$t$ 358.6 vs 228.1), both engines are 8/8 clean, while Cascade still leads in Bias-ESS/s on 37/40 targets.

== Compute-bound textbook suite (7 models $times$ 8 methods)

We evaluate seven compute-bound models drawn from applied Bayesian textbooks @gelman2020workflow @mcelreath2020rethinking @gelman2020ros: sparse $p > n$ Regularized Horseshoe (Sparse Horseshoe, $D = 244$), hierarchical Michaelis--Menten pharmacokinetic ODE (Hierarchical PK ODE, $D = 49$), three-regime hidden Markov model (Three-Regime HMM, $D = 42$), four-way crossed MRP logistic regression (Crossed MRP, $D = 95$, $N = 3,000$), measurement error with missingness (Measurement Error, $D = 199$), dyadic social-relations Poisson network (Dyadic Network, $D = 188$), and hierarchical right-censored Weibull survival (Weibull Survival, $D = 57$, $N = 1,000$). All eight samplers ran fresh on the four-threaded lane across four seeds with zero quarantined shards and zero drift violations.

#figure(
  image("../results/fig_textbook_pointrange.pdf", width: 100%),
  caption: [Compute-bound textbook benchmark (7 models $times$ 8 methods, 4 seeds each on the four-threaded lane, zero quarantine). Left: aggregate Bias-ESS (circles) and unclipped min--max seed range (segments). Middle: aggregate Bias-ESS divided by median wall time. Right: aggregate Bias-ESS per 1k evaluations restricted strictly to BridgeStan-metered engines sharing a common evaluation unit. Filled circles mark 4/4 `diag_clean`; open circles mark fewer than 4/4 clean.],
) <fig:textbook>

@fig:textbook and @tab:textbook present the results. *White-box Cascade* is the only tested sampler to pass reliability on all 7/7 models and wins Bias-ESS/s against every external peer on all 7/7 models, with suite medians of 189.5 Bias-ESS, 24.56 Bias-ESS/s, 1.528 BridgeStan-metered Bias-ESS/1k, 692.8 ordinary min bulk ESS, and 860.2 ordinary min tail ESS. Across all 28 runs, white-box Cascade achieves 27/28 `diag_clean` with median 0 divergences on all 7 models (1 single divergence on 1 seed of Three-Regime HMM; 0 divergences on the other 27 runs) and 15/28 runs at strict $hat(R) <= 1.01$ (4/4 on Measurement Error and Weibull Survival, 3/4 on Dyadic Network, 2/4 on Three-Regime HMM, 1/4 on PK ODE and Crossed MRP, and 0/4 on Sparse Horseshoe where median $max hat(R) = 1.0156$). All six external peers record 0/4 clean on Sparse Horseshoe, Hierarchical PK ODE, and Three-Regime HMM, with suite-wide clean rates from 0/28 (walnutpie) to 16/28 (NumPyro) and thousands of total divergences (3,340 for NumPyro up to 13,330 for nutpie).

*Black-box Cascade* passes 5/7 models, achieves 20/28 `diag_clean` (13/28 at $hat(R) <= 1.01$, median bulk/tail ESS 330.1 / 201.6), outperforms every external peer in Bias-ESS/s on all 5 passing models, and exceeds white-box Cascade on Dyadic Network (125.91/s vs 61.84/s) and Weibull Survival (93.42/s vs 80.02/s). Its two failures define sharp, transparent black-box limits:
+ *Silent single-basin concentration on Three-Regime HMM ($D = 42$).* All four black-box seeds pass standard chain diagnostics (4/4 `diag_clean`, median $max hat(R) = 1.0092$, 0 divergences, bulk ESS 356.8, tail ESS 143.5), yet Bias-ESS collapses to 0.3 (`silent_fail`) because all four chains concentrate in a single posterior basin in salted coordinates. White-box Cascade peels the affine salt and non-centers 24 edges, reaching 217.6 Bias-ESS (14.95/s, median $max hat(R) = 1.0079$, bulk ESS 692.8, tail ESS 860.2), whereas all six external peers also collapse at Bias-ESS $<= 0.3$ (0/4 clean, $max hat(R) in [1.53, 2.08]$).
+ *Centered sparse horseshoe non-convergence ($D = 244$).* Without program access, black-box Cascade records 0/4 clean (median $max hat(R) = 1.693$, 384 total divergences, Bias-ESS 8.3, 180.5 s), matching all six black-box peers (0/4 clean, $max hat(R) in [1.29, 3.13]$, 2,307--10,209 divergences). White-box Cascade non-centers 120 horseshoe edges and reaches 131.3 Bias-ESS in 10.44 s (12.57/s, 4/4 clean, 0 divergences, bulk ESS 372.0, tail ESS 236.6), a $74 times$ wall-clock efficiency gain over the fastest external peer (CmdStan dense at 0.17/s).

On Measurement Error ($D = 199$), white-box Schur collapse eliminates 180 latent variables and lifts ordinary bulk/tail ESS to 3,543.1 / 2,451.7 (nearly $7 times$ black-box Cascade's 512.7 / 775.6 and $5 times$ nutpie's 688.5 / 1,295.2), achieving 171.04 Bias-ESS/s in 1.45 s.

#figure(
  {
    set text(size: 7.4pt)
    set par(justify: false)
    set table(stroke: none, inset: (x: 2.5pt, y: 3.0pt))
    table(
      columns: (1.52fr, 0.52fr, 0.58fr, 0.52fr, 0.42fr, 0.46fr, 0.50fr, 1.32fr, 0.52fr, 0.52fr),
      align: (left, right, right, right, center, center, right, left, right, right),
      table.hline(stroke: 1pt),
      table.header([*Target ($D$)*], [*WB\ B-ESS*], [*WB\ /s*], [*WB\ /1k*], [*Clean*], [*$<= 1.01$*], [*WB\ Bulk*], [*Fastest Peer (/s)*], [*Peer\ B-ESS*], [*Peer\ /s*]),
      table.hline(stroke: 0.5pt),
      [Sparse Horseshoe (244)], [*131.3*], [*12.57*], [0.302], [4/4], [0/4], [372], [CmdStan dense (0/4)], [21.1], [0.17],
      [Hier. PK ODE (49)], [*170.6*], [*7.46*], [0.429], [4/4], [1/4], [329], [CmdStan dense (0/4)], [133.3], [2.48],
      [Three-Regime HMM (42)], [*217.6*], [*14.95*], [1.695], [3/4], [2/4], [693], [CmdStan dense (0/4)], [0.3], [0.01],
      [Crossed MRP (95)], [245.8], [*24.56*], [1.528], [4/4], [1/4], [398], [CmdStan diag. (4/4)], [*321.9*], [11.34],
      [Measurement Error (199)], [*247.5*], [*171.04*], [2.392], [4/4], [4/4], [3,543], [nutpie (4/4)], [231.9], [78.47],
      [Dyadic Network (188)], [134.4], [*61.84*#super[b]], [1.156], [4/4], [3/4], [747], [nutpie (3/4)], [*209.1*], [55.19],
      [Weibull Survival (57)], [189.5], [*80.02*#super[b]], [1.979], [4/4], [4/4], [911], [CmdStan dense (0/4)], [*229.0*], [43.05],
      table.hline(stroke: 0.5pt),
      [*Suite median (7)*], [*189.5*], [*24.56*], [1.528], [27/28], [15/28], [693], [CmdStan diag.#super[f] (15/28)], [157.9], [11.34],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Compute-bound textbook suite (four-threaded lane, 4 seeds, zero quarantine). Bold marks the larger value in each paired white-box (WB) vs. external peer column (Bias-ESS and /s); unpaired BridgeStan-metered WB /1k and ordinary chain min bulk ESS (WB Bulk) are unbolded. Per-row peers are the fastest external engine by Bias-ESS/s; #super[f]the suite-median row compares against a single fixed external comparator (CmdStan diagonal). White-box had 1 total divergence across 28 runs (on 1 seed of Three-Regime HMM). #super[b]Black-box Cascade reached 125.91/s (4/4 clean) on Dyadic Network and 93.42/s (2/4 clean) on Weibull Survival, 165.29/s (4/4) on Measurement Error, 18.29/s (4/4) on Crossed MRP, 4.70/s (2/4) on PK ODE, and failed on Sparse Horseshoe (0.05/s, 0/4) and Three-Regime HMM (0.01/s, 4/4 clean silent collapse).],
) <tab:textbook>

== Classical applied and Bayesian neural network suite (7 models $times$ 8 seeds)

@tab:classic evaluates four classical hierarchical/latent models (Few-Group Hierarchy, Ordinal Regression, Hierarchical Signal Detection, and GP Lengthscale Funnel) and three non-identifiable Bayesian neural networks scored in held-out predictive function space (XOR-Moons BNN, Breast Cancer BNN, and Digits BNN) on the four-threaded lane across eight seeds.

On the four classical models, white-box Cascade passes 4/4 reliability screens with *32/32 (100%)* `diag_clean` and *0 divergences* across all 32 runs (25/32 at $hat(R) <= 1.01$), leading both CmdStan diagonal (7/32 clean, 2,698 divergences) and nutpie (0/32 clean, 2,438 divergences) in throughput on all 4 models. Black-box Cascade passes 4/4 classical models with 26/32 clean (21/32 at $hat(R) <= 1.01$) and 92 total divergences.

On the three Bayesian neural networks, both white-box and black-box Cascade pass 3/3 reliability screens under the predictive/function-space contract, whereas every external engine fails Digits BNN:
+ *Digits BNN:* White-box Cascade non-centers 592 weight edges and reaches *8/8* `diag_clean` and *8/8* strict functional $hat(R) <= 1.01$ (median 1.0059, 0 divergences, bulk ESS 1,210) in *269.9 s* (mean NLL 0.2310, ECE 0.0785). By contrast, nutpie takes *1,536.7 s* (0/8 clean, functional $hat(R) = 1.898$, NLL 0.2323, ECE 0.0848, `silent_fail`) and CmdStan diagonal takes *1,098.0 s* (0/8 clean, $hat(R) = 2.272$, NLL 0.2321, ECE 0.0832, `silent_fail`); BlackJAX NUTS (2,128.7 s) and NumPyro (2,228.1 s) also fail at 0/8 clean. Black-box Cascade passes reliability in 637.7 s (1/8 clean, functional $hat(R) = 1.085$, NLL 0.2298, ECE 0.0823).
+ *Breast Cancer BNN:* White-box Cascade finishes in 111.9 s (4/8 clean, 0/8 strict $hat(R) <= 1.01$, median functional $hat(R) = 1.0282$, 4 total divergences, NLL 0.0914, ECE 0.0281), faster and better mixed than nutpie (195.7 s, 0/8 clean, $hat(R) = 1.582$, NLL 0.0919, ECE 0.0226) and CmdStan diagonal (238.6 s, 0/8 clean, $hat(R) = 1.529$), though 4/8 white-box seeds still fail `diag_clean` and predictive tail ESS remains degenerate.
+ *XOR-Moons BNN:* White-box Cascade reaches 8/8 strict functional $hat(R) <= 1.01$ (median 1.0016, bulk/tail ESS 3,353 / 2,947, 3.61 s, NLL 0.1133, ECE 0.0547), with 4/8 `diag_clean` due to 6 total divergences across the 8 seeds (black-box: 7/8 clean, 4 divergences, 3.24 s). CmdStan diagonal achieves slightly higher raw functional Bias-ESS (210.4 vs 178.4) but 0/8 clean (73 divergences, 9.30 s), and nutpie records 0/8 clean (397 divergences, 8.39 s).

#figure(
  {
    set text(size: 7.5pt)
    set par(justify: false)
    set table(stroke: none, inset: (x: 2.8pt, y: 3.0pt))
    table(
      columns: (1.50fr, 0.62fr, 0.72fr, 0.60fr, 0.50fr, 0.62fr, 0.62fr, 0.50fr, 0.66fr, 0.64fr, 0.50fr),
      align: (left, right, right, right, center, right, right, center, right, right, center),
      table.hline(stroke: 1pt),
      table.header([*Applied / BNN Model*], [*WB\ B-ESS*], [*WB\ /s*], [*WB\ /1k*], [*WB\ Clean*], [*Stan\ B-ESS*], [*Stan\ /s*], [*Stan\ Clean*], [*nutpie\ B-ESS*], [*nutpie\ /s*], [*nutpie\ Clean*]),
      table.hline(stroke: 0.5pt),
      [Few-Group Hierarchy], [*457.4*], [*5,950.6*], [5.262], [8/8], [21.0], [100.4], [0/8], [8.4], [91.8], [0/8],
      [Ordinal Regression], [*320.1*], [*480.5*], [3.322], [8/8], [285.3], [215.9], [1/8], [271.2], [371.4], [0/8],
      [Hier. Signal Detection], [*269.0*], [*288.8*], [1.355], [8/8], [155.0], [122.1], [0/8], [221.9], [161.7], [0/8],
      [GP Lengthscale Funnel], [1,064.2], [*1,111.1*], [7.000], [8/8], [958.6], [113.1], [6/8], [*1,338.1*], [170.4], [0/8],
      [XOR-Moons BNN (pred.)], [178.4], [*49.47*], [0.292], [4/8], [*210.4*], [22.63], [0/8], [120.0], [14.31], [0/8],
      [Breast Cancer BNN (pred.)], [25.9], [*0.23*], [0.014], [4/8], [24.5], [0.10], [0/8], [*26.9*], [0.14], [0/8],
      [Digits BNN (pred.)], [*23.9*], [*0.09*], [0.015], [8/8], [4.3], [0.00], [0/8], [4.1], [0.00], [0/8],
      table.hline(stroke: 0.5pt),
      [*Suite median (7)*], [*269.0*], [*288.8*], [1.355], [48/56], [155.0], [100.4], [7/56], [120.0], [91.8], [0/56],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Seven-model classical applied and Bayesian neural network suite (four-threaded lane, 8 seeds per model; C-ABI metering for Cascade and nutpie, CSV leapfrogs for CmdStan diagonal). Bold marks the highest value across the three displayed engines in Bias-ESS and /s; unpaired WB /1k is unbolded. White-box Cascade passes 7/7 models (32/32 clean on classical models with 0 divergences; 48/56 clean overall, 41/56 at $hat(R) <= 1.01$, 10 total divergences); CmdStan diagonal and nutpie each pass 6/7 (failing Digits BNN) with 7/56 and 0/56 clean runs.],
) <tab:classic>

== Mechanistic ablation of first-order Schur evaluation

#figure(
  image("../results/fig_schur_ablation.pdf", width: 96%),
  caption: [Metered Schur evaluation ablation (C-ABI metering, 4 seeds) comparing non-centering only, finite-difference HVP (FD-HVP, measured on Measurement Error only), and unit-step secant plus symbolic diagonal precision. The Measurement Error secant-plus-symbolic arm ran solo on the ablation reference pool; matched concurrent reruns are needed to separate host-load effects from algorithmic speedup.],
) <fig:schur>

@fig:schur isolates the first-order Schur evaluation mechanism across four seeds. On Measurement Error ($D = 199$, $d_w = 180$ eliminated in one CPR color), enabling Schur collapse with BridgeStan's finite-difference HVP raises evaluation efficiency $1.65 times$ (0.307 to 0.506 Bias-ESS/1k) but lowers wall-clock throughput to $0.69 times$ (13.08 to 8.99 Bias-ESS/s; wall time 2.74 to 5.71 s) because each reduced request costs 16 inner gradient calls. Replacing FD-HVP with unit-step gradient secants and symbolic diagonal precision raises throughput to 24.91 Bias-ESS/s ($1.90 times$ over non-centering only, 2.52 s) and 0.563 Bias-ESS/1k ($1.83 times$). On Centered Eight Schools ($D = 10$, $d_w = 8$ eliminated), secant-plus-symbolic Schur lifts Bias-ESS from 464.1 to 821.3, Bias-ESS/s from 4,907 to 11,448 ($2.33 times$), and Bias-ESS/1k from 7.058 to 10.534 ($1.49 times$).

= Discussion and Limitations

Coupling white-box structural program analysis with black-box geometric conditioning and adaptive HMC produces large accuracy and throughput gains without manual model rewriting: 320/320 clean runs across 40 core and PosteriorDB targets (5.61$times$ Bias-ESS and 20.66$times$ Bias-ESS/s over nutpie), 7/7 textbook throughput wins with ordinary bulk/tail ESS up to 3,543 / 2,452 on Schur-collapsed Measurement Error, and 8/8 clean predictive convergence on Digits BNN in 269.9 s where external peers fail after 1,098--2,228 s. Even without program access, black-box Cascade reaches 314/320 clean runs on the core and PosteriorDB suite (solving Centered Eight Schools and all five multimodal benchmarks via geometric conditioning and multi-chart bridging).

Four concrete limitations bound these conclusions:
+ *Affine salting and factorial attribution.* Because the harness applies affine salting to the 12 synthetic, 7 textbook, and 7 applied/BNN models while leaving the 8 PosteriorDB models unsalted, white-box gains on salted suites combine affine-salt removal with native hierarchical reparameterization and marginalization. A matched factorial study across natural and salted coordinates comparing affine peeling alone, full Layer-2 passes, and manual expert reparameterizations remains necessary to isolate each factor cleanly. On the 7-model textbook suite, four seeds per model also carry wide binomial uncertainty (4/4 has an exact two-sided 95% lower confidence bound near 0.40).
+ *Black-box failure boundaries and strict $hat(R) <= 1.01$ mixing.* Black-box Cascade cannot overcome high-dimensional multi-scale shrinkage funnels such as centered Sparse Horseshoe (0/4 clean, matching all black-box peers) and suffers silent single-basin concentration on Three-Regime HMM ($hat(R) = 1.009$, 0 divergences, Bias-ESS $= 0.3$). Even with white-box analysis, 15/28 textbook runs reach strict $hat(R) <= 1.01$ at fixed 1,000-draw chains (0/4 on Sparse Horseshoe, 1/4 on PK ODE and Crossed MRP), Three-Regime HMM records one divergence on one seed, and Breast Cancer BNN still shows 4/8 non-clean seeds with degenerate predictive tail ESS.
+ *Weighted WALNUTS edge cases and calibration audits.* Theorem 2 certifies the labelled Metropolis kernel using the soft level law, while the production weighted WALNUTS tree relies on finite-trial rerooting assumptions that break if a coarser trial fails asymmetrically. Enforcing symmetric rejection on nonfinite reverse trials, running simulation-based calibration @modrak2025sbc across delegated routing and conditional lifts, certifying graph-to-oracle equivalence, and measuring integral-estimation MCSE coverage remain open work.
+ *Front-end and hardware scope.* Layer 2 currently consumes Stan MIR and restricts Schur and Woodbury collapse to zero-opaque quadratic blocks. Connecting Python array-tracing front-ends (JAX and PyTensor) to the program dependency graph and extending bounded adaptive-leapfrog NUTS to GPU execution are left for future work.

= Software and Reproducibility

The reference implementation of Cascade is released under the Apache-2.0 license in the Numenomics Rust library (with Rust, Python, R, Julia, C, BridgeStan, and WebAssembly bindings). All 16 Lean 4 comparator specifications and `Cascade/Audit.lean` reside in the companion proof repository (Pudding), and the metered benchmark harness, reference pools, and zero-quarantine evaluation ledgers reside in the APIN evaluation repository. A versioned reproducibility supplement accompanying this manuscript archives exact build identifiers, target and reference-pool fingerprints, CSV extraction and figure-generation scripts, seed manifests, and proof build receipts.

#heading(level: 1, numbering: none)[Appendix A: Structural Graph Rules and Weighted WALNUTS Specification]

#heading(level: 2, numbering: none)[A.1 Structural graph factor rules and worked 5-variable example]

After affine peeling, each statement contributing to the target log-density is classified as *Gaussian-quadratic* in a candidate block $w$, *core-only* (touching only $u$), or *non-quadratic / unresolved (opaque)*:

+ *Admissible factors:* A factor touching $w$ is admissible for Schur collapse only if it is a normal log-density (or equivalent quadratic form) whose location is affine in $w$ and whose scale depends only on $u$ and data. Any nonlinear link (such as Bernoulli-logit), unsupported distribution, control-flow branch depending on $w$, or unparsed expression is marked *unresolved (opaque)*, excluding every touched $w$ coordinate from elimination.
+ *Worked 5-variable example:* Let $u = (mu, log tau)$ govern three latent variables $w_1, w_2, w_3$ via $w_i | u ~ cal(N)(mu, tau^2)$ ($i = 1, 2, 3$), with Gaussian observations $y_i | w_i ~ cal(N)(w_i, sigma_i^2)$ for $i = 1, 2$ and a Bernoulli-logit observation $y_3 | w_3 ~ "BernoulliLogit"(w_3)$. The nonlinear factor excludes $w_3$ into $u$, leaving $w = (w_1, w_2)$. Summing precision contributions gives diagonal precisions $H_i (u) = exp(-2 log tau) + sigma_i^(-2)$ with precision-parent set ${log tau}$ (cardinality $1 <= 4$). Structural hashing merges identical expressions ($H_1, H_2$) into one tape of multiplicity $m_1 = 2$ when $sigma_1 = sigma_2$.
+ *Single-call symbolic lift:* Given a marginal draw $u$, Cascade evaluates the oracle once at $(u, 0)$ to read $g_W (u, 0)$, evaluates the grouped diagonal precision tape $H(u)$, computes $w^*(u) = H(u)^(-1) g_W (u, 0)$, draws $xi ~ cal(N)(0, I_2)$, and returns $w = w^*(u) + H(u)^(-1/2) xi$. On a non-symbolic constant-precision $K$-color block, recovering $H$ requires $K$ color probes ($1 + K$ gradient calls per lift).

#heading(level: 2, numbering: none)[A.2 Production weighted soft-randomized WALNUTS tree]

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
