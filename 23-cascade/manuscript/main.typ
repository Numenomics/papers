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
    Standard Hamiltonian Monte Carlo (HMC) and No-U-Turn Samplers (NUTS) treat every posterior as a black-box log-density and gradient oracle. That interface hides hierarchical funnels, conditionally Gaussian latent blocks, and exact parameter symmetries written directly in the model code, while global mass matrices struggle with varying local curvature, separated modes, and heavy tails. We introduce *Cascade*, a two-layer Bayesian posterior sampler that pairs white-box structural program analysis with black-box adaptive inference. When a model program is supplied, Layer 2 peels affine maps, integrates out conditionally Gaussian blocks via Schur or Woodbury collapse (requiring two inner gradient calls per step on screened diagonal blocks and one call per conditional lift), falls back to Kahn-ordered non-centering, and compiles native batched densities audited against the original oracle after sampling. When no program is supplied or Layer 2 declines, Layer 1 scouts modes, folds exact signed-permutation symmetries, delegates verified heavy-tailed, multimodal, or constant-Hessian targets to specialized kernels, and otherwise runs adaptive warmup---combining e-value basin screening, funnel conditioning, and Fisher preconditioning---followed by bounded soft-randomized WALNUTS under a frozen post-warmup plan. A runtime output-contract gate keeps posterior sample batches strictly separate from opt-in randomized quasi-Monte Carlo integral estimates. Core mathematical invariants and discrete control predicates are checked in companion Lean 4 and compiled Rust compiler-IR proofs. Across 40 single- and four-threaded core and PosteriorDB benchmarks (320 runs), white-box Cascade achieves 320/320 clean runs (319/320 at $hat(R) <= 1.01$), a $6.31 times$ median Bias-ESS gain and $31.17 times$ median Bias-ESS/s gain over nutpie, and passes all 14 textbook, applied, and Bayesian neural network reliability screens (12/14 in black-box mode), while documenting clear failure boundaries.
  ],
  keywords: (
    "Bayesian computation",
    "Hamiltonian Monte Carlo",
    "automated reparameterization",
    "conditional-Gaussian marginalization",
    "coordinate symmetry",
    "adaptive preconditioning",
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
#let tab(body) = {
  set text(size: 8.0pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 3.5pt, y: 3.2pt))
  body
}

= Introduction

Applied Bayesian modeling depends on posterior samplers that work reliably across awkward geometries without forcing practitioners to rewrite every model by hand @gelman2020workflow. Under the PAD taxonomy of Bürkner, Scholz, and Radev @buerkner2023pad, a posterior approximator is a triple $A = (cal(A), cal(I), cal(H))$ combining an algorithm $cal(A)$, a software implementation $cal(I)$, and hyperparameters $cal(H)$. Sampling failures arise in all three parts. Global Euclidean mass matrices struggle when curvature changes steeply across the posterior, as in hierarchical funnels. Black-box log-density oracles hide conditional Gaussian structure and exact parameter symmetries that are plain to read in the model code. Output interfaces can mix negatively correlated variance-reduction points with Markov chain draws. Finally, executable code can quietly drift from the assumptions proved on paper.

A single concrete example illustrates why program structure and first-order evaluation cost both matter. Consider a 199-dimensional measurement-error model containing 180 conditionally Gaussian latent variables. A black-box Hamiltonian Monte Carlo (HMC) sampler must explore all 199 coupled dimensions even though 180 of them integrate out analytically given the remaining 19 parameters. Yet marginalizing those 180 variables through a first-order interface such as BridgeStan @roualdes2023bridgestan (which exposes only log-densities and gradients, not Hessians) is not automatically faster. Naive two-pass finite-difference Hessian-vector products (HVPs) with one Hessian color class and three precision-parent hyperparameters require 2 baseline calls at $(u, 0)$ and $(u, w^*)$, 2 calls for the color HVP, and 2 perturbations of each precision parent at 2 calls each---16 inner gradient evaluations per reduced step. That $16 times$ overhead wipes out the wall-clock benefit of removing 90% of the parameter space.

We present *Cascade*, a two-layer Bayesian inference method implemented in the open-source Rust library Numenomics. Rather than forcing one Markov kernel to handle every posterior geometry through a black-box oracle, Cascade first exploits exact structure exposed by the model program and then adapts its geometry, kernel choice, and local step sizes to whatever difficulty remains:

+ *White-box structural simplification (Layer 2).* When a Stan program and its data are supplied, Cascade lowers the model into a guarded dependency graph, peels invertible affine wraps, integrates out conditionally Gaussian blocks via Schur or Woodbury collapse, and falls back to Kahn-ordered non-centering @kahn1962topological. On screened diagonal blocks, symbolic precision tapes paired with setup gradient secants cut reduced evaluation cost from 16 calls down to 2 inner gradient calls per step and 1 call per exact conditional lift. For complete models, Layer 2 also compiles a native batched density with exact Gaussian summaries and audits every run against the original oracle before releasing draws.
+ *Black-box adaptive inference (Layer 1).* When no program is supplied or Layer 2 declines, Layer 1 maps modes through multi-start scouting and folds exact signed-permutation coordinate symmetries into a single representative copy. Verified heavy-tailed Student-$t$, separated multimodal, or constant-Hessian targets route directly to specialized kernels. All remaining targets enter an expanding-window warmup that screens competing basins with bridge-sampling e-values, flattens residual funnels with bounded transports, fits Fisher or symmetry-averaged metrics @seyboldt2026fisher, and freezes its plan before running bounded soft-randomized WALNUTS @bourabee2026walnuts.
+ *Output contracts and mechanized trust boundaries.* A runtime gate keeps default posterior sample batches separate from opt-in randomized quasi-Monte Carlo (RQMC) integral estimates. Key mathematical invariants are proved in the text and checked alongside discrete control predicates in companion Lean 4 (395 comparator theorems across 19 specifications; 886 audited declarations) and compiled Rust compiler-IR proofs (20 units covering every discrete kernel function, 25/25 killed mutation controls), with every remaining gap stated explicitly.
+ *Metered empirical evaluation.* Across 34 benchmark models spanning core synthetic targets, PosteriorDB @magnusson2025posteriordb, compute-bound textbook models @gelman2020workflow @mcelreath2020rethinking @gelman2020ros, classical applied hierarchies, and Bayesian neural networks (BNNs), we evaluate white-box and black-box Cascade separately against CmdStan, nutpie, BlackJAX, NumPyro, Pathfinder, and walnutpie, reporting both split-reference Bias-ESS and ordinary bulk/tail ESS alongside every failure mode.

The rest of the paper is organized as follows. Section 2 establishes the problem setup, notation, and top-level structure of Cascade. Section 3 develops the white-box program analysis layer, and Section 4 develops the black-box adaptive layer. Section 5 covers output-contract separation and mechanized verification boundaries. Section 6 places Cascade in the context of related samplers and automated inference methods. Section 7 presents the empirical benchmarks and mechanistic ablation, and Section 8 discusses limitations and future directions. Default thresholds, lowering guards, a worked structural example, and the full recursive WALNUTS tree specification are collected in Appendices A and B so the paper is self-contained.

= Background and Overview of Cascade

== Target density, HMC, and notation

Let $tilde(p)(z) = exp(ell(z))$ be an unnormalized posterior density on $RR^D$ with finite positive normalizing constant $Z = integral_(RR^D) tilde(p)(z) dif z$ and normalized target $p(z) = tilde(p)(z) / Z$. Standard gradient-based samplers interact with $p$ solely through a first-order oracle returning $(ell(z), nabla ell(z))$. Given a symmetric positive-definite inverse mass matrix $M^(-1) in RR^(d times d)$, Hamiltonian Monte Carlo introduces an auxiliary momentum $p ~ cal(N)(0, M)$ and evolves the Hamiltonian
$ H(z, p) = -ell(z) + 1/2 p^top M^(-1) p $ <eq:ham>
with symplectic leapfrog steps of size $h$, using the No-U-Turn Sampler (NUTS) @hoffman2014nuts @betancourt2017conceptual to choose trajectory lengths automatically.

Throughout the paper we keep notation non-overlapping:
- $D$ is the original model dimension (oracle space $RR^D$), and $d <= D$ is the reduced sampling dimension entering Layer 1 ($d = D$ without marginalization; $d = d_u$ when $d_w = D - d_u$ coordinates are integrated out).
- $pi$ denotes the circle constant exclusively; $nu$ denotes either the unnormalized Boltzmann measure on phase space $(z, p) in RR^d times RR^d$ (Section 4.4) or Student-$t$ degrees of freedom (Section 4.2), clear from context.
- $b in RR^D$ denotes an affine translation in $u = A z + b$, while $delta > 0$ denotes the WALNUTS energy-error tolerance.
- $C$ is the number of parallel chains, $n_"warm"$ the per-chain warmup transition count, $N_"pool"$ the pooled warmup draw count used for metric fitting, $N_"draw"$ the post-warmup draws per chain, and $N_"tot" = C N_"draw"$ the pooled post-warmup draw count (4,000 in our benchmarks).
- $G$ denotes either the discovered finite coordinate-symmetry group (Section 4.1) or an invertible congruence factor $G in RR^(d times d)$ in the preconditioning metric (Section 4.3), clear from context.

== Two-layer design and frozen-plan execution

Cascade splits posterior inference into two layers joined by a strict warmup freeze (@fig:arch and Algorithm 1). When a probabilistic program is available, Layer 2 transforms or simplifies the target *before* any Markov chain starts. When no program is available---or when Layer 2 declines---the raw oracle enters Layer 1 directly.

Every adaptive object in Layer 1 (coordinate transports, mass matrices, step sizes, WALNUTS halving caps, and any delegated proposal) is fitted during warmup on dedicated counter-based Philox-4x32 substreams @salmon2011parallel and frozen before production sampling begins. Production chains then evolve on independent Philox substreams conditional on that frozen plan (and a shared evaluation cap when finite). As in Stan and nutpie, parallel post-warmup chains are therefore neither unconditionally independent nor initialized at exact stationarity; rather, each chain runs a time-homogeneous transition kernel targeting the exact posterior.

#figure(
  image("../results/fig_architecture.pdf", width: 100%),
  caption: [Two-layer architecture and execution flow of Cascade. When a program graph is supplied, Layer 2 peels affine maps ($u = A z + b$), attempts exact conditional-Gaussian Schur or Woodbury collapse (2 inner gradients per request on the symbolic diagonal route), and falls back to Kahn-ordered hierarchical non-centering ($T_1$). Complete models can also run on a native compiled density audited against the original oracle after sampling. Layer 1 runs multi-start scouting and coordinate-symmetry folding, delegates verified Student-$t$, multimodal, or constant-Hessian targets to specialized kernels directly to the output gate, and otherwise runs adaptive warmup (basin-evidence screening, funnel conditioning, and Fisher or Reynolds-averaged preconditioning) followed by frozen parallel production chains and symmetry orbit spreading. A runtime output-contract gate separates posterior sample batches from opt-in integral estimates.],
) <fig:arch>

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

When a model is written in a probabilistic programming language such as Stan, the source code already reveals linear transformations, hierarchical scale--location couplings, and conditionally Gaussian latent blocks. Layer 2 extracts that structure statically from the compiler's middle intermediate representation (MIR) and data using a DAG-memoized dependency graph protected by five soundness guards (additive factor splitting, mutation/shadowing/transform checks, conservative overload handling, `_lp` side-effect tracking, and loop-size caps; detailed in Appendix A.2).

Layer 2 applies three structural stages in fixed order: *affine peeling* first, *exact conditional-Gaussian marginalization* second, and *Kahn-ordered non-centering* as fallback whenever marginalization declines. Complete models can additionally execute on an audited native compiled density.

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

Computing $nabla_v ell_"pull" (v)$ takes exactly one oracle call: evaluate $g_z = nabla ell(z)$ at $z = T(v)$, form the peeled adjoint $g_u = A^(-top) g_z$, and sweep $c in cal(E)$ in reverse topological order, setting $(nabla_v ell_"pull")_c = g_(u,c) exp(phi_c)$ and adding $g_(u,c) nabla mu_c + [1 + g_(u,c)(u_c - mu_c)] nabla phi_c$ onto parent adjoints (where $+1$ differentiates the log-Jacobian $phi_c$).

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
  (i) the implicit derivative $(dif w^*) / (dif t)$ cancels, and Jacobi's identity gives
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

*Woodbury linear-regression collapse.* In $N < P$ Gaussian linear regression, the conditional precision has diagonal-plus-low-rank form $H(u) = D(u)^(-1) + X^top Sigma(u)^(-1) X$, with positive diagonal $D(u), Sigma(u)$ and design matrix $X in RR^(N times P)$. Factoring the $N times N$ matrix $M(u) = Sigma(u) + X D(u) X^top = L_M L_M^top$ via the Woodbury identity and matrix determinant lemma yields
$ H(u)^(-1) = D - D X^top M^(-1) X D, wide log det H(u) = log det M - log det D - log det Sigma $ <eq:woodbury>
in $O(N^2 P + N^3)$ time instead of $O(P^3)$. Exact conditional reconstruction draws $xi_1 ~ cal(N)(0, D)$ and $xi_2 ~ cal(N)(0, Sigma)$ and solves only the $N times N$ Cholesky system $L_M$ without forming $H(u)^(-1)$ densely.

== Audited native compiled densities

Even after reparameterization or marginalization, calling an external automatic-differentiation library on every leapfrog step can dominate runtime when a model has thousands of Gaussian observations. When a model lowers cleanly, Layer 2 compiles a native batched reverse-mode density directly in Rust. It replaces Gaussian likelihoods with exact sufficient summaries---cell means and triangular QR factors---so each gradient scales with the number of parameters and groups rather than the number of observations.

The compiler builds this density from the lifted graph or directly from the Stan source (supporting user functions, ordered and Cholesky-correlation parameters, matrix factorizations, exponentiated-quadratic GP kernels, recurrences, and step-matched `integrate_ode_rk45` solvers). Unsupported constructs---such as simplex or discrete parameters, or any support boundary not provable from the program---are refused with a diagnostic reason and never approximated.

Crucially, the caller's original oracle remains the authority on what is sampled. Four rules enforce this boundary:
+ *Pre-run certification:* Before sampling begins, Cascade checks log-densities and gradients against the oracle at 8 random points around the origin so an invalid lift is caught immediately. Only here may erratic rounding noise excuse a point, and at least 4 points must pass.
+ *Post-run audit (no exceptions on mismatches):* After sampling, Cascade compares the compiled log-density and gradient against the oracle at up to 16 evenly spaced draws per chain (always including the final draw). Log-densities must agree to within $epsilon = 10^(-4)$ up to one global additive constant. On finite support, a uniform bound $|Delta ell(x)| <= epsilon$ guarantees total variation distance $"TV"(P_O, P_C) <= tanh(epsilon / 2) approx 5 times 10^(-5)$, Kullback--Leibler divergence $"KL" <= epsilon^2 / 2$, and squared Hellinger distance $H^2 <= 1 - 1 / cosh(epsilon / 2)$. Any mismatch discards all draws and reruns on the raw oracle without the lifted graph.
+ *Values outrank gradients, except on collapsed runs:* External autodiff libraries occasionally return inaccurate adjoints (for example, Stan's gradient of `eigenvectors_sym` at repeated eigenvalues). On uncollapsed runs, where gradients only guide proposals, Cascade checks linearized log-density errors over posterior displacements against the $10^(-4)$ budget and resolves larger disagreements by nested Richardson finite differences of both log-densities. On collapsed runs (Schur or Woodbury marginalization), gradients determine conditional means directly, so Cascade requires the posterior-spread-weighted discrepancy across all coordinates to satisfy
  $ sum_(i=1)^D |g_(C,i) - g_(O,i)| hat(sigma)_i <= 10^(-4) $ <eq:collapsed_audit>
  (rejecting any unresolved zero-spread coordinate with nonzero discrepancy) with no finite-difference override.
+ *Unified evaluation budget:* Compiled calls, pre-run and post-run oracle checks, any discarded run, and its fallback all count toward the total evaluation budget. If no budget remains for fallback after an audit failure, the run abstains.

Compiler-IR proofs verify the draw-release gate, audit-index schedule, and budget arithmetic. Floating-point comparisons are tested rather than proved, and a finite post-run audit cannot detect an error supported strictly outside the region the sampler visited.

#algorithm(title: "Layer-2 White-Box Structural Program Analysis")[
  *Input:* First-order oracle $(ell, nabla ell)$ on $RR^D$, model MIR and data, run configuration.
  *Output:* Transformed target on $RR^d$ (with optional native compiled density and conditional lift) passed to Layer 1.
  + Lower MIR and data into a DAG-memoized dependency graph under the five soundness guards (Appendix A.2).
  + *Affine peeling:* Detect and invert leading affine maps $u = A z + b$ via @eq:peel.
  + *Conditional-Gaussian marginalization (tried first):* Check structural rules and IR-verified predicates. Attempt Woodbury collapse @eq:woodbury or Schur collapse @eq:schur screened via setup secant probes @eq:secant. On symbolic diagonal admission, evaluate reduced steps in 2 inner gradients via @eq:envelope and @eq:grouped_diag, monitor stationarity (Appendix A.2), and lift draws in 1 inner gradient via @eq:lift.
  + *Hierarchical non-centering fallback:* If marginalization declines, extract Kahn-ordered edges @eq:funnel and pass @eq:pullback to Layer 1.
  + *Native compiled density (when eligible):* Compile a batched reverse-mode density with exact Gaussian summaries, certify at 8 random points before sampling, and audit at up to 16 draws per chain afterward (enforcing @eq:collapsed_audit on collapsed runs). Discard all draws and rerun on the raw oracle without the graph on any failure.
]

= Black-Box Adaptive Inference (Layer 1)

When no program graph is supplied---or once Layer 2 hands off a simplified target on $RR^d$---Layer 1 must handle unknown modes, exact symmetries, heavy tails, funnels, and spatially varying curvature using only $(ell, nabla ell)$. It executes four clean phases in order: mode scouting and symmetry folding, delegated kernel dispatch, adaptive warmup, and frozen parallel production.

== Multi-start mode scouting and coordinate symmetries

=== Mode scouting and volume-adjusted scoring

Finding modes is only half the problem: raw peak height $ell(hat(z)_m)$ favors razor-thin spikes that carry almost no posterior mass. The analytic Laplace log-evidence at a mode $hat(z)_m$ with local precision $H_m = -nabla^2 ell(hat(z)_m) succ 0$,
$ cal(L)_m = ell(hat(z)_m) + d/2 log(2 pi) - 1/2 log det(H_m), $ <eq:laplace>
corrects for local volume. It is exact for Gaussians, though not a universal lower bound:

#proposition(title: "Exact Gaussian invariance and non-Gaussian overestimation of the Laplace score")[
  (i) For $tilde(p)(z) = Z (2 pi)^(-d/2) (det Sigma)^(-1/2) exp(-1/2 (z - mu)^top Sigma^(-1) (z - mu))$ with $Sigma succ 0$ and $Z > 0$, evaluating @eq:laplace at $hat(z) = mu$ and $H = Sigma^(-1)$ gives $cal(L) = log Z$, invariant to $Sigma$.
  (ii) For general densities, @eq:laplace is not a lower bound on $log Z$: for $ell(x) = -x^2/2 - x^4$ on $RR$, $x = 0$ is the strict mode with $H = -ell''(0) = 1$ and $0 < Z < sqrt(2 pi)$, so $cal(L) = 1/2 log(2 pi) > log Z$.
]

#proof[
  For (i), $ell(mu) = log Z - (d/2) log(2 pi) - (1/2) log det Sigma$ cancels $-1/2 log det H = 1/2 log det Sigma$. For (ii), $ell'(x) = -x - 4 x^3 = 0$ uniquely at $x = 0$ with $ell''(0) = -1$; since $ell(x) < -x^2/2$ for all $x != 0$, $0 < Z < sqrt(2 pi)$ and $log Z < 1/2 log(2 pi) = cal(L)$.
]

Layer 1 launches parallel dispersed L-BFGS scouts with running diagonal scale estimates $s$ (default start counts, probe counts, and thresholds are collected in @tab:defaults). Three geometric steps build a clean basin catalog:
+ *Clustering, separating-hyperplane barriers, and ridge protection.* Endpoints are clustered by scale-normalized distance and a 3-point chord test. Constrained ascent on the hyperplane orthogonal to the chord between candidate basins estimates the barrier between them (since any continuous path must cross that hyperplane, $min(ell_a, ell_b) - sup_"plane" ell$ lower-bounds the true barrier when the supremum is reached). Tangential restarts around chord-midpoint saddles keep curved annular ridges from fragmenting into fake modes, while a strong peak discovered on the separating hyperplane is promoted as a new candidate basin.
+ *Transverse-score mode discovery.* In moderate dimensions ($d <= 32$), Cascade projects scores orthogonal to the span of already-found modes and ascends in both directions along dominant residual transverse axes, uncovering modes missed by isotropic starts.
+ *Entropy-adjusted probe scoring and provisional dead-trap pruning.* At each anchor $(hat(z), s)$, Cascade averages $ell(hat(z) + m s dot.o zeta_r)$ over common standard-normal probes $zeta_r$ at two scales $m in {1.0, 0.35}$:
  $ hat(cal(E))_m = 1/(k_"valid") sum_(r in "valid") ell(hat(z) + m s dot.o zeta_r) + sum_(j=1)^d log(m s_j) + d/2 (log(2 pi) + 1), $ <eq:probe_score>
  retaining the higher finite score (falling back to analytic diagonal Laplace). Basins trailing far behind the leader are provisionally marked as dead traps.

=== Coordinate symmetry discovery, Reynolds metrics, and orbit spreading

Many posteriors come in exact copies. Exchanging mixture components, flipping the sign of a latent factor together with its loadings, or permuting hidden units in a neural network leaves the density unchanged. Every copy holds equal posterior mass, yet Markov chains rarely cross between them, and a scout mistakes copies for separate basins.

Right after scouting and before selecting a kernel---when the evaluation budget is uncapped and the target did not pass the constant-Hessian screen---Cascade searches for signed permutations $g(x)_i = s_i x_(sigma(i))$ ($s_i in {-1, +1}$, $sigma in S_d$) of the unconstrained coordinates that leave $ell$ invariant. Because signed permutations are orthogonal, gradients transform equivariantly: $nabla ell(g(x)) = g(nabla ell(x))$. Partitioning coordinates by values and gradients at symmetric test points never separates coordinates that a symmetry can swap. Ruling out symmetry when none exists takes 2--4 gradient evaluations; discovering generators takes up to roughly $40 d$ plus two calls per basin and coordinate, verifying every candidate against both $ell$ and $nabla ell$ at random points around the origin and inside every scouted basin.

Verified generators are closed into the finite group $G$ they generate, driving four steps:
+ *Basin folding.* Scouted basins in the same $G$-orbit collapse into one representative, turning a purely symmetric multimodal target into a unimodal one. When distinct non-equivalent basins remain, each basin's orbit size ($|G|$ divided by its stabilizer size) weights its mass and supplies charts to the multi-chart bridge (up to 24 charts).
+ *Single-copy alignment vs. connected symmetry and Reynolds-averaged metrics.* When symmetric copies are separated by barriers, warmup aligns chains into one representative copy so cross-copy spread does not inflate the fitted covariance. When chains already cross freely between copies (connected symmetry), Cascade skips forced alignment. Given any symmetric positive-definite inverse mass matrix $M^(-1)$, Cascade forms its exact Reynolds average over $G$:
  $ M_G^(-1) = 1/(|G|) sum_(g in G) Q_g M^(-1) Q_g^top, $ <eq:reynolds>
  where $Q_g$ is the signed-permutation matrix of $g$. Each term is congruent to $M^(-1) succ 0$, so $M_G^(-1)$ remains strictly positive definite, is $G$-invariant ($Q_g M_G^(-1) Q_g^top = M_G^(-1)$), preserves kinetic energy across copies, and makes preconditioned Hessians orthogonally similar across every copy.
+ *Uniform orbit spreading.* Under exact uniform sampling from $G$, because every $g in G$ preserves both Lebesgue measure and $p$, spreading transforms a draw law $Q$ into the exact posterior $p$ *if and only if* $Q$ already agrees with $p$ on every $G$-invariant set: it repairs imbalance between symmetric copies completely, while leaving non-symmetric basin-weight errors untouched. After production sampling finishes---except for the frozen Student-$t$ IMH kernel, whose mixture proposal already unfolds all symmetric copies directly---the implementation draws an independent element of $G$ for each sample via an IR-verified 32-bit multiply-shift index at each stabilizer-chain level (with bounded selection bias within $2^(-32)$ per choice).
+ *Runtime audit and invariant diagnostics.* Cascade re-checks 64 draws and their symmetry images during warmup and up to 256 draws after production; any mismatch discards the symmetry and reruns cleanly without it. Because spreading moves permuted coordinates independently across draws, Cascade computes an invariant mixing diagnostic as the maximum rank-normalized split-$hat(R)$ over $G$-invariant polynomial summaries (orbit sums of squares and sign-adjusted orbit sums), and practitioners should likewise assess mixing on $G$-invariant functions such as log-densities or predictions. Note that only signed permutations of unconstrained coordinates are detected; component swaps under a stick-breaking simplex transform of three or more weights are not signed permutations and remain untouched.

== Delegated kernels for heavy-tailed, multimodal, and Gaussian targets

Standard HMC is a general-purpose workhorse, not the best kernel for every geometry: its gradients vanish in heavy tails, it crosses high barriers slowly between modes, and it wastes leapfrog work on nearly quadratic targets. Right after scouting and symmetry folding, Layer 1 checks whether the target qualifies for one of three specialized kernels, falling back automatically to adaptive HMC whenever admission declines (exact numeric thresholds appear in @tab:defaults):

+ *Frozen Student-$t$ IMH fast path.* On heavy-tailed elliptical posteriors (and clean light-tailed multimodal mixtures in low dimensions), Cascade probes up to 8 surviving basins whenever scouting encountered no pruned-trap clutter. At each basin, evaluating the radial score $s(r) = -r partial_r ell(c + r u)$ at two dimension-scaled radii exploits an exact Student-$t_nu$ identity: with $p = nu + d$ and any unknown whitening scale $c > 0$,
  $ s(r) = (p r^2) / (c + r^2), $ <eq:radial_score>
  so two radial scores recover both $p$ and $c$ algebraically regardless of scale. An IR-verified predicate enforces $s_2 >= s_1$ to reject decreasing radial scores caused by mode interference. Candidate peaks must also pass empirical far-field gradient residual checks across multiple shells and a 96-draw held-out pilot checking relative ESS, cold IMH acceptance, maximum-to-mean weight ratio, and Pareto $hat(k)$. Admitted targets build a frozen Student-$t$ mixture proposal with Laplace-matched scale $L_Sigma = sqrt((nu + d) / nu) L_"Laplace"$ (unfolding any discovered symmetry copies directly into the mixture) and conservative degrees of freedom $nu' <= nu$. Under an exact Student-$t_nu$ target, $nu' <= nu$ guarantees pointwise tail domination; on general posteriors, the radial, gradient, and pilot checks act as empirical screens rather than global tail proofs. Production then runs 1-evaluation cached IMH moves interleaved with fixed-stride state-independent random-walk Metropolis rescue steps, preserving exact detailed balance. As proved in our companion formalization, empirical ESS on proposal draws alone cannot detect a completely missed mode, so this route relies on the preceding multi-start scout and symmetry unfolding for mode coverage.
+ *Tempered multi-chart bridge.* When at least two non-equivalent surviving basins have comparable mass, no pruned traps clutter three or more raw clusters, and a clear separating barrier exists ($d <= 96$), scouted basins and their local inverse-Hessian Cholesky factors $L_j$ hand off directly at zero extra evaluations. Each mode chart $T_j (z) = c_j + L_j F_j (z)$ applies a $C^2$ Johnson--Geyer radial tail map $F_j$ @johnson2012variable alongside one broad defensive chart (weight floored at $[2(B+1)]^(-1)$) to form a mixture reference $q = sum_j w_j q_j$ and residual $R(x) = ell(x) - log q(x)$. The tempered joint $Pi_beta (j, z) prop w_j phi(z) exp(beta R(T_j (z)))$ is exact at $beta = 0$ and has $x$-marginal $p$ at $beta = 1$. Cascade constructs an adaptive deterministic even-odd (DEO) ladder @syed2022nrpt $0 = beta_0 < dots < beta_M = 1$ ($M >= 2$), caches residual evaluations across bit-equivalent transitions, and pairs fixed-$z$ chart jumps and within-chart split-harmonic moves with conservative-$nu$ Student-$t$ IMH moves, returning unweighted draws from the $beta = 1$ chain.
+ *Constant-Hessian split-harmonic kernel.* On unimodal targets ($d <= 256$), a 16-evaluation directional central-difference screen tests curvature constancy. When it passes, Cascade builds a frozen mode-centered diagonal-plus-low-rank harmonic potential $U_0 (z) = 1/2 (z - c)^top A (z - c)$ and integrates its exact linear flow inside a palindromic Strang splitting $"kick"(h/2) compose "harmonic"(h) compose "kick"(h/2)$ on the residual potential $R(z) = -ell(z) - U_0 (z)$. A random-origin Metropolis orbit preserves exact target invariance even when the target is only approximately quadratic; whitening or acceptance failure falls back to adaptive HMC.

== Adaptive warmup: basin screening, funnel conditioning, and Fisher preconditioning

When no delegated kernel applies, Layer 1 runs four synchronized expanding-window warmup stages across $C$ chains (IR-verified stage schedule in Appendix A.1). On rough posteriors with multiple raw clusters, warmup-only tempered explorers ($beta = 0.25 -> 1$) help seed chains into the main typical set before adaptation freezes.

=== Warmup basin tournament and e-value screening

Diagonal probe scores like @eq:probe_score work well on axis-aligned Gaussians, but in $d >= 3$ their bias relative to true log mass is unbounded over correlated covariances---a correlated ridge can outscore a heavier spherical basin by any margin. Moreover, chains stuck in separate basins can each look well-mixed individually even when one basin holds negligible mass.

Whenever adaptive warmup runs with an uncapped evaluation budget, $d <= 80$, at least two scouted basins (including provisionally pruned traps), and remaining warmup time, Cascade runs a basin tournament before main adaptation and re-checks chains between warmup stages. Exploratory chains start from tempered, dispersed, and scouted positions; chains merge into the same basin only when no barrier separates them and their draws reach the same log-density level (keeping a climbing chain on a shoulder separate from a settled peak).

For a basin $B$ with restricted normalized density $p_B (x) = bold(1)_B (x) tilde(p)(x) / Z_B$ and a local full-support reference density $q$, the exact scale-equivariant bridge identity relates $Z_B$ to expectations under $q$ and $p_B$:
$ Z_B = c dot (EE_q [ bold(1)_B r / (r + c) ]) / (EE_(p_B) [ c / (r + c) ]), wide r(x) = tilde(p)(x) / q(x), quad c > 0. $ <eq:bridge>
Because we do not have an oracle for the basin indicator $bold(1)_B$ on reference draws, dropping $bold(1)_B$ from the numerator only increases the nonnegative integrand, yielding a conservative upper bound on the basin's log mass:
$ log Z_B <= log c + log EE_q [ r / (r + c) ] - log EE_(p_B) [ c / (r + c) ]. $ <eq:bridge_upper>
Cascade uses the empirical plug-in ratio to estimate relative basin masses and uses @eq:bridge_upper to drop only provably negligible basins: an upper bound on $log Z_B$ must lie more than $tau = 15$ nats below a lower bound on the total log mass $log Z$, guaranteeing $Z_B / Z <= e^(-15) approx 3.1 times 10^(-7)$ (checked by an IR-verified integer-millinat predicate). Both bounds are constructed from nonnegative *e-values*---products of per-draw betting factors whose expectation is at most $1$ under any candidate mass---so Markov's inequality bounds false-rejection probability at every sample size without variance estimates or tuned margins:
- *Lower bound on total mass:* Independent draws from $q$ satisfy $EE_q [tilde(p)/q] = Z$, yielding a lower bound on $log Z$ with no assumptions on the MCMC chains.
- *Upper bound on a single basin:* Betting against reference terms and on chain terms uses @eq:bridge_upper so the omitted indicator acts conservatively. Each chain in $B$ is judged individually and the widest bound counts, because pooling unmixed chains across different regions of $B$ can fail arbitrarily. Under idealized independent draws, each test drops a fixed non-negligible basin with probability at most $10^(-3)$.
- *Selected-window prefix trimming:* Before weighing a chain, Cascade repeatedly drops its older half whenever the two halves sit at different log-density levels. Because the retained window depends on the draws, each cut tightens the e-value threshold by a factor of $10$; by a geometric union bound, the total error probability across all possible windows remains within budget.

Two clear limitations bound this procedure. First, while the lower bound uses exact independent draws from $q$, the upper bound counts each autocorrelated chain by its estimated effective sample size as if those draws were independent---an approximation supported by simulations but not covered by a theorem. Second, no test can weigh a basin that no chain ever entered. If the bounds do not settle a basin within budget, it is retained and production chains are allocated across surviving basins in proportion to their estimated masses.

=== Black-box funnel conditioning

When no white-box funnel transform was installed ($d <= 64$), Cascade can install one of two frozen, strictly bounded coordinate transports during warmup before fitting the final mass matrix:
+ *Score-subspace conditional-Gaussian transport.* Exponential-precision hierarchical targets $ell(x) = q_0 (x) + exp(-2 a^top x) q_1 (x) + f(a^top x)$ (including rotated funnels and unknown-scale linear models) satisfy a rank-3 score signature along any line $x(s) = x_0 + s v$. Second differences along 7 equally spaced points cancel the affine term identically, producing a rank-3 projector $P_i$ containing the hidden driver $a$. Intersecting $m >= 3$ accepted lines recovers $a$ algebraically even if warmup chains never entered the narrow neck; three conditional score slices then build an exact inverse transport with a smooth $tanh$ log-scale bound (ratio cap $2^(26)$).
+ *Affine-equivariant subspace funnel flattening.* For scale--location children $U$ driven by an orthogonal direction $v$ under an unknown affine wrap, positions $x$ and scores $s$ satisfy $exp(-phi)(a^top x + c) + exp(phi)(s^top b) = 0$. Cascade recovers $(v, U)$ by canonical correlation, orthogonalizes the frame by Householder QR, fits a bounded scale law $phi(t) = B tanh((a t + c)/B)$ ($B = 26 log 2$) via Huber iteratively reweighted least squares, and gates deployment on a 3-fold chronological split of warmup chains: the first half fits, the third quarter selects children, and the final quarter accepts the *deployed bounded transform* only if it cuts central scale spread at least twofold.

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

Rather than a hard energy-error cutoff, Cascade uses a smooth level-acceptance probability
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

The production sampler embeds @eq:level_prob inside a recursive multinomial NUTS orbit following Bou-Rabee et al. @bourabee2026walnuts (§§3--4; full specification in Appendix B). In exact real arithmetic when every dyadic trial along the orbit is finite, time-reversibility gives $e_k (z', -p') = e_k (z, p)$, so Theorem 2(iv) makes each edge log-ratio for $k < K$ equal $log [(p_k (T_k x)) / (p_k (x))] = sum_(j < k) [log c_j (T_k x) - log c_j (x)]$; at the capped level $k = K$, $p_K (x) = product_(j < K) c_j (x)$ omits the terminal factor $a_K$ directly, yielding the same sum over $j < K$ and telescoping into the exact orbit Radon--Nikodym ratio under rerooting. Two implementation realities sit outside that idealized derivation: skipping an asymmetric nonfinite coarser trial at $j < k$ breaks forward/reverse support symmetry, and IEEE-754 rounding breaks exact involution of $T_k = R compose Phi_k$.

Three runtime mechanisms avoid paying micro-stepping overhead on smooth targets:
+ *Stage-3 WALNUTS escalation:* An IR-verified predicate turns WALNUTS on in Stage 3 only when post-midpoint warmup divergences reach at least 3 or a 1% rate, pairing dual averaging on $h$ with energy-error targeting on $delta$.
+ *Evidence-gated smooth fast paths:* Two IR-verified gates end warmup early once metric stability, step-size alignment, energy tails, log-density $hat(R)$, and zero late divergences all pass simultaneously, and disable WALNUTS micro-stepping in production whenever warmup shows smooth geometry with even tree depths.
+ *Cached subtree velocities and lock-free execution:* NUTS subtree merges cache endpoint velocities $M^(-1) p$ for the generalized no-U-turn check rather than recomputing matrix--vector products, and parallel chain workers evaluate through lock-free thread-local scratch state.

#algorithm(title: "Layer-1 Black-Box Adaptive Inference")[
  *Input:* Target oracle $(ell, nabla ell)$ on $RR^d$, chains $C$, draws per chain $N_"draw"$, budget $B_"max"$, root seed $s$.
  *Output:* Production draws $[C][N'][d]$ ($N' <= N_"draw"$) or abstention if $N' < 2$.
  + *Scouting and coordinate symmetry:* Run parallel L-BFGS scouts with barrier checks, annular-ridge restarts, plane-peak promotion, transverse-score discovery, and probe scoring @eq:probe_score. When the budget is uncapped and the Hessian is not constant, search for signed-permutation symmetries and fold equivalent basins into one representative.
  + *Delegated routing:*
    - If up to 8 surviving basins (without pruned-trap clutter) pass Student-$t$ radial probes @eq:radial_score, far-field gradient residuals, and the 96-draw held-out pilot, run the frozen Student-$t$ IMH kernel (unfolding symmetry copies directly into the proposal) with fixed-stride RWMH rescue.
    - Else if separated comparable-mass basins survive ($d <= 96$, no pruned-trap clutter), hand off directly to the tempered multi-chart bridge with adaptive DEO ladder and conservative-$nu$ Student-$t$ IMH moves.
    - Else if unimodal ($d <= 256$) and the 16-eval Hessian screen passes, run the split-harmonic Gaussian kernel (falling back to adaptive HMC on whitening or acceptance failure).
  + *Adaptive warmup:* When the budget is uncapped, $d <= 80$, at least two scouted basins (including provisionally pruned traps) exist, and warmup time remains, run the basin tournament, trim climbing prefixes with geometric level tightening, and drop only basins proved negligible via @eq:bridge_upper ($> 15$ nats below total mass). Advance $C$ chains across the four IR-scheduled warmup stages (skipping single-copy alignment when symmetry is connected). Optionally install bounded black-box funnel transports, fit dense Fisher @eq:dense_fisher, plate-shared, or block-low-rank @eq:bdlr metrics (applying Reynolds averaging @eq:reynolds under symmetry), escalate to Stage-3 WALNUTS when divergences warrant, and apply IR-verified smooth fast paths when eligible.
  + *Freeze, sample, and unfold:* Freeze all adaptation parameters, run $C$ parallel production chains with cached subtree velocities, spread draws uniformly across any verified symmetry group $G$ when applicable (auditing up to 256 draws), lift and map back to $RR^D$, or abstain if $N' < 2$.
]

= Output Contracts and Verification Boundaries

== Output contract separation

Variance-reduction methods such as randomized quasi-Monte Carlo and antithetic pairs can dramatically reduce expectation error, but their draws are negatively correlated and violate the assumptions behind standard posterior diagnostics and downstream uncertainty propagation. Cascade therefore separates posterior sampling from numerical integration through an IR-verified runtime gate:
- *Sample-batch contract (default):* Returns MCMC chains or exact conditional-Gaussian lifts and forbids digital-shift RQMC sequences and antithetic pairs from entering the batch.
- *Integral-estimation contract (opt-in):* Fits a frozen two-round defensive mixture proposal $q$ combining a regularized pilot Gaussian with a heavy-tailed $t_3$ component (scale multiplier 2.5, validation-selected weight $alpha in {0.02, 0.05, 0.12}$ bounded away from zero) @owen2000safe. Round 2 evaluates $R_0 = 8$ independent XOR digital-shift Sobol nets @joe2008sobol @dick2010digital with antithetic reflection, returning coordinate first and second moments, $log(R_0^(-1) sum_r hat(Z)_r)$, replicate-level Monte Carlo standard errors (delta method for $log hat(Z)$), descriptive Kish ESS, descriptive pooled PSIS $hat(k)$ @vehtari2024psis, and a normalization flag trusting target metadata.

#proposition(title: "Two-point antithetic separation and finite-grid XOR digital-shift unbiasedness")[
  (i) On the uniform two-point distribution, a paired antithetic sample $(X, 1 - X)$ of size 2 has exact total variation distance $"TV" = 1/2$ from an i.i.d. pair $(X_1, X_2)$ of size 2.
  (ii) For any nonempty $N$-point set ${u_1, dots, u_N}$ on a uniform $k$-bit binary grid ${0, 1}^k$, XORing each point with a uniform random shift $s ~ "Unif"({0, 1}^k)$ yields a uniform marginal at each point, so $N^(-1) sum_(i=1)^N f(u_i xor s)$ is unbiased for the grid average of $f$ without assuming independence across points.
]

#proof[
  For (i), $(X, 1 - X)$ puts mass $1/2$ on $(0, 1)$ and $(1, 0)$ and $0$ on $(0, 0), (1, 1)$, whereas $(X_1, X_2)$ puts $1/4$ on each outcome, giving $"TV" = 1/2 (1/4 + 1/4 + 1/4 + 1/4) = 1/2$. For (ii), $s |-> u_i xor s$ is a bijection on ${0, 1}^k$ for every $u_i$, so each $u_i xor s$ is uniform on ${0, 1}^k$; linearity of expectation gives unbiasedness.
]

Four caveats apply to the integral-estimation contract. Mapping 32-bit unsigned words to unit-interval midpoints introduces deterministic quadrature discretization error. Neither self-normalized moment ratios nor $log hat(Z)$ inherit linear unbiasedness from Proposition 4(ii). Finite second-moment conditions $integral (p^2 h^2 / q) dif z < infinity$ and $integral (p^2 / q) dif z < infinity$ are sufficient (not universally necessary) for finite i.i.d. ratio variance, and a $t_3$ defensive component does not dominate heavier tails such as Cauchy. Finally, replicate MCSE measures variability across the $R_0 = 8$ shifts conditional on Round 1 and ignores pilot uncertainty or missed modes.

== Mechanized verification and trust boundaries

Paper proofs and production code easily drift apart. Cascade pairs mechanized Lean 4 proofs of its mathematical claims with compiled Rust compiler-IR verification of its discrete control predicates (@tab:verif):

+ *Mechanized Lean 4 specifications.* Nineteen comparator specifications in the companion Lean 4.37.0 formalization check 395 comparator theorems, backed by 886 audited declarations (including the compiled-density audit certificates and heavy-tail Student-$t$ IMH formalizations). Every audited declaration compiles with zero `sorry` and depends solely on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`). Proofs cover exact real, measure-theoretic, finite-type, and bit-vector objects under their stated hypotheses; they do not bound IEEE-754 rounding, foreign-function calls, or unverified caller glue.
+ *Compiled Rust compiler-IR verification and Miri tests.* All discrete scheduling, indexing, bitmask, audit-gating, basin-exclusion, symmetry-selection, and heavy-tail admission predicates live in a shared zero-dependency Rust kernel crate called directly by Layer 1 and Layer 2. Twenty compiler-IR verification units checked via `cargo-anneal` cover every function of that crate. Twenty-five seeded mutation controls (mutating both Rust code and Lean specifications @jain2020mcoq) are rejected as logical proof failures (25/25 killed) rather than resource timeouts. Fourteen tests executed under Miri @miri2025 @jung2020stacked detect no undefined behavior on those tested discrete-kernel executions.

#figure(
  tab[
    #table(
      columns: (1.62fr, 1.04fr, 1.14fr, 2.00fr),
      align: (left, left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Verification Domain*], [*Tool & Scope*], [*Verified Inventory*], [*Checked Properties (and Exclusions)*]),
      table.hline(stroke: 0.5pt),
      [Adaptive HMC, WALNUTS, split-harmonic & Fisher / plate metrics], [Lean 4 (exact $RR$, measures, finite types)], [4 specs; 97 theorems], [Soft-level labelled Metropolis Boltzmann invariance, partial-orbit WALNUTS--NUTS bridge, split-harmonic reversibility, Fisher diagonal and subspace geometric-mean Riccati identity, plate-shared and block-congruence SPD/whitening, smooth-exit and smooth-disable equivalences (excludes IEEE-754 and asymmetric nonfinite trials)],
      [Structural IR, Schur, Woodbury, funnels & non-centering], [Lean 4 (exact $RR$, bit vectors)], [6 specs; 138 theorems], [Affine peeling plus non-centering bijection and log-det, partial centering optimum, Horseshoe cancellation, Schur quadratic completion, grouped-diagonal log-det gradient, Woodbury conditional covariance and matrix determinant lemma, CPR masked decoding, Householder QR, funnel holdout gate, Laplace score and counterexample, hyperplane barrier (excludes graph extractor and floating-point solves)],
      [Basin evidence, selected windows & coordinate symmetry], [Lean 4 (exact $RR$, measures, groups)], [3 specs; 68 theorems], [Unbounded diagonal-score bias in $d >= 3$, bridge scale invariance and upper bound, e-value lower and upper mass bounds, wrong-drop probability $<= delta$, geometric union bound for selected-window trimming, equivariant symmetry search, group closure, uniform orbit spreading iff-theorem, Reynolds-averaged $G$-invariant SPD metric (excludes ESS approximation and search completeness)],
      [Black-box transport, scouting, bridges & heavy-tail / compiled audits], [Lean 4 (exact $RR$, measures)], [3 specs; 56 comparator theorems (+ audited modules)], [Rank-3 score-line signature, projector intersection, conditional-Gaussian transport, Johnson--Geyer $C^2$ radial map, cached-residual bridge equality; audited modules add compiled-density TV/KL/Hellinger and Richardson arbitration bounds, Student-$t$ Laplace scaling, two-radius score recovery, IMH minorization, and pilot-blindness counterexample],
      [Output contracts, RQMC & evaluation risk], [Lean 4 (exact $RR$, bit vectors, finite types)], [3 specs; 36 theorems], [Antithetic $"TV" = 1/2$ and variance reduction, XOR digital-shift grid unbiasedness, sharp truncated-TV bounds, split-reference cross-risk unbiasedness (excludes continuous-grid quadrature error and self-normalized ratio bias)],
      [Discrete control predicates & UB tests], [`cargo-anneal` (Rust MIR -> Lean 4) & Miri], [20 MIR units; 25/25 mutants killed; 14 Miri tests], [Warmup stages, halving caps, low-rank budget, basin pruning and evidence exclusion, divergence escalation, smooth fast-path gates, Schur/CPR admission, compiled-density release and budget gates, uniform symmetry index, heavy-tail radial and IMH admission, output-contract gate, 1-round Philox, SoA indexing and slot-pool bitmasks (excludes caller rules and floating-point numerics)],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Mechanized verification inventory and trust boundaries. Across 19 Lean 4.37.0 comparator specifications (395 comparator theorems across the five Lean rows: $97 + 138 + 68 + 56 + 36 = 395$; 886 audited declarations total, standard axioms `[propext, Classical.choice, Quot.sound]` only, zero `sorry`) and 20 `cargo-anneal` compiler-IR units covering every discrete kernel function (25/25 killed mutants, 14 Miri tests), counts summarize checked scope rather than end-to-end floating-point sampler certification.],
) <tab:verif>

= Related Work

== Adaptive HMC, Fisher preconditioning, and local step sizes

Dynamic-trajectory HMC via NUTS @hoffman2014nuts @betancourt2017conceptual, as implemented in Stan @carpenter2017stan, adapts a global step size by dual averaging and fits a diagonal or dense mass matrix from warmup position variances. Seyboldt, Carlson, and Carpenter @seyboldt2026fisher showed that minimizing the Fisher divergence between the preconditioned posterior and a standard normal uses both draws and gradients, obtaining closed-form diagonal, dense, and diagonal-plus-low-rank estimators implemented in nutpie @seyboldt2025nutpie. Cascade builds directly on that Fisher geometric-mean estimator and extends it with coherence-gated subspace updates, exchangeable plate-shared block metrics, block-diagonal-plus-low-rank operators, and Reynolds averaging under discovered symmetries.

When curvature varies steeply across the typical set, as in Neal's funnel @neal2003slice @betancourt2015hamiltonian, any global step size trades divergences in narrow necks against slow movement in wide regions. Riemannian Manifold HMC @girolami2011rmhmc adapts the metric locally at the cost of higher-order derivatives and implicit integrators. Bou-Rabee, Carpenter, Kleppe, and Liu @bourabee2026walnuts introduced WALNUTS, choosing dyadic local step sizes along each orbit while preserving reversibility via level-selection weights (implemented in C++ in walnutpie @walnutpie2026). Other adaptive HMC and Langevin samplers target accelerator parallelism or non-reversible dynamics, including ChEES-HMC @hoffman2021chees, MEADS @hoffman2022meads, MALT @rioudurand2023malt, MCLMC @robnik2024mclmc, and MAMS @robnik2025mams, across JAX libraries such as NumPyro @phan2019numpyro and BlackJAX @cabezas2024blackjax. Quasi-Newton variational methods such as Pathfinder @zhang2022pathfinder offer fast Gaussian approximations and serve as standalone baselines. Cascade focuses on CPU inference: Layer 2 removes algebraic funnels first, Layer 1 flattens affine-obscured funnels during warmup, and bounded soft-randomized WALNUTS handles residual curvature changes.

== Automated reparameterization and conditional-Gaussian marginalization

Centered and non-centered parameterizations mix well in complementary data regimes @papaspiliopoulos2007general @yu2011center, and heavy-tailed shrinkage priors such as the Regularized Horseshoe @piironen2017sparsity create multi-level scale couplings that stall centered HMC. Black-box conditioning methods learn monotone transport maps @parno2018transport or neural normalizing flows (NeuTra @hoffman2019neutra) from pilot draws, paying variational fitting costs that can still under-cover sharp necks. White-box methods inspect the program directly: VIP @gorinova2020automatic tunes a continuous partial-centering family by variational inference, and Baudart et al. @baudart2021compiling showed that the Stan compiler's MIR supports compilation across backends. Cascade lowers Stan MIR into a front-end-agnostic dependency graph to build exact non-centering bijections with analytical VJP pullbacks and no variational loop.

For latent Gaussian models, INLA @rue2009inla and TMB @kristensen2016tmb pair sparse precision matrices with Laplace approximations, and Margossian et al. @margossian2020hamiltonian embedded adjoint-differentiated Laplace approximations inside Stan's HMC. Closest to our marginalization pass are automatic marginalization systems for MCMC: Lai, Burroni, Guan, and Sheldon @lai2023marginalized extract graphical structure to marginalize discrete and conjugate Gaussian variables inside HMC, and Lai, Domke, and Sheldon @lai2024mixed derive $O(N)$ marginalized HMC for linear mixed-effects models in NumPyro. Both operate inside generative probabilistic programming languages with direct symbolic factor access and forward-pass autodiff. Cascade instead targets compiled imperative Stan programs exposed through a first-order oracle (BridgeStan @roualdes2023bridgestan) and can also compile native batched densities audited against that oracle, combining distance-2 CPR coloring @curtis1974estimation @powell1979estimation @gebremedhin2005what, setup gradient secants, grouped symbolic diagonal precision tapes @griewank2008evaluating, Woodbury regression collapse, and exact conditional Gaussian lifting.

== Multimodal exploration, symmetries, variance reduction, and verification

Gradient-based chains cross high energy barriers slowly @yao2022stacking. Sequential Monte Carlo (SMC) samplers @delmoral2006smc @chopin2020smc, non-reversible parallel tempering (NRPT) with deterministic even-odd swaps @syed2022nrpt @surjanovic2022varpt, tail-lightening variable transforms @johnson2012variable, and adaptive multimodal MCMC @pompe2020multimodal address multimodality and heavy tails, while defensive mixture proposals bound importance weight ratios under tail domination @owen2000safe. Cascade separates exact signed-permutation symmetries from genuine asymmetric multimodality, folding copies before sampling and weighing genuinely distinct basins by bridge sampling and e-value bounds.

For posterior expectations and normalizing constants, RQMC with scrambled or digitally shifted Sobol nets @owen1995randomly @owen1997scrambled @joe2008sobol @dick2010digital @owen2017rhalton, Sequential Quasi-Monte Carlo @gerber2015sqmc, antithetic coupling @craiu2005antithetic, and zero-variance Stein control variates @mira2013zv @oates2017control can cut variance below $O(1/N)$ for smooth integrands, motivating Cascade's explicit output-contract boundary.

On the verification side, interactive theorem proving in Lean 4 @demoura2021lean4 with Mathlib @mathlib2020lean and Coq's MathComp-Analysis @affeldt2023measure, alongside ProbCompCert @tassarotti2023verified and MLCert @bagnall2019certifying, demonstrated mechanized reasoning for probabilistic compilation and generalization bounds. Cascade follows translation-validation and verify-the-checker principles @pnueli1998translation @necula2000translation, checking discrete control predicates directly on Rust compiler IR (complementing Aeneas @ho2022aeneas, Verus @lattuada2023verus, and Kani @vanhattum2022verifying) with mutation controls @jain2020mcoq and Miri @miri2025 @jung2020stacked. Our empirical protocol builds on rank-normalized split-$hat(R)$ and bulk/tail ESS @vehtari2021rank, PosteriorDB @magnusson2025posteriordb, large-scale diagnostic and benchmark studies @modrak2025sbc @sountsov2024modern @blessing2024beyond, nested $hat(R)$ @margossian2025nested, and earlier Bayesian workflow studies @scholz2025prediction @scholz2023misspecification.

= Empirical Evaluation

== Experimental protocol, scoring, and audit controls

We evaluate white-box and black-box Cascade through a metered multi-engine harness across 34 benchmark models in three suites: 20 core and PosteriorDB models on single-threaded and four-threaded lanes (40 targets, 8 seeds each), 7 compute-bound textbook models on the four-threaded lane (4 seeds each), and 7 applied and Bayesian neural network models on the four-threaded lane (8 seeds each). Five controls govern every comparison:

+ *Zero quarantined shards and zero calibration-drift violations.* Every evaluation ledger enforces a 5% host-calibration drift limit and quarantines shards that exceed it. Across all 12 ledgers analyzed here (textbook, 5 single-threaded core/PosteriorDB splits, 5 four-threaded core/PosteriorDB splits, and the applied/BNN suite), *zero shards were quarantined* and *zero shards exceeded the 5% drift limit* (maximum observed calibration drift across all 68 shard records is 4.84%). Note that the Student-$t$ frozen IMH fast path and Reynolds-averaged symmetry metric were finalized after this recorded benchmark sweep; their formalized properties (exact Student-$t$ two-radius recovery, Laplace-matched scaling, and IMH minorization; Reynolds-averaged SPD preservation, $G$-invariance, and Hessian spectral similarity) and discrete admission predicates are checked by Lean 4 proofs, compiler-IR proofs, and unit tests rather than reflected in the ledgers below.
+ *Benchmark parameterization and affine salting.* The 12 synthetic models in the 20-model suite, the 7 textbook models, and the 7 applied and BNN models are wrapped by the harness in a block-specific affine transformation $A = Q diag(s)$ (orthogonal $Q$, log-uniform scales $s in [0.5, 2]$) plus translation before exposing them to all samplers, mapping returned draws back to natural coordinates for scoring. The 8 PosteriorDB models run their original unsalted Stan programs. White-box Cascade can peel the added affine wrap from the program graph, whereas black-box engines sample in the salted coordinates directly. We therefore keep white-box and black-box Cascade strictly separated in every table and figure; on the 8 unsalted PosteriorDB models, white-box gains come purely from native model structure.
+ *Gold-standard reference pools.* Reference draws come from analytically equivalent reparameterized Stan models verified against natural log-densities across 32 test points to maximum scaled discrepancy $<= 3.98 times 10^(-16)$. Reference runs use 16 chains (48,000--160,000 draws, target acceptance 0.99--0.995, 0 divergences, $max hat(R) <= 1.0020$, $min "ESS"_"bulk" >= 10,809$), split into a calibration pool $A$ and disjoint evaluation halves from pool $B$.
+ *Split-reference Bias-ESS, ordinary bulk/tail ESS, and convergence criteria.* Given 64 bounded test functionals $f$ generated deterministically from the benchmark plan with calibration variance $V_f > 0$, each replicate $r in {1, dots, R}$ produces estimate $Q_(r f)$ scored against disjoint reference halves $A_(r f), B_(r f)$:
  $ M_f = 1/R sum_(r=1)^R (Q_(r f) - A_(r f))(Q_(r f) - B_(r f)), wide S = min_f min(N_"tot", V_f / max(M_f, V_f / N_"tot")), $ <eq:bias_ess>
  capped at $N_"tot" = 4,000$. Because $S$ takes the minimum over 64 functionals and caps at $N_"tot"$, it measures worst-case functional risk rather than chain autocorrelation. Alongside $S$, $S / "median"("wall_s")$, and $1000 S / "median"("evals")$, we report ordinary chain minimum bulk and tail ESS wherever recorded, and keep three status criteria distinct:
  - *Reliability pass:* A multi-test accuracy ladder at $N_"tot" = 4,000$ combining location, copula, sliced Wasserstein, maximum mean discrepancy, and target-specific checks with a floor at $S <= 2$.
  - *Lenient diagnostic cleanliness:* Folded rank-normalized split-$hat(R) <= 1.05$ with zero divergences (or missing divergence counts, as in walnutpie), or Pareto $hat(k) <= 0.5$ for unequal-weight SMC.
  - *Strict $hat(R) <= 1.01$:* Folded rank-normalized split-$hat(R) <= 1.01$ @vehtari2021rank.
+ *Metering reconciliation and like-denominator comparisons.* BridgeStan oracle evaluations are metered at the C ABI (charging 2 gradient equivalents per HVP). On the 40/54 white-box comparisons that run on native compiled densities, total evaluations combine worker-counted native compiled evaluations with C-ABI-metered oracle evaluations, and the meter-minus-worker check reconciles oracle calls specifically (median difference is 0 on 50/54 cases and slightly negative on 4/54, ranging from $-18.0$ to $-56.0$, meaning the worker reported slightly more oracle calls than the C-ABI meter). On the remaining 14/54 white-box comparisons and all black-box comparisons, every evaluation passes directly through the C-ABI meter. Because CmdStan counts CSV leapfrogs and JAX engines count logical sampler steps, cross-engine per-1k-evaluation ratios in @fig:textbook and @fig:paired are restricted strictly to the BridgeStan-family engines (combined compiled + C-ABI-metered oracle counts for white-box Cascade; C-ABI-metered counts for black-box Cascade, nutpie, and walnutpie), and per-1k columns are never bolded across heterogeneous denominators.

== Core and PosteriorDB suite (20 models $times$ 2 lanes = 40 targets)

We evaluate 20 models spanning development (6), validation (3), holdout (3), PosteriorDB (6), and PosteriorDB-holdout (2) splits across 8 seeds per model on single-threaded and four-threaded lanes (320 runs per full-coverage sampler). Because one holdout model (64D Skew Anisotropic) was inspected during development, the holdout split serves as a post-freeze confirmation split rather than a blind test. Stan, BridgeStan, BlackJAX NUTS, and NumPyro cover all 20 models; BlackJAX SMC covers 19/20 models (omitting the ARMA(1,1) PosteriorDB target).

On each lane, white-box Layer-1 routing selected the multi-chart bridge on 4/20 models (4D Multimodal, 10D Student-$t$ Mixture, 8D Bimodal Logistic Mixture, and 10D Rotated Logit-Beta Mixture), while coordinate symmetry folded the symmetric 2D Bimodal target into a single basin sampled by adaptive WALNUTS. The split-harmonic Gaussian kernel ran on 5/20 models (100D Ill-Conditioned Gaussian plus four hierarchical/banana targets rendered constant-Hessian after Layer-2 marginalization or non-centering: 10D Funnel, 16D Rotated Multi-Driver Funnel, 12D Twisted Banana, and 20D Crossed Hierarchy), and adaptive WALNUTS ran on the remaining 11/20 models. Black-box Layer-1 routing selected the multi-chart bridge on all 5/20 multimodal targets, the split-harmonic kernel on 1/20 (100D Ill-Conditioned Gaussian), and adaptive WALNUTS on 14/20.

#figure(
  image("../results/fig_suite_paired_ratios.pdf", width: 100%),
  caption: [Paired performance ratios relative to white-box Cascade across shared cases in the 20-model core and PosteriorDB suite (8 seeds per case) on single-threaded and four-threaded lanes. Points show medians and bars show unclipped interquartile ranges across shared cases (19 cases for BlackJAX SMC, 20 for all other peers). Column 3 restricts /1k ratios strictly to BridgeStan-family engines (combined compiled + metered oracle counts for white-box Cascade; C-ABI-metered counts for black-box Cascade, nutpie, and walnutpie). Values left of 1x favor white-box Cascade.],
) <fig:paired>

#figure(
  image("../results/fig_suite_pareto.pdf", width: 100%),
  caption: [Lenient diagnostic clean rate (% of runs passing $hat(R) <= 1.05$ with zero divergences) versus median Bias-ESS/s across evaluated cases on single-threaded (left) and four-threaded (right) lanes. The triangle with an asterisk marks BlackJAX SMC on its 19-case subset (scored by Pareto $hat(k) <= 0.5$ rather than chain $hat(R)$). Pathfinder is omitted because its diagnostic clean rate is unavailable. Both white-box and black-box Cascade occupy the top-right frontier on both lanes.],
) <fig:pareto>

@tab:suite, @fig:paired, and @fig:pareto summarize all 40 targets. Pooled across both lanes (320 runs), *white-box Cascade* passes 40/40 reliability screens, reaches *320/320 (100.0%)* clean runs (and *319/320* at strict $hat(R) <= 1.01$: 159/160 single-threaded, 160/160 four-threaded), and achieves median Bias-ESS 1,120.4 (1,081.7 single-threaded, 1,144.7 four-threaded), median Bias-ESS/s 10,300.6 (7,314.9 and 20,410.7), median Bias-ESS/1k 20.475 (combined compiled + metered oracle evaluations), and ordinary chain median minimum bulk/tail ESS of 3,680 / 3,017. Paired against nutpie across all 40 targets, white-box Cascade delivers a median *6.31$times$ Bias-ESS ratio* (winning 30/40; 7.56$times$ single-threaded, 4.97$times$ four-threaded) and a median *31.17$times$ Bias-ESS/s ratio* (winning 39/40; 36.58$times$ single-threaded, 22.91$times$ four-threaded).

*Black-box Cascade* also passes 40/40 reliability screens and reaches *315/320 (98.4%)* clean runs (300/320 at strict $hat(R) <= 1.01$), with median Bias-ESS 989.9 (982.8 single-threaded, 1,015.3 four-threaded), median Bias-ESS/s 5,322.8 (4,921.9 and 8,774.5), median Bias-ESS/1k 14.971, and ordinary chain median minimum bulk/tail ESS of 3,430 / 2,609. Paired against nutpie, black-box Cascade delivers a median *4.67$times$ Bias-ESS ratio* (winning 32/40) and *5.35$times$ Bias-ESS/s ratio* (winning 38/40). Closest full-coverage external peers are CmdStan diagonal (32/40 passes, 52.8% clean), NumPyro (29/40 passes, 56.9% clean), BlackJAX NUTS (29/40 passes, 55.0% clean), and nutpie (30/40 passes, 43.4% clean). On the 19-case subset shared with BlackJAX SMC, white-box Cascade reaches 19/19 passes and 152/152 (100.0%) clean on both lanes (median Bias-ESS 1,128.1 / 1,112.7), ahead of BlackJAX SMC (14/19 and 13/19 passes; 87.5% / 88.8% Pareto-$hat(k)$ clean; median Bias-ESS 99.1 / 138.7).

#figure(
  tab[
    #table(
      columns: (1.42fr, 0.38fr, 0.60fr, 0.86fr, 1.06fr, 1.14fr, 0.90fr),
      align: (left, center, center, right, right, right, right),
      table.hline(stroke: 1pt),
      table.header([*Engine (1-thr. / 4-thr.)*], [*Cases*], [*Pass*], [*Clean %*], [*Med B-ESS*], [*Med /s*], [*Med /1k#super[m]*]),
      table.hline(stroke: 0.5pt),
      [*Cascade (white-box)*#super[b]], [20], [*20* / *20*], [*100.0* / *100.0*], [*1,081.7* / *1,144.7*], [*7,314.9* / *20,410.7*], [19.691 / 23.272],
      [Cascade (black-box)#super[b]], [20], [*20* / *20*], [97.5 / 99.4], [982.8 / 1,015.3], [4,921.9 / 8,774.5], [15.130 / 14.961],
      [CmdStan (diagonal)], [20], [16 / 16], [52.5 / 53.1], [317.5 / 334.9], [186.4 / 383.2], [1.029 / 0.928],
      [CmdStan (dense)], [20], [13 / 13], [51.9 / 50.6], [241.2 / 197.6], [231.0 / 382.8], [1.082 / 0.977],
      [nutpie#super[b]], [20], [16 / 14], [42.5 / 44.4], [181.4 / 271.8], [249.0 / 814.2], [0.855 / 1.763],
      [BlackJAX NUTS], [20], [14 / 15], [55.6 / 54.4], [208.5 / 207.2], [24.9 / 40.2], [1.141 / 0.857],
      [NumPyro], [20], [15 / 14], [57.5 / 56.2], [141.2 / 171.8], [16.2 / 32.7], [0.818 / 0.698],
      [walnutpie#super[b]], [20], [7 / 6], [33.8 / 31.9], [16.1 / 16.3], [121.6 / 266.0], [0.364 / 0.296],
      [Pathfinder-8 @zhang2022pathfinder], [20], [6 / 6], [--- / ---], [2.4 / 3.4], [162.4 / 180.7], [--- / ---],
      table.hline(stroke: 0.4pt),
      [BlackJAX SMC#super[a]], [19], [14 / 13], [87.5 / 88.8], [99.1 / 138.7], [11.6 / 35.7], [0.073 / 0.156],
      table.hline(stroke: 1pt),
    )
  ],
  caption: [Aggregate metrics on the 20-model core and PosteriorDB suite (8 seeds/case), reported as single-threaded / four-threaded. Bold marks the leading full-coverage engine in comparable columns; #super[m]Med /1k is left unbolded because evaluation denominators differ across ecosystems (#super[b]BridgeStan-family rows count combined native compiled + C-ABI-metered oracle evaluations for white-box Cascade and C-ABI-metered evaluations for black-box Cascade, nutpie, and walnutpie). Pathfinder cleanliness and evaluation efficiency are unavailable (---). #super[a]BlackJAX SMC ran on 19/20 models (omitting ARMA(1,1)) and is scored by Pareto $hat(k) <= 0.5$; on that same 19-case subset, white-box Cascade scored 19/19 passes, 100.0% / 100.0% clean, and median Bias-ESS 1,128.1 / 1,112.7. Ordinary chain median minimum bulk/tail ESS is 3,680 / 3,017 (1-thr. and 4-thr.) for white-box Cascade, and 3,442 / 2,609 and 3,430 / 2,578 for black-box Cascade.],
) <tab:suite>

Three case-level patterns show how Layer 2 and Layer 1 work together:
+ *Multimodal discovery, symmetry folding, and bridging.* Barrier checks, transverse-score discovery, coordinate-symmetry folding, and the tempered multi-chart bridge solve all five multimodal targets in both white-box and black-box modes. On 8D Bimodal Logistic Mixture (4.623-nat midpoint barrier), white-box Cascade reaches 1,429.3 (1-thr.) and 1,689.8 (4-thr.) Bias-ESS with 8/8 clean and 8/8 $hat(R) <= 1.01$ on both lanes (black-box: 1,037.3 and 1,035.5, 8/8 clean), ahead of BlackJAX SMC (742.7 and 730.8) and nutpie (159.7 and 164.4). On 2D Bimodal, white-box coordinate symmetry folds both copies into one unimodal problem and spreads draws uniformly, reaching 1,254.0 and 1,381.8 (8/8 clean).
+ *Black-box vs. white-box on centered hierarchies.* On unsalted Centered Eight Schools, white-box Schur collapse eliminates 8 coordinates and reaches 946.2 (1-thr.) and 1,176.7 (4-thr.) Bias-ESS (8/8 clean, 8/8 $hat(R) <= 1.01$). Black-box Cascade's warmup funnel conditioning also solves the centered funnel without program access, reaching 1,385.2 (1-thr.) and 1,158.4 (4-thr.) with 8/8 clean, compared with nutpie's 50.0 and 37.7 (0/8 clean). On salted 10D Funnel, white-box non-centering makes the target Gaussian (split-harmonic kernel, 8/8 clean, 1,315.0 / 907.6), whereas black-box reaches 984.5 (7/8 clean) and 579.0 (8/8 clean).
+ *Smooth unimodal targets where nutpie achieves higher raw Bias-ESS.* On the 10/40 targets where nutpie exceeds white-box Cascade in raw Bias-ESS (including 100D Ill-Conditioned Gaussian: 1,755.2 vs 1,536.8 on 1-thr., 1,555.9 vs 1,225.2 on 4-thr.; 64D Skew Anisotropic: 1,545.5 vs 1,476.0 and 1,750.4 vs 1,089.0; GP Regression: 1,064.2 vs 561.7 and 1,368.2 vs 1,045.2; and four-threaded 4D Student-$t$ 358.6 vs 203.6), both engines are 8/8 clean, while white-box Cascade still leads in Bias-ESS/s on 39/40 targets.

== Compute-bound textbook suite (7 models $times$ 8 methods)

We evaluate seven compute-bound models drawn from applied Bayesian textbooks @gelman2020workflow @mcelreath2020rethinking @gelman2020ros: sparse $p > n$ Regularized Horseshoe (Sparse Horseshoe, $D = 244$), hierarchical Michaelis--Menten pharmacokinetic ODE (Hierarchical PK ODE, $D = 49$), three-regime hidden Markov model (Three-Regime HMM, $D = 42$), four-way crossed MRP logistic regression (Crossed MRP, $D = 95$, $N = 3,000$), measurement error with missingness (Measurement Error, $D = 199$), dyadic social-relations Poisson network (Dyadic Network, $D = 188$), and hierarchical right-censored Weibull survival (Weibull Survival, $D = 57$, $N = 1,000$). All eight samplers ran on the four-threaded lane across four seeds with zero quarantined shards and zero drift violations.

#figure(
  image("../results/fig_textbook_pointrange.pdf", width: 100%),
  caption: [Compute-bound textbook benchmark (7 models $times$ 8 methods, 4 seeds each on the four-threaded lane, zero quarantine). Left: aggregate Bias-ESS (circles) and unclipped min--max seed range (segments). Middle: aggregate Bias-ESS divided by median wall time. Right: aggregate Bias-ESS per 1k evaluations restricted strictly to BridgeStan-family engines (combined compiled + metered oracle counts for white-box Cascade; C-ABI-metered counts for black-box Cascade, nutpie, and walnutpie). Filled circles mark 4/4 clean seeds; open circles mark fewer than 4/4 clean.],
) <fig:textbook>

@fig:textbook and @tab:textbook report the results. *White-box Cascade* is the only tested sampler to pass reliability on all 7/7 models and wins Bias-ESS/s against every external peer on all 7/7 models. Its suite medians are 175.9 Bias-ESS, 75.07 Bias-ESS/s, 1.145 Bias-ESS/1k (combined compiled + metered oracle evaluations), 657.0 ordinary minimum bulk ESS, and 630.5 ordinary minimum tail ESS. Across all 28 runs, white-box Cascade achieves 26/28 clean runs with only 2 total divergences (1 on one seed of Three-Regime HMM and 1 on one seed of Weibull Survival; 0 divergences on the other 26 runs) and 16/28 runs at strict $hat(R) <= 1.01$ (4/4 on Measurement Error and Weibull Survival, 3/4 on Dyadic Network and Three-Regime HMM, 1/4 on PK ODE and Crossed MRP, and 0/4 on Sparse Horseshoe where median $max hat(R) = 1.0129$). All six external peers record 0/4 clean on Sparse Horseshoe, Hierarchical PK ODE, and Three-Regime HMM, with suite-wide clean rates from 0/28 (walnutpie) to 16/28 (NumPyro) and thousands of total divergences (3,340 for NumPyro up to 13,330 for nutpie).

*Black-box Cascade* passes 6/7 models, achieves 20/28 clean runs (13/28 at $hat(R) <= 1.01$, median bulk/tail ESS 290.9 / 314.3), and outperforms every external peer in Bias-ESS/s on all 6 passing models. Notably, basin-evidence screening allows black-box Cascade to solve Three-Regime HMM ($D = 42$) without program access (153.5 Bias-ESS, 4.17/s, 3/4 clean, 3/4 at $hat(R) <= 1.01$, bulk ESS 888.2), where all six external peers collapse at Bias-ESS $<= 0.3$ (0/4 clean). On Measurement Error ($D = 199$), black-box Cascade even exceeds white-box in Bias-ESS/s (236.83/s vs 156.81/s, both 4/4 clean), though white-box Schur collapse eliminates 180 latent variables and lifts ordinary bulk/tail ESS to 2,011.6 / 1,749.0 (nearly $4 times$ black-box's 531.5 / 753.3).

Black-box Cascade's single textbook failure marks a clear structural boundary: on *centered Sparse Horseshoe* ($D = 244$), without program access, black-box Cascade records 0/4 clean (median $max hat(R) = 1.634$, 296 total divergences, Bias-ESS 11.2, 195.3 s), matching all six black-box peers (0/4 clean, 2,307--10,209 divergences). White-box Cascade non-centers 120 horseshoe edges and reaches 148.8 Bias-ESS in 6.92 s (21.50/s, 4/4 clean, 0 divergences, bulk ESS 375.5, tail ESS 256.7), a $126 times$ wall-clock efficiency gain over the fastest external peer (CmdStan dense at 0.17/s).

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
      [Sparse Horseshoe (244)], [*148.8*], [*21.50*], [0.354], [4/4], [0/4], [376], [CmdStan dense (0/4)], [21.1], [0.17],
      [Hier. PK ODE (49)], [*147.2*], [*5.71*], [0.355], [4/4], [1/4], [326], [CmdStan dense (0/4)], [133.3], [2.48],
      [Three-Regime HMM (42)], [*277.2*], [*75.07*], [1.618], [3/4], [3/4], [657], [Pathfinder (---)], [0.1], [0.03],
      [Crossed MRP (95)], [172.2], [*55.27*], [1.038], [4/4], [1/4], [356], [CmdStan diag. (4/4)], [*321.9*], [11.34],
      [Measurement Error (199)], [188.4], [*156.81*#super[b]], [1.145], [4/4], [4/4], [2,012], [nutpie (4/4)], [*231.9*], [78.47],
      [Dyadic Network (188)], [*211.0*], [*149.71*], [1.804], [4/4], [3/4], [717], [nutpie (3/4)], [209.1], [55.19],
      [Weibull Survival (57)], [175.9], [*282.43*], [2.065], [3/4], [4/4], [663], [CmdStan dense (0/4)], [*229.0*], [43.05],
      table.hline(stroke: 0.5pt),
      [*Suite median (7)*], [*175.9*], [*75.07*], [1.145], [26/28], [16/28], [657], [CmdStan diag.#super[f] (15/28)], [157.9], [11.34],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Compute-bound textbook suite (four-threaded lane, 4 seeds, zero quarantine). Bold marks the larger value in each paired white-box (WB) vs. external peer column (Bias-ESS and /s); unpaired WB /1k (combined compiled + metered oracle evaluations) and ordinary chain min bulk ESS (WB Bulk) are unbolded. Per-row peers are the fastest external engine by Bias-ESS/s; #super[f]the suite-median row compares against a single fixed external comparator (CmdStan diagonal). White-box had 2 total divergences across 28 runs (1 on Three-Regime HMM, 1 on Weibull Survival). #super[b]Black-box Cascade reached 236.83/s (4/4 clean) on Measurement Error, 97.11/s (3/4) on Weibull Survival, 95.85/s (4/4) on Dyadic Network, 17.96/s (4/4) on Crossed MRP, 4.33/s (2/4) on PK ODE, 4.17/s (3/4) on Three-Regime HMM, and failed on Sparse Horseshoe (0.06/s, 0/4).],
) <tab:textbook>

== Classical applied and Bayesian neural network suite (7 models $times$ 8 seeds)

@tab:classic evaluates four classical hierarchical and latent models (Few-Group Hierarchy, Ordinal Regression, Hierarchical Signal Detection, and GP Lengthscale Funnel) and three non-identifiable Bayesian neural networks scored in held-out predictive function space (XOR-Moons BNN, Breast Cancer BNN, and Digits BNN) on the four-threaded lane across eight seeds.

On the four classical models, white-box Cascade passes 4/4 reliability screens with *31/32 (96.9%)* clean runs and only *1 total divergence* across 32 runs (26/32 at $hat(R) <= 1.01$), leading both CmdStan diagonal (7/32 clean, 2,698 divergences) and nutpie (0/32 clean, 2,438 divergences) in throughput on all 4 models. Black-box Cascade also passes 4/4 classical models with 26/32 clean (23/32 at $hat(R) <= 1.01$) and 92 total divergences.

On the three Bayesian neural networks, white-box Cascade passes all 3/3 reliability screens under the predictive function-space contract, whereas black-box Cascade and every external engine fail Digits BNN:
+ *Digits BNN:* White-box Cascade non-centers 592 weight edges and reaches *8/8* clean runs and *7/8* strict functional $hat(R) <= 1.01$ (median 1.0043, 0 divergences, bulk ESS 1,184) in *145.5 s* (mean NLL 0.2299, ECE 0.0802). By contrast, nutpie takes *1,536.7 s* (0/8 clean, functional $hat(R) = 1.898$, NLL 0.2323, ECE 0.0848, silent failure) and CmdStan diagonal takes *1,098.0 s* (0/8 clean, $hat(R) = 2.272$, NLL 0.2321, ECE 0.0832, silent failure); BlackJAX NUTS (2,128.7 s) and NumPyro (2,228.1 s) also fail at 0/8 clean. Without white-box non-centering, black-box Cascade fails Digits BNN as well (660.6 s, 1/8 clean, functional $hat(R) = 1.068$, NLL 0.2333, ECE 0.0838).
+ *Breast Cancer BNN:* White-box Cascade finishes in 64.2 s (5/8 clean, 4/8 strict $hat(R) <= 1.01$, median functional $hat(R) = 1.0103$, 9 total divergences, NLL 0.0921, ECE 0.0246), faster and better mixed than nutpie (195.7 s, 0/8 clean, $hat(R) = 1.582$, NLL 0.0919, ECE 0.0226) and CmdStan diagonal (238.6 s, 0/8 clean, $hat(R) = 1.529$), though 3/8 white-box seeds still fail the clean screen and predictive tail ESS remains degenerate.
+ *XOR-Moons BNN:* White-box Cascade reaches 8/8 strict functional $hat(R) <= 1.01$ (median 1.0017, bulk/tail ESS 3,292 / 2,822, 1.20 s, NLL 0.1130, ECE 0.0557), with 5/8 clean due to 9 total divergences across the 8 seeds (black-box: 6/8 clean, 2 divergences, 3.86 s). CmdStan diagonal achieves slightly higher raw functional Bias-ESS (210.4 vs 159.9) but 0/8 clean (73 divergences, 9.30 s), and nutpie records 0/8 clean (397 divergences, 8.39 s).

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
      [Few-Group Hierarchy], [*829.6*], [*13,496.2*], [9.672], [8/8], [21.0], [100.4], [0/8], [8.4], [91.8], [0/8],
      [Ordinal Regression], [*386.5*], [*2,251.0*], [3.771], [7/8], [285.3], [215.9], [1/8], [271.2], [371.4], [0/8],
      [Hier. Signal Detection], [*294.9*], [*329.0*], [1.463], [8/8], [155.0], [122.1], [0/8], [221.9], [161.7], [0/8],
      [GP Lengthscale Funnel], [516.4], [*902.6*], [2.827], [8/8], [958.6], [113.1], [6/8], [*1,338.1*], [170.4], [0/8],
      [XOR-Moons BNN (pred.)], [159.9], [*133.46*], [0.283], [5/8], [*210.4*], [22.63], [0/8], [120.0], [14.31], [0/8],
      [Breast Cancer BNN (pred.)], [24.2], [*0.38*], [0.013], [5/8], [24.5], [0.10], [0/8], [*26.9*], [0.14], [0/8],
      [Digits BNN (pred.)], [*22.7*], [*0.16*], [0.014], [8/8], [4.3], [0.00], [0/8], [4.1], [0.00], [0/8],
      table.hline(stroke: 0.5pt),
      [*Suite median (7)*], [*294.9*], [*329.0*], [1.463], [49/56], [155.0], [100.4], [7/56], [120.0], [91.8], [0/56],
      table.hline(stroke: 1pt),
    )
  },
  caption: [Seven-model classical applied and Bayesian neural network suite (four-threaded lane, 8 seeds per model; combined compiled + C-ABI-metered oracle counts on 6/7 models and C-ABI metering on 1/7 for white-box Cascade, C-ABI metering for nutpie, CSV leapfrogs for CmdStan diagonal). Bold marks the highest value across the three displayed engines in Bias-ESS and /s; unpaired WB /1k is unbolded. White-box Cascade passes 7/7 models (31/32 clean on classical models with 1 divergence; 49/56 clean overall, 45/56 at $hat(R) <= 1.01$, 19 total divergences); CmdStan diagonal and nutpie each pass 6/7 (failing Digits BNN) with 7/56 and 0/56 clean runs.],
) <tab:classic>

== Mechanistic ablation of first-order Schur evaluation

#figure(
  image("../results/fig_schur_ablation.pdf", width: 96%),
  caption: [Metered Schur evaluation ablation (C-ABI metering, 4 seeds) comparing non-centering only, finite-difference HVP (FD-HVP, measured on Measurement Error only), and unit-step secant plus symbolic diagonal precision. The Measurement Error secant-plus-symbolic arm ran solo on the ablation reference pool; matched concurrent reruns are needed to separate host-load effects from algorithmic speedup.],
) <fig:schur>

@fig:schur isolates the first-order Schur evaluation mechanism across four seeds. On Measurement Error ($D = 199$, $d_w = 180$ eliminated in one CPR color), enabling Schur collapse with BridgeStan's finite-difference HVP raises evaluation efficiency $1.65 times$ (0.307 to 0.506 Bias-ESS/1k) but lowers wall-clock throughput to $0.69 times$ (13.08 to 8.99 Bias-ESS/s; wall time 2.74 to 5.71 s) because each reduced request costs 16 inner gradient calls. Replacing FD-HVP with unit-step gradient secants and symbolic diagonal precision raises throughput to 24.91 Bias-ESS/s ($1.90 times$ over non-centering only, 2.52 s) and 0.563 Bias-ESS/1k ($1.83 times$). On Centered Eight Schools ($D = 10$, $d_w = 8$ eliminated), secant-plus-symbolic Schur lifts Bias-ESS from 464.1 to 821.3, Bias-ESS/s from 4,907 to 11,448 ($2.33 times$), and Bias-ESS/1k from 7.058 to 10.534 ($1.49 times$).

= Discussion and Limitations

Coupling white-box structural program analysis with black-box adaptive inference yields large accuracy and throughput gains without manual model rewriting. Across 40 core and PosteriorDB targets, white-box Cascade achieves 320/320 clean runs (319/320 at $hat(R) <= 1.01$) with a 6.31$times$ median Bias-ESS gain and 31.17$times$ median Bias-ESS/s gain over nutpie. On the textbook suite it wins all 7/7 throughput comparisons, and on Digits BNN it reaches 8/8 clean predictive convergence in 145.5 s where every external peer fails after 1,098--2,228 s. Even without program access, black-box Cascade reaches 315/320 clean runs on the core and PosteriorDB suite and passes 6/7 textbook models, including Three-Regime HMM.

Five concrete limitations bound these results:
+ *Affine salting and factorial attribution.* The harness wraps the 12 synthetic, 7 textbook, and 7 applied/BNN models in affine salting while leaving the 8 PosteriorDB models unsalted. White-box gains on salted suites therefore combine affine-salt removal with native hierarchical reparameterization, marginalization, and compiled densities. A matched factorial study comparing affine peeling alone, full Layer-2 passes, and manual expert reparameterizations in both natural and salted coordinates remains needed to separate each effect. On the 7-model textbook suite, four seeds per model also carry wide binomial uncertainty (4/4 has an exact two-sided 95% lower confidence bound near 0.40).
+ *Black-box failure boundaries and strict $hat(R) <= 1.01$ mixing.* Without program access, black-box Cascade cannot overcome high-dimensional multi-scale shrinkage funnels such as centered Sparse Horseshoe (0/4 clean, matching all black-box peers) and fails Digits BNN (1/8 clean, silent failure). Even with white-box analysis, 16/28 textbook runs reach strict $hat(R) <= 1.01$ at fixed 1,000-draw chains (0/4 on Sparse Horseshoe, 1/4 on PK ODE and Crossed MRP), two textbook runs record a single divergence, and Breast Cancer BNN still shows 3/8 non-clean seeds with degenerate predictive tail ESS.
+ *Components finalized after the recorded benchmark sweep.* The Student-$t$ frozen IMH fast path and Reynolds-averaged symmetry metric were finalized after the recorded 34-model sweep. Their formalized properties---exact Student-$t$ two-radius recovery, Laplace-matched scaling, and IMH minorization, together with Reynolds-averaged SPD preservation, $G$-invariance, and Hessian spectral similarity---and discrete admission predicates are checked by Lean 4 and compiler-IR proofs and unit tests, while their end-to-end benchmark impact awaits the next full sweep.
+ *Weighted WALNUTS edge cases, ESS approximations, and calibration audits.* Theorem 2 certifies the labelled Metropolis kernel using the soft level law, while the production weighted WALNUTS tree relies on finite-trial rerooting assumptions that break if a coarser trial fails asymmetrically. Similarly, the basin-evidence upper bound approximates autocorrelated chains by their estimated effective sample size, and compiled-density audits cannot detect discrepancies outside the visited region. Enforcing symmetric rejection on nonfinite reverse trials, running simulation-based calibration @modrak2025sbc across delegated routing and conditional lifts, and measuring integral-estimation MCSE coverage remain open work.
+ *Front-end and hardware scope.* Layer 2 currently consumes Stan MIR and restricts Schur and Woodbury collapse to zero-opaque quadratic blocks. Connecting Python array-tracing front-ends (JAX and PyTensor) to the program dependency graph and extending bounded adaptive-leapfrog NUTS to GPU execution are left for future work.

= Software and Reproducibility

The reference implementation of Cascade is released under the Apache-2.0 license in the Numenomics Rust library (with Rust, Python, R, Julia, C, BridgeStan, and WebAssembly bindings). All 19 Lean 4 comparator specifications and `Cascade/Audit.lean` reside in the companion proof repository (Pudding), and the metered benchmark harness, reference pools, and zero-quarantine evaluation ledgers reside in the APIN evaluation repository. A versioned reproducibility supplement accompanying this manuscript archives exact build identifiers, target and reference-pool fingerprints, CSV extraction and figure-generation scripts, seed manifests, and proof build receipts.

#heading(level: 1, numbering: none)[Appendix A: Implementation Details, Default Thresholds, and Structural Rules]

#heading(level: 2, numbering: none)[A.1 Default thresholds, dimension caps, and admission screens]

@tab:defaults collects the default tuning parameters, dimension caps, and admission gates used across Layer 2 and Layer 1.

#figure(
  tab[
    #table(
      columns: (1.55fr, 1.35fr, 2.70fr),
      align: (left, left, left),
      table.hline(stroke: 1pt),
      table.header([*Component*], [*Scope / Trigger*], [*Default Parameters and Admission Gates*]),
      table.hline(stroke: 0.5pt),
      [Schur diagonal fast path], [Zero opaque leaves], [$d_w >= 4$, $2 d_w >= D$, $d_u >= 1$, $d_w <= 4096$, $<= 4$ precision parents; bit-plane $plus.minus 1$ probes for $k < min(ceil(log_2 d_w), 8)$ plus 1 splitmix64 Rademacher probe ($d_w >= 3$), $10^(-7)$ relative tolerance],
      [Woodbury collapse], [Zero opaque leaves], [$N < P <= 256$ conditionally Gaussian linear regression blocks],
      [Compiled density audit], [Complete lowered model], [Pre-run: 8 random probes at scales $[0.1, 2.0]$, $>= 4$ pass (rounding allowance); Post-run: up to 16 evenly spaced draws/chain (including last), $|Delta ell| <= 10^(-4)$; collapsed runs enforce @eq:collapsed_audit],
      [Multi-start scout], [All Layer-1 runs], [$n_"starts" = 16$ ($d <= 64$), $12$ ($65 <= d <= 128$), $8$ ($d > 128$); $s_j in [10^(-2), 10^2]$; $k_"probes" = min(max(d, 8), 24)$ at $m in {1.0, 0.35}$ (requiring $>= floor(k_"probes"/2)$ finite); dead-trap gap $> max(15, 0.35 d)$ nats; transverse discovery $d <= 32$],
      [Coordinate symmetry], [Uncapped budget, non-constant Hessian], [Signed permutations of unconstrained coordinates; up to 24 unfolded bridge charts; 64 warmup and up to 256 post-run audit draws; excluded from post-run spreading under frozen Student-$t$ IMH],
      [Frozen Student-$t$ IMH], [$d <= 96$ (light-tailed mixtures $d <= 16$), no pruned-trap clutter], [Probes up to 8 surviving basins; two-radius radial score ($s_2 >= s_1$); far-field gradient residual $<= 0.25$; 96-draw held-out pilot: rel. ESS $>= 0.35$, cold IMH accept $>= 0.70$, $max_w / "mean"_w <= 5.0$, Pareto $hat(k) <= 0.50$; RWMH rescue every 16 steps],
      [Multi-chart bridge / Split-harmonic], [Bridge: $d <= 96$, barrier $> 2.0$ nats; Split-harm.: $d <= 256$], [Bridge: adaptive DEO ladder $M >= 2$, defensive weight $>= [2(B+1)]^(-1)$, Pareto-$hat(k)$ cap on $nu$ when $hat(k) > 0.35$; Split-harmonic: 16-eval directional central-difference screen],
      [Warmup schedule & basin tournament], [4 synchronized stages; tournament: uncapped, $d <= 80$, $>= 2$ basins], [Default $n_"warm" = 640$; stage endpoints $floor(n_"warm"/8)$, $3 floor(n_"warm"/8)$, $n_"warm" - floor(n_"warm"/4)$, $n_"warm"$; basin drop gap $tau = 15$ nats ($<= 10^(-3)$ wrong-drop target), $10 times$ tightening per prefix cut],
      [Black-box transports & metrics], [Transports: $d <= 64$, no WB funnel; Metrics: $N_"pool" >= 48$], [Transport log-domain cap $B = 26 log 2$; 3-fold funnel holdout requires $>= 2 times$ scale-spread reduction; Dense Fisher: $d <= min("cap", 200)$ (default 100), $N_"pool" >= max(64, 6 d)$; Plate-shared: $d > 100$; Block-low-rank: $r <= min(r_"max", floor(d/2), floor(N_"pool"/8))$ (cap 36, high-$d$ 48)],
      [WALNUTS & smooth gates], [Escalated in Stage 3 if divs $>= 3$ or $>= 1\%$], [Halving cap $K <= 5$ (late divs), $<= 4$ (uneven depth), $<= 3$ (calm); smooth early-exit and WALNUTS disable require metric stability, aligned $h$, clean energy tails, clean log-density $hat(R)$, and zero late divergences],
      table.hline(stroke: 1pt),
    )
  ],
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
