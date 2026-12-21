# Literature Review: Compiler IR, White-Box Geometry, Formal Verification, and High-Performance Systems for Cascade v0.6 / v0.6.1

> **Scope:** Primary-source literature synthesis and verified BibTeX bibliography for the flagship paper announcing **Cascade v0.6 / v0.6.1** (`Numenomics`), covering: (1) compiler IR, automated/white-box reparameterization, and hierarchical geometry; (2) conditional-Gaussian marginalization, Laplace/Schur collapse, sparse Hessian coloring, and algorithmic differentiation; (3) formal verification of probabilistic, statistical, and numerical software; and (4) high-performance systems, SIMD, and deterministic/reversible floating-point arithmetic in MCMC.

---

## Part A: Thematic Synthesis

### 1. Compiler IR, Automated / White-Box Reparameterization, and Hierarchical Geometry

#### 1.1 The Geometric Pathology of Hierarchical Models: Centered vs. Non-Centered Parameterizations
The central geometric obstacle in Bayesian hierarchical modeling is the strong, nonlinear coupling between latent group-level effects and their scale hyperparameters. Neal~\cite{neal2003slice} crystallized this pathology with his celebrated *funnel* benchmark, in which a log-scale parameter $v \sim \mathcal{N}(0, 9)$ governs the variance of $n$ conditionally Gaussian coordinates $x_i \mid v \sim \mathcal{N}(0, e^v)$: as $v$ becomes negative, the conditional scale collapses exponentially, creating a narrow neck of high curvature alongside a wide mouth of low curvature. Papaspiliopoulos, Roberts, and Sköld~\cite{papaspiliopoulos2007general} formalized this tension across general hierarchical structures by contrasting *centered parameterizations* (CP, where observations depend on latent effects $\theta$ whose prior depends on hyperparameters $\phi$) against *non-centered parameterizations* (NCP, where latent effects are rewritten as deterministic transformations $\theta = g(\tilde{\theta}, \phi)$ of prior-independent standard variables $\tilde{\theta}$). They demonstrated that CP and NCP are complementary regimes: CP mixes well when data are strongly informative (tight likelihood), whereas NCP mixes well when data are weak or sparse (prior-dominated). Building on this duality, Yu and Meng~\cite{yu2011center} proposed the *Ancillarity–Sufficiency Interweaving Strategy* (ASIS), which alternates MCMC updates across both sufficient (CP) and ancillary (NCP) parameterizations within each iteration to achieve uniformly strong mixing across both data regimes.

For gradient-based Hamiltonian Monte Carlo (HMC), Betancourt and Girolami~\cite{betancourt2015hamiltonian} showed that the funnel pathology is even more acute than in random-walk or Gibbs samplers: a symplectic leapfrog integrator with fixed global step size $\epsilon$ cannot simultaneously maintain stability in the high-curvature neck (which demands exponentially tiny $\epsilon$) and efficiently traverse the wide mouth, resulting in divergent transitions and systematic bias in tail expectations. They identified non-centered reparameterization as the primary geometric remedy for weakly identified hierarchies and highlighted the extreme multi-scale coupling induced by heavy-tailed shrinkage priors. Piironen and Vehtari~\cite{piironen2017sparsity} further sharpened this analysis for sparse regression via the *Regularized (Finnish) Horseshoe* prior, where local shrinkage scales $\lambda_j$ are regularized by a slab parameter $c$ to form $\tilde{\lambda}_j^2 = c^2 \lambda_j^2 / (c^2 + \tau^2 \lambda_j^2)$, preventing runaway coefficient estimates in weakly identified models while still inducing multi-level scale–location dependencies $\beta_j = z_j \tau \tilde{\lambda}_j$ that severely challenge un-reparameterized HMC.

#### 1.2 Automated Reparameterization and Learned Transport Maps
Because manually switching between CP and NCP is brittle and error-prone—especially for nested hierarchies and shrinkage priors—two research lines emerged to automate geometric conditioning:

1. **Black-box learned transport maps:** Parno and Marzouk~\cite{parno2018transport} constructed adaptive lower-triangular monotone polynomial transport maps from early MCMC iterates to push a complex target back toward a standard Gaussian before resuming sampling. Hoffman et al.~\cite{hoffman2019neutra} introduced *NeuTra*, fitting a normalizing-flow bijection (inverse autoregressive flow) via variational inference to precondition HMC in an approximately isotropic latent space. While expressive, purely black-box transport approaches incur substantial fitting overhead, can miss sharp funnel necks when variational objectives underestimate tail mass, and offer no exact algebraic guarantee that a known hierarchical scale–location singularity has been eliminated.
2. **White-box / program-level reparameterization:** Gorinova, Moore, and Hoffman~\cite{gorinova2020automatic} introduced *Variational Inference-based Reparameterisation* (VIP), which inspects a probabilistic program's graphical structure to parameterize a continuous family of partially centered/non-centered interpolations $\theta = \lambda \theta_{\text{CP}} + (1-\lambda)\theta_{\text{NCP}}$ and tunes $\lambda \in [0,1]$ via variational inference. Crucially, VIP demonstrated that compiler-visible program structure can expose exact reparameterization opportunities that black-box samplers can only approximate.

#### 1.3 Probabilistic Compiler Architectures (`stanc3` and MIR)
Modern probabilistic programming languages rely on multi-stage compiler intermediate representations to decouple modeling syntax from inference backends. Stan~\cite{carpenter2017stan} established imperative log-density programs with automatic constraint transforms and reverse-mode automatic differentiation as a standard scientific computing interface. Its OCaml-based third-generation compiler, `stanc3` (whose Middle Intermediate Representation, MIR, is documented in the official repository and leveraged for cross-PPL compilation by Baudart et al.~\cite{baudart2021compiling}, alongside earlier density-compiler formalizations such as SlicStan by Gorinova, Gordon, and Sutton, POPL 2019), lowers typed Stan ASTs into an explicitly typed, block-structured MIR before performing whole-program optimizations and C++ code generation. Baudart et al.~\cite{baudart2021compiling} demonstrated that intercepting `stanc3`'s MIR enables compiling Stan models into generative probabilistic backends (Pyro/NumPyro), proving the viability of `stanc3` MIR as a clean compiler boundary.

#### 1.4 Positioning Cascade v0.6 / v0.6.1
Cascade v0.6 / v0.6.1 bridges the gap between purely black-box inference (Layer 1: Adaptive-WALNUTS) and brittle ad-hoc model rewriting by introducing an **always-on Layer-2 white-box IR pipeline** (`stanc3 --debug-mir` $\rightarrow$ PPL-agnostic `ModelGraph`):
- **Pass 0 (Affine peeling):** peels leading dense or structured affine coordinate maps $u = A z + b$ before structural analysis, recovering axis-aligned sparsity that would otherwise obscure hierarchical factorizations.
- **Pass 1 (Kahn-ordered structural hierarchical non-centering):** traverses the extracted parameter dependency DAG in topological order (Kahn's algorithm) to extract exact lower-triangular scale–location bijections—explicitly covering nested funnels, Regularized/Finnish Horseshoe couplings~\cite{piironen2017sparsity}, and chained bivariate Cholesky blocks—together with exact analytical vector–Jacobian product (VJP) pullbacks and log-determinant Jacobians. Unlike NeuTra~\cite{hoffman2019neutra} or polynomial transport maps~\cite{parno2018transport}, Pass 1 requires zero variational training iterations to resolve exact algebraic funnels; unlike VIP~\cite{gorinova2020automatic}, it operates directly on a PPL-agnostic `ModelGraph` lowered from `stanc3` MIR and falls back transparently and soundly to Layer-1 black-box inference whenever structural admissibility checks fail.

---

### 2. Conditional-Gaussian Marginalization, Laplace/Schur Collapse, Sparse Hessian Coloring, and Algorithmic Differentiation

#### 2.1 Marginalizing Latent Gaussian Structure: INLA, TMB, and Embedded Laplace in HMC
Many large-scale hierarchical, spatial, and temporal Bayesian models are *latent Gaussian models* (LGMs), where a high-dimensional latent field $x \in \mathbb{R}^m$ has a conditionally Gaussian prior given low-dimensional hyperparameters $\phi \in \mathbb{R}^p$. Rue, Martino, and Chopin~\cite{rue2009inla} revolutionized inference for LGMs with *Integrated Nested Laplace Approximations* (INLA), exploiting sparse Gaussian Markov random field (GMRF) precision matrices and nested Laplace approximations to integrate out $x$ deterministically—achieving orders-of-magnitude speedups over full-space MCMC when $x$ is high-dimensional and $\phi$ is low-dimensional. Kristensen et al.~\cite{kristensen2016tmb} generalized this paradigm in *Template Model Builder* (TMB), pairing C++ reverse-mode algorithmic differentiation (`CppAD`) with automatic sparsity detection and nested Laplace marginalization of arbitrary user-specified random-effects blocks, computing exact gradients of the Laplace-approximated marginal likelihood with respect to $\phi$.

To restore exact asymptotically unbiased MCMC over hyperparameters (or non-Gaussian extensions) while retaining the geometric benefit of eliminating latent Gaussian directions, Margossian, Vehtari, Simpson, and Agrawal~\cite{margossian2020hamiltonian} introduced *Hamiltonian Monte Carlo using an adjoint-differentiated Laplace approximation* (embedded Laplace in Stan). By applying an adjoint-state differentiation formula to the inner Newton mode-finder, they differentiated the marginal log-posterior $\log \tilde{p}(\phi \mid y)$ with respect to high-dimensional hyperparameters $\phi$ without differentiating through every inner Newton iteration.

#### 2.2 Sparse Derivative Computation, Graph Coloring, and Algorithmic Differentiation
When the latent conditional distribution is *exact* Gaussian—so the conditional log-density is strictly quadratic in $x$—the Laplace approximation is not merely an approximation but an **exact analytical Schur complement** (exact Gaussian marginalization), reducing the log-density evaluation to solving a linear system governed by the conditional precision matrix $Q(\phi) = -\nabla^2_{xx} \log p(x, \phi \mid y)$ and adding $-\frac{1}{2}\log \det Q(\phi)$. Forming sparse Hessians or Jacobians efficiently is a classical pillar of numerical analysis and algorithmic differentiation (AD)~\cite{griewank2008evaluating}:
- Curtis, Powell, and Reid~\cite{curtis1974estimation} (CPR) showed that a sparse Jacobian can be recovered from far fewer directional perturbations (or matrix–vector products) than its column dimension by partitioning structurally orthogonal columns into color classes.
- Powell and Toint~\cite{powell1979estimation} extended sparse compression to symmetric Hessians via triangular substitution and symmetry-exploiting colorings.
- Gebremedhin, Manne, and Pothen~\cite{gebremedhin2005what} unified sparse Jacobian and Hessian recovery into a systematic graph-coloring taxonomy—showing that direct recovery of a sparse Jacobian corresponds to *distance-2 coloring* of a bipartite graph, while direct and substitution-based recovery of a sparse symmetric Hessian correspond to *star coloring* and *acyclic coloring* of the adjacency graph.
- Griewank and Walther~\cite{griewank2008evaluating} established the foundational complexity theory of forward- and reverse-mode AD, proving that reverse-mode gradient evaluation costs a small constant multiple of primal evaluation independent of input dimension, and formalizing Hessian–vector products and edge-pushing/checkpointing strategies for second-order derivatives.

#### 2.3 Positioning Cascade v0.6 / v0.6.1
While INLA~\cite{rue2009inla}, TMB~\cite{kristensen2016tmb}, and embedded-Laplace HMC~\cite{margossian2020hamiltonian} rely on user-annotated random-effects blocks or approximate Laplace integrals for general non-Gaussian likelihoods, **Cascade v0.6 Pass 2 (Certified Conditional-Gaussian Schur Collapse)** performs *automatic, exact* Gaussian marginalization directly from the `ModelGraph` IR:
1. **Zero-opaque soundness gate:** Pass 2 requires *zero opaque leaves* touching the candidate eliminated block—a structural precondition statically enforced by `numenomics-kernels`'s formally verified checkers (`v06_ir_pass_admit_structural`, `v06_schur_block_dims_valid`, and `v06_cpr_color_conflict` for distance-2 CPR coloring). If any unmodeled or non-quadratic term touches the block, Pass 2 cleanly declines collapse rather than silently introducing Laplace approximation bias.
2. **Exact diagonal/structured precision recovery at minimal oracle cost:** For certified diagonal conditional-Gaussian blocks, Cascade combines an **exact unit-step gradient secant** (`ExactSecant`) with setup-verified **symbolic diagonal precisions** (`SymbolicDiagPrec`) compiled into zero-allocation reverse-mode tapes (`CompiledScalarExpr`). Because a strictly quadratic conditional log-density has constant second derivative along $x$, the secant identity recovers the exact conditional precision and linear term in **2 metered gradient evaluations per reduced HMC/WALNUTS step** and **1 gradient evaluation per exact conditional-Gaussian lift** back to the full posterior space—providing exact marginalization with zero iterative Newton inner loop and zero approximation error.

---

### 3. Formal Verification of Probabilistic, Statistical, and Numerical Software

#### 3.1 Interactive Theorem Proving and Mechanized Measure Theory
Formal verification of statistical and numerical software rests on interactive theorem provers capable of expressing both executable algorithms and measure-theoretic/real-analytic mathematics. de Moura and Ullrich~\cite{demoura2021lean4} introduced **Lean 4**, a dependently typed theorem prover and functional programming language with a small trusted kernel, extensible metaprogramming, and efficient C code generation. Built atop Lean, the **mathlib** community~\cite{mathlib2020lean} developed a unified, large-scale mechanized mathematical library spanning algebra, topology, analysis, measure theory, and probability. In parallel within Coq, Affeldt and Cohen~\cite{affeldt2023measure} formalized measure construction by Carathéodory extension and Lebesgue integration in **MathComp-Analysis**, laying formal foundations for probabilistic reasoning in dependent type theory.

#### 3.2 Verified Probabilistic Compilers and Statistical Algorithms
Applying formal verification directly to probabilistic programming and statistical computation is a rapidly maturing frontier:
- **ProbCompCert:** Tassarotti and Tristan~\cite{tassarotti2023verified} built and verified in Coq a compiler for a subset of Stan (*ProbCompCert*) targeting CompCert C, proving semantic preservation of density compilation and constrained-to-unconstrained parameter transformations—even uncovering a subtle specification bug in the official Stan language manual during mechanization.
- **Certifying statistical and ML procedures:** Bagnall and Stewart~\cite{bagnall2019certifying} demonstrated with *MLCert* in Coq that end-to-end statistical generalization bounds and executable learning procedures can be mechanically certified and extracted to runnable code.

However, full end-to-end verification of a high-performance, continuously evolving production compiler and inference engine remains prohibitively expensive when every heuristic pass and floating-point kernel must be proved from scratch.

#### 3.3 Translation Validation, Verify-the-Checker, and Mutation Testing of Specifications
Compiler verification offers a pragmatic architectural alternative to full compiler mechanization: **translation validation**, pioneered by Pnueli, Siegel, and Singerman~\cite{pnueli1998translation} and scaled to optimizing compilers by Necula~\cite{necula2000translation}. Rather than proving an entire complex optimizer correct for all inputs, translation validation pairs an untrusted transformation pass with a small, formally verified *validator/checker* that certifies each concrete transformation instance (or guards admission of each optimization).

Equally critical is auditing the *strength* of formal specifications themselves: a vacuous precondition or overly weak postcondition allows proofs to pass even when the implementation is broken. Jain et al.~\cite{jain2020mcoq} addressed this in *mCoq*, pioneering mutation analysis for Coq verification projects by systematically injecting semantic mutations into definitions and checking whether the formal proofs fail ("kill" the mutant), exposing specification gaps analogous to classical software mutation testing (surveyed by Jia and Harman, IEEE TSE 2011).

#### 3.4 The Rust Verification Ecosystem
Rust's affine ownership and borrow-checking type system eliminates broad classes of memory and data-race errors by construction, making it an attractive foundation for verified systems software—and motivating a rich ecosystem of formal tools targeting Rust's Mid-level Intermediate Representation (MIR) and aliasing semantics:
- **Aliasing semantics and Miri:** Jung, Dang, Kang, and Dreyer~\cite{jung2020stacked} formalized **Stacked Borrows** as an operational aliasing model for unsafe Rust and implemented it as a dynamic checker inside the MIR interpreter **Miri** (recently refined by Villani, Hostert, Dreyer, and Jung in *Tree Borrows*, PLDI 2025).
- **Functional translation to Lean 4:** Ho and Protzenko~\cite{ho2022aeneas} introduced **Aeneas** (backed by the Charon MIR extractor), translating safe Rust borrow-checked code into pure functional Lean 4 / F* / Coq programs free of explicit memory heaps.
- **SMT-backed deductive Rust verification:** Lattuada et al.~\cite{lattuada2023verus} created **Verus**, enabling SMT-automated deductive verification of systems-level Rust using linear ghost types and Rust's borrow checker to discharge aliasing obligations.
- **Bounded model checking:** VanHattum, Schwartz-Narbonne, Chong, and Sampson~\cite{vanhattum2022verifying} advanced AWS's **Kani** bit-precise bounded model checker for Rust (built on CBMC), demonstrating verification of low-level constructs including dynamic trait objects and unsafe invariants.
- **Direct MIR-to-Lean 4 verification (`cargo-anneal`):** Google's open-source `cargo-anneal` extracts compiled Rust MIR directly and discharges Lean 4 proof obligations over exact bit-vector, integer, and unsafe-memory semantics, checked by Lean 4's kernel without requiring translation to a restricted safe subset.

#### 3.5 Positioning Cascade v0.6 / v0.6.1
Cascade v0.6 / v0.6.1 synthesizes **verify-the-checker / translation validation**~\cite{pnueli1998translation,necula2000translation}, **direct Rust MIR verification in Lean 4**~\cite{demoura2021lean4}, **Miri aliasing verification**~\cite{jung2020stacked}, and **seeded specification mutation auditing**~\cite{jain2020mcoq} into a zero-duplication production architecture:
- All discrete, bit-level, scheduling, and IR-admission checkers live in a zero-dependency `#![no_std]` leaf crate (`numenomics-kernels`) called directly by every production crate—eliminating the "verified model vs. production code" drift gap.
- Using `cargo-anneal`, Cascade deductively verifies **16 Rust MIR units** in Lean 4 covering Philox-4x32 rounds, WALNUTS dyadic step-size halving caps, 4-stage warmup monotonicity, `OutputContract` RQMC gating, IR structural admission, Schur block dimension validity, CPR distance-2 color-conflict detection, Sobol XOR involutivity, and warp-aligned SoA buffer indexing.
- Inspired by `mCoq`~\cite{jain2020mcoq}, Cascade's verification pipeline runs **17 seeded mutation tests** against the Rust kernels and requires Lean 4 proof rejection for every mutant, providing empirical evidence that the formal contracts are non-vacuous.
- Complementing deductive MIR proofs, Miri checks unsafe slices, SIMD boundaries, and concurrency primitives under Stacked and Tree Borrows.

---

### 4. High-Performance Systems, SIMD, and Deterministic/Reversible Floating-Point Arithmetic in MCMC

#### 4.1 High-Performance Bayesian Compute Engines and Foreign-Function Boundaries
The wall-clock cost of gradient-based MCMC is dominated by repeated evaluations of log-densities, gradients, and inner-loop vector operations (leapfrog updates, dot products, kinetic energies, and U-turn criteria). Carpenter et al.~\cite{carpenter2015stanmath} engineered the **Stan Math Library**, a C++ reverse-mode AD library built on arena-allocated expression graphs, custom analytical partials for multivariate densities, and Eigen linear algebra, setting the benchmark for single-chain CPU gradient throughput. To decouple Stan's rich modeling ecosystem from its native C++ samplers and enable rapid experimentation in Rust, Python, Julia, and R without serialization overhead, Roualdes, Ward, Carpenter, Seyboldt, and Axen~\cite{roualdes2023bridgestan} developed **BridgeStan**, exposing compiled Stan models directly via an in-memory C ABI (`log_density_gradient`, `log_density_hessian`, parameter constraining/unconstraining).

#### 4.2 SIMD Vectorization and Parallel Reproducibility in Statistical Kernels
Modern CPUs provide wide vector registers (256-bit AVX2 holding four `f64` lanes) and single-rounding hardware Fused Multiply-Add (`FMA`, `vfmadd231pd`), offering substantial single-chain throughput gains when memory layouts and reduction kernels are structured explicitly for SIMD. Mahani and Sharabiani~\cite{mahani2015simd} demonstrated that exposing SIMD data parallelism within Bayesian MCMC kernels yields significant speedups on large-data posterior evaluations and composes multiplicatively with multi-core parallel chains.

However, parallel and vectorized MCMC introduces two subtle reproducibility and mathematical-validity hazards:
1. **Parallel pseudorandom number generation:** Naive sequential PRNGs or ad-hoc seed offsets across parallel chains risk overlapping streams and cross-thread correlations. Salmon, Moraes, Dror, and Shaw~\cite{salmon2011parallel} solved this cleanly with **counter-based PRNGs**—specifically **Philox**—which generate statistically independent, crush-resistant random streams via a stateless keyed bijection (`Philox-4x32`) indexed by `(key, counter)`, guaranteeing bit-identical reproducibility regardless of thread count or scheduling order.
2. **IEEE-754 floating-point non-associativity and HMC/WALNUTS reversibility:** Under IEEE Std 754-2019~\cite{ieee754_2019}, floating-point addition and FMA are exact up to single rounding (`0.5` ulp) but **non-associative**: $(a + b) + c \neq a + (b + c)$ in general. Demmel and Nguyen~\cite{demmel2015parallel} analyzed how arbitrary parallel or SIMD reduction orders break bit-for-bit reproducibility in BLAS routines and introduced order-independent *reproducible summation* algorithms (later expanded in ReproBLAS, Ahrens, Demmel & Nguyen, ACM TOMS 2020). In Hamiltonian Monte Carlo and adaptive within-orbit integrators such as WALNUTS (Bou-Rabee, Carpenter, Kleppe & Liu, arXiv:2506.18746), floating-point asymmetry is not merely a cosmetic reproducibility nuisance—exact time-reversibility of the discrete symplectic leapfrog map (Hairer, Lubich & Wanner, 2006) requires that negating momenta $p \mapsto -p$ produces an exact sign-negated trajectory and inner products ($\langle -a, b \rangle = -\langle a, b \rangle$, $\langle a, b \rangle = \langle b, a \rangle$). An asymmetric horizontal reduction or compiler-reordered FMA chain can violate exact sign-antisymmetry at the last bit, subtly breaking involution checks and detailed balance in reversible multi-step integrators.

#### 4.3 Positioning Cascade v0.6 / v0.6.1
Cascade v0.6 / v0.6.1 integrates these systems foundations directly into its Rust engine:
- **Zero-overhead Stan interoperability:** Cascade consumes compiled Stan models in-process via BridgeStan~\cite{roualdes2023bridgestan} (powered by Stan Math~\cite{carpenter2015stanmath}) for Layer-1 black-box oracle calls while optionally pairing the `.stan` source / `stanc3 --debug-mir` dump with Layer-2 `ModelGraph` white-box passes.
- **Formally verified Philox-4x32 streams:** Parallel chains and RQMC/importance-sampling streams draw from a `numenomics-kernels` Philox-4x32 implementation~\cite{salmon2011parallel} whose exact round bijection is Lean-4-verified via `cargo-anneal`.
- **Symmetric-tree AVX2 + FMA kernels:** Cascade's SIMD linear-algebra module (`numenomics-core::simd`) dispatches at runtime to explicit 256-bit AVX2 + FMA (`_mm256_fmadd_pd`) with 4-accumulator unrolling and portable scalar fallbacks, enforcing a **fixed, symmetric tree accumulation order** across every reduction (`((acc0 + acc1) + (acc2 + acc3))` followed by fixed horizontal lane reduction `hsum256_pd`). Because IEEE-754 sign-bit negation is exact and every lane/tree pairing is fixed and symmetric~\cite{ieee754_2019,demmel2015parallel}, Cascade guarantees bit-for-bit commutativity (`dot(a, b) == dot(b, a)`), bit-for-bit sign-antisymmetry (`dot(-a, b) == -dot(a, b)`), and 100% deterministic cross-thread execution—preserving exact floating-point reversibility for HMC and WALNUTS trajectories without sacrificing AVX2+FMA throughput.

---

### 5. Cross-Cutting Positioning Matrix

| Research Pillar | Representative Prior Work | Core Limitation Addressed | Cascade v0.6 / v0.6.1 Synthesis |
| :--- | :--- | :--- | :--- |
| **1. IR & Reparameterization** | CP/NCP~\cite{papaspiliopoulos2007general}, ASIS~\cite{yu2011center}, HMC Funnels~\cite{betancourt2015hamiltonian}, Finnish Horseshoe~\cite{piironen2017sparsity}, VIP~\cite{gorinova2020automatic}, NeuTra~\cite{hoffman2019neutra}, `stanc3` MIR~\cite{baudart2021compiling} | Black-box transports require expensive VI/training and miss sharp necks; manual NCP is error-prone. | Always-on Layer-2 `stanc3 --debug-mir` $\rightarrow$ `ModelGraph`: Pass 0 affine peeling + Pass 1 Kahn-ordered scale–location DAG non-centering with exact analytical VJP pullbacks and seamless Layer-1 fallback. |
| **2. Marginalization & Sparse AD** | INLA~\cite{rue2009inla}, TMB~\cite{kristensen2016tmb}, Embedded-Laplace HMC~\cite{margossian2020hamiltonian}, CPR~\cite{curtis1974estimation}, Powell–Toint~\cite{powell1979estimation}, Graph Coloring~\cite{gebremedhin2005what}, AD~\cite{griewank2008evaluating} | Requires user-annotated blocks or incurs inner Newton loops and Laplace approximation error. | Pass 2 zero-opaque certified Schur collapse with `ExactSecant` + `SymbolicDiagPrec`: exact conditional-Gaussian marginalization at 2 metered grads/step + 1 grad/exact lift, guarded by verified CPR conflict checks. |
| **3. Formal Verification** | Lean 4~\cite{demoura2021lean4}, mathlib~\cite{mathlib2020lean}, ProbCompCert~\cite{tassarotti2023verified}, MLCert~\cite{bagnall2019certifying}, Aeneas~\cite{ho2022aeneas}, Verus~\cite{lattuada2023verus}, Kani~\cite{vanhattum2022verifying}, Stacked Borrows~\cite{jung2020stacked}, Translation Validation~\cite{pnueli1998translation,necula2000translation}, mCoq~\cite{jain2020mcoq} | Full compiler mechanization lags production engines; specs risk vacuity; model-vs-code drift. | Proof-first `#![no_std]` `numenomics-kernels` verified directly at Rust MIR in Lean 4 via `cargo-anneal` (16 units), audited by 17 seeded specification mutants, plus Miri Stacked/Tree Borrows checks. |
| **4. Systems, SIMD & Reversibility** | Stan Math~\cite{carpenter2015stanmath}, BridgeStan~\cite{roualdes2023bridgestan}, IEEE-754~\cite{ieee754_2019}, Reproducible Summation~\cite{demmel2015parallel}, Philox~\cite{salmon2011parallel}, SIMD MCMC~\cite{mahani2015simd} | Non-associative SIMD reductions can break floating-point sign symmetry and HMC reversibility; thread scheduling alters PRNG streams. | BridgeStan FFI + Lean-verified Philox-4x32 + explicit AVX2+FMA symmetric-tree reductions guaranteeing bit-for-bit `dot(a,b)==dot(b,a)` and `dot(-a,b)==-dot(a,b)` for exact HMC/WALNUTS reversibility. |

---

## Part B: Verified BibTeX Bibliography (35 Entries)

All 35 entries below were verified against primary sources (publisher DOI pages, ACM DL, IEEE Xplore, SIAM, Project Euclid, Springer, JSS, JOSS, PMLR, NeurIPS, AAAI, and arXiv).

```bibtex
% ==============================================================================
% Area 1: Compiler IR, White-Box Reparameterization & Hierarchical Geometry
% ==============================================================================

@article{papaspiliopoulos2007general,
  author  = {Papaspiliopoulos, Omiros and Roberts, Gareth O. and Sk{\"o}ld, Martin},
  title   = {A General Framework for the Parametrization of Hierarchical Models},
  journal = {Statistical Science},
  year    = {2007},
  volume  = {22},
  number  = {1},
  pages   = {59--73},
  doi     = {10.1214/088342307000000014}
}

@article{yu2011center,
  author  = {Yu, Yaming and Meng, Xiao-Li},
  title   = {To Center or Not to Center: That Is Not the Question---An Ancillarity--Sufficiency Interweaving Strategy ({ASIS}) for Boosting {MCMC} Efficiency},
  journal = {Journal of Computational and Graphical Statistics},
  year    = {2011},
  volume  = {20},
  number  = {3},
  pages   = {531--570},
  doi     = {10.1198/jcgs.2011.203main}
}

@article{neal2003slice,
  author  = {Neal, Radford M.},
  title   = {Slice Sampling},
  journal = {The Annals of Statistics},
  year    = {2003},
  volume  = {31},
  number  = {3},
  pages   = {705--767},
  doi     = {10.1214/aos/1056562461}
}

@incollection{betancourt2015hamiltonian,
  author    = {Betancourt, Michael and Girolami, Mark},
  title     = {Hamiltonian {Monte Carlo} for Hierarchical Models},
  booktitle = {Current Trends in {Bayesian} Methodology with Applications},
  editor    = {Upadhyay, Satyanshu K. and Singh, Umesh and Dey, Dipak K. and Loganathan, Appaia},
  publisher = {Chapman and Hall/CRC},
  year      = {2015},
  pages     = {79--100},
  doi       = {10.1201/b18502-5}
}

@article{piironen2017sparsity,
  author  = {Piironen, Juho and Vehtari, Aki},
  title   = {Sparsity Information and Regularization in the Horseshoe and Other Shrinkage Priors},
  journal = {Electronic Journal of Statistics},
  year    = {2017},
  volume  = {11},
  number  = {2},
  pages   = {5018--5051},
  doi     = {10.1214/17-EJS1337SI}
}

@inproceedings{gorinova2020automatic,
  author    = {Gorinova, Maria I. and Moore, Dave and Hoffman, Matthew D.},
  title     = {Automatic Reparameterisation of Probabilistic Programs},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {119},
  pages     = {3648--3657},
  year      = {2020},
  publisher = {PMLR}
}

@misc{hoffman2019neutra,
  author        = {Hoffman, Matthew D. and Sountsov, Pavel and Dillon, Joshua V. and Langmore, Ian and Tran, Dustin and Vasudevan, Srinivas},
  title         = {{NeuTra}-lizing Bad Geometry in {Hamiltonian Monte Carlo} Using Neural Transport},
  year          = {2019},
  eprint        = {1903.03704},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO}
}

@article{parno2018transport,
  author  = {Parno, Matthew D. and Marzouk, Youssef M.},
  title   = {Transport Map Accelerated {Markov} Chain {Monte Carlo}},
  journal = {SIAM/ASA Journal on Uncertainty Quantification},
  year    = {2018},
  volume  = {6},
  number  = {2},
  pages   = {645--682},
  doi     = {10.1137/17M1134640}
}

@article{carpenter2017stan,
  author  = {Carpenter, Bob and Gelman, Andrew and Hoffman, Matthew D. and Lee, Daniel and Goodrich, Ben and Betancourt, Michael and Brubaker, Marcus A. and Guo, Jiqiang and Li, Peter and Riddell, Allen},
  title   = {{Stan}: A Probabilistic Programming Language},
  journal = {Journal of Statistical Software},
  year    = {2017},
  volume  = {76},
  number  = {1},
  pages   = {1--32},
  doi     = {10.18637/jss.v076.i01}
}

@inproceedings{baudart2021compiling,
  author    = {Baudart, Guillaume and Burroni, Javier and Hirzel, Martin and Mandel, Louis and Shinnar, Avraham},
  title     = {Compiling {Stan} to Generative Probabilistic Languages and Extension to Deep Probabilistic Programming},
  booktitle = {Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI '21)},
  year      = {2021},
  pages     = {717--730},
  publisher = {ACM},
  doi       = {10.1145/3453483.3454058}
}

% ==============================================================================
% Area 2: Conditional-Gaussian Marginalization, Laplace/Schur & Sparse Coloring
% ==============================================================================

@article{rue2009inla,
  author  = {Rue, H{\aa}vard and Martino, Sara and Chopin, Nicolas},
  title   = {Approximate {Bayesian} Inference for Latent {Gaussian} Models by Using Integrated Nested {Laplace} Approximations},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2009},
  volume  = {71},
  number  = {2},
  pages   = {319--392},
  doi     = {10.1111/j.1467-9868.2008.00700.x}
}

@article{kristensen2016tmb,
  author  = {Kristensen, Kasper and Nielsen, Anders and Berg, Casper W. and Skaug, Hans and Bell, Bradley M.},
  title   = {{TMB}: Automatic Differentiation and {Laplace} Approximation},
  journal = {Journal of Statistical Software},
  year    = {2016},
  volume  = {70},
  number  = {5},
  pages   = {1--21},
  doi     = {10.18637/jss.v070.i05}
}

@inproceedings{margossian2020hamiltonian,
  author    = {Margossian, Charles C. and Vehtari, Aki and Simpson, Daniel and Agrawal, Raj},
  title     = {{Hamiltonian Monte Carlo} Using an Adjoint-Differentiated {Laplace} Approximation: {Bayesian} Inference for Latent {Gaussian} Models and Beyond},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {9086--9097},
  year      = {2020}
}

@article{curtis1974estimation,
  author  = {Curtis, A. R. and Powell, M. J. D. and Reid, J. K.},
  title   = {On the Estimation of Sparse {Jacobian} Matrices},
  journal = {IMA Journal of Applied Mathematics},
  year    = {1974},
  volume  = {13},
  number  = {1},
  pages   = {117--119},
  doi     = {10.1093/imamat/13.1.117}
}

@article{powell1979estimation,
  author  = {Powell, M. J. D. and Toint, Ph. L.},
  title   = {On the Estimation of Sparse {Hessian} Matrices},
  journal = {SIAM Journal on Numerical Analysis},
  year    = {1979},
  volume  = {16},
  number  = {6},
  pages   = {1060--1074},
  doi     = {10.1137/0716078}
}

@article{gebremedhin2005what,
  author  = {Gebremedhin, Assefaw Hadish and Manne, Fredrik and Pothen, Alex},
  title   = {What Color Is Your {Jacobian}? Graph Coloring for Computing Derivatives},
  journal = {SIAM Review},
  year    = {2005},
  volume  = {47},
  number  = {4},
  pages   = {629--705},
  doi     = {10.1137/S0036144504444711}
}

@book{griewank2008evaluating,
  author    = {Griewank, Andreas and Walther, Andrea},
  title     = {Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation},
  edition   = {2nd},
  publisher = {Society for Industrial and Applied Mathematics (SIAM)},
  address   = {Philadelphia, PA},
  year      = {2008},
  isbn      = {978-0-89871-659-7},
  doi       = {10.1137/1.9780898717761}
}

% ==============================================================================
% Area 3: Formal Verification of Probabilistic, Statistical & Numerical Software
% ==============================================================================

@inproceedings{demoura2021lean4,
  author    = {de Moura, Leonardo and Ullrich, Sebastian},
  title     = {The {Lean 4} Theorem Prover and Programming Language},
  booktitle = {Automated Deduction -- CADE 28},
  editor    = {Platzer, Andr{\'e} and Sutcliffe, Geoff},
  series    = {Lecture Notes in Computer Science},
  volume    = {12699},
  pages     = {625--635},
  year      = {2021},
  publisher = {Springer},
  doi       = {10.1007/978-3-030-79876-5_37}
}

@inproceedings{mathlib2020lean,
  author    = {{The mathlib Community}},
  title     = {The {Lean} Mathematical Library},
  booktitle = {Proceedings of the 9th ACM SIGPLAN International Conference on Certified Programs and Proofs (CPP '20)},
  year      = {2020},
  pages     = {93--107},
  publisher = {ACM},
  doi       = {10.1145/3372885.3373824}
}

@article{tassarotti2023verified,
  author     = {Tassarotti, Joseph and Tristan, Jean-Baptiste},
  title      = {Verified Density Compilation for a Probabilistic Programming Language},
  journal    = {Proceedings of the ACM on Programming Languages},
  volume     = {7},
  number     = {PLDI},
  articleno  = {131},
  pages      = {131:1--131:23},
  year       = {2023},
  publisher  = {ACM},
  doi        = {10.1145/3591245}
}

@inproceedings{bagnall2019certifying,
  author    = {Bagnall, Alexander and Stewart, Gordon},
  title     = {Certifying the True Error: Machine Learning in {Coq} with Verified Generalization Guarantees},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-19)},
  volume    = {33},
  number    = {01},
  pages     = {2662--2669},
  year      = {2019},
  doi       = {10.1609/aaai.v33i01.33012662}
}

@article{affeldt2023measure,
  author  = {Affeldt, Reynald and Cohen, Cyril},
  title   = {Measure Construction by Extension in Dependent Type Theory with Application to Integration},
  journal = {Journal of Automated Reasoning},
  year    = {2023},
  volume  = {67},
  number  = {3},
  pages   = {28:1--28:27},
  doi     = {10.1007/s10817-023-09671-5}
}

@article{ho2022aeneas,
  author    = {Ho, Son and Protzenko, Jonathan},
  title     = {{Aeneas}: {Rust} Verification by Functional Translation},
  journal   = {Proceedings of the ACM on Programming Languages},
  volume    = {6},
  number    = {ICFP},
  articleno = {116},
  pages     = {711--741},
  year      = {2022},
  publisher = {ACM},
  doi       = {10.1145/3547647}
}

@article{jung2020stacked,
  author    = {Jung, Ralf and Dang, Hoang-Hai and Kang, Jeehoon and Dreyer, Derek},
  title     = {Stacked Borrows: An Aliasing Model for {Rust}},
  journal   = {Proceedings of the ACM on Programming Languages},
  volume    = {4},
  number    = {POPL},
  articleno = {41},
  pages     = {41:1--41:32},
  year      = {2020},
  publisher = {ACM},
  doi       = {10.1145/3371109}
}

@article{lattuada2023verus,
  author    = {Lattuada, Andrea and Hance, Travis and Cho, Chanhee and Brun, Matthias and Subasinghe, Isitha and Zhou, Yi and Howell, Jon and Parno, Bryan and Hawblitzel, Chris},
  title     = {{Verus}: Verifying {Rust} Programs Using Linear Ghost Types},
  journal   = {Proceedings of the ACM on Programming Languages},
  volume    = {7},
  number    = {OOPSLA1},
  articleno = {85},
  pages     = {286--315},
  year      = {2023},
  publisher = {ACM},
  doi       = {10.1145/3586037}
}

@inproceedings{vanhattum2022verifying,
  author    = {VanHattum, Alexa and Schwartz-Narbonne, Daniel and Chong, Nathan and Sampson, Adrian},
  title     = {Verifying Dynamic Trait Objects in {Rust}},
  booktitle = {Proceedings of the 44th International Conference on Software Engineering: Software Engineering in Practice (ICSE-SEIP '22)},
  year      = {2022},
  pages     = {321--330},
  publisher = {ACM},
  doi       = {10.1145/3510457.3513031}
}

@inproceedings{pnueli1998translation,
  author    = {Pnueli, Amir and Siegel, Michael and Singerman, Eli},
  title     = {Translation Validation},
  booktitle = {Tools and Algorithms for the Construction and Analysis of Systems (TACAS '98)},
  series    = {Lecture Notes in Computer Science},
  volume    = {1384},
  pages     = {151--166},
  year      = {1998},
  publisher = {Springer},
  doi       = {10.1007/BFb0054170}
}

@inproceedings{necula2000translation,
  author    = {Necula, George C.},
  title     = {Translation Validation for an Optimizing Compiler},
  booktitle = {Proceedings of the ACM SIGPLAN 2000 Conference on Programming Language Design and Implementation (PLDI '00)},
  year      = {2000},
  pages     = {83--94},
  publisher = {ACM},
  doi       = {10.1145/349299.349314}
}

@inproceedings{jain2020mcoq,
  author    = {Jain, Kush and Palmskog, Karl and Celik, Ahmet and Gallego Arias, Emilio Jes{\'u}s and Gligoric, Milos},
  title     = {{mCoq}: Mutation Analysis for {Coq} Verification Projects},
  booktitle = {Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering: Companion Proceedings (ICSE '20 Companion)},
  year      = {2020},
  pages     = {89--92},
  publisher = {ACM},
  doi       = {10.1145/3377812.3382156}
}

% ==============================================================================
% Area 4: High-Performance Systems, SIMD & Reproducible/Reversible Floating Point
% ==============================================================================

@misc{carpenter2015stanmath,
  author        = {Carpenter, Bob and Hoffman, Matthew D. and Brubaker, Marcus and Lee, Daniel and Li, Peter and Betancourt, Michael},
  title         = {The {Stan} Math Library: Reverse-Mode Automatic Differentiation in {C++}},
  year          = {2015},
  eprint        = {1509.07164},
  archivePrefix = {arXiv},
  primaryClass  = {cs.MS}
}

@article{roualdes2023bridgestan,
  author  = {Roualdes, Edward A. and Ward, Brian and Carpenter, Bob and Seyboldt, Adrian and Axen, Seth D.},
  title   = {{BridgeStan}: Efficient In-Memory Access to the Methods of a {Stan} Model},
  journal = {Journal of Open Source Software},
  year    = {2023},
  volume  = {8},
  number  = {87},
  pages   = {5236},
  doi     = {10.21105/joss.05236}
}

@standard{ieee754_2019,
  author       = {{IEEE Computer Society}},
  title        = {{IEEE} Standard for Floating-Point Arithmetic},
  organization = {IEEE},
  number       = {IEEE Std 754-2019 (Revision of IEEE 754-2008)},
  year         = {2019},
  pages        = {1--84},
  doi          = {10.1109/IEEESTD.2019.8766229}
}

@article{demmel2015parallel,
  author  = {Demmel, James and Nguyen, Hong Diep},
  title   = {Parallel Reproducible Summation},
  journal = {IEEE Transactions on Computers},
  year    = {2015},
  volume  = {64},
  number  = {7},
  pages   = {2060--2070},
  doi     = {10.1109/TC.2014.2345391}
}

@inproceedings{salmon2011parallel,
  author    = {Salmon, John K. and Moraes, Mark A. and Dror, Ron O. and Shaw, David E.},
  title     = {Parallel Random Numbers: As Easy as 1, 2, 3},
  booktitle = {Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis (SC '11)},
  year      = {2011},
  articleno = {16},
  pages     = {16:1--16:12},
  publisher = {ACM},
  doi       = {10.1145/2063384.2063405}
}

@article{mahani2015simd,
  author  = {Mahani, Alireza S. and Sharabiani, Mansour T. A.},
  title   = {{SIMD} Parallel {MCMC} Sampling with Applications for Big-Data {Bayesian} Analytics},
  journal = {Computational Statistics \& Data Analysis},
  year    = {2015},
  volume  = {88},
  pages   = {75--99},
  doi     = {10.1016/j.csda.2015.02.010}
}
```

---

## Primary-Source Verification Log & Caveats

| Key | Verified Primary Source URL | Verification Notes / Caveats |
| :--- | :--- | :--- |
| `papaspiliopoulos2007general` | `https://doi.org/10.1214/088342307000000014` | Verified via Project Euclid & `arXiv:0708.3797` (*Statistical Science* 22(1):59–73, 2007). |
| `yu2011center` | `https://doi.org/10.1198/jcgs.2011.203main` | Verified via Taylor & Francis (*JCGS* 20(3):531–570, 2011). |
| `neal2003slice` | `https://doi.org/10.1214/aos/1056562461` | Verified via Project Euclid (*Annals of Statistics* 31(3):705–767, 2003); introduces Neal's funnel. |
| `betancourt2015hamiltonian` | `https://doi.org/10.1201/b18502-5` | Verified CRC Press chapter (pp. 79–100, 2015) and preprint `arXiv:1312.0906`. Editors confirmed via publisher metadata: Upadhyay, Singh, Dey, Loganathan. |
| `piironen2017sparsity` | `https://doi.org/10.1214/17-EJS1337SI` | Verified via Project Euclid / arXiv (*Electronic Journal of Statistics* 11(2):5018–5051, 2017). |
| `gorinova2020automatic` | `https://proceedings.mlr.press/v119/gorinova20a.html` | Verified via PMLR Vol. 119, pp. 3648–3657 (ICML 2020); introduces VIP. |
| `hoffman2019neutra` | `https://arxiv.org/abs/1903.03704` | Verified exact author order on arXiv (1903.03704, 2019): Hoffman, Sountsov, Dillon, Langmore, Tran, Vasudevan. Preprint (no archival journal DOI). |
| `parno2018transport` | `https://doi.org/10.1137/17M1134640` | Verified via SIAM (*SIAM/ASA J. Uncertainty Quantification* 6(2):645–682, 2018). |
| `carpenter2017stan` | `https://doi.org/10.18637/jss.v076.i01` | Verified all 10 authors via JSS Vol. 76, Issue 1, pp. 1–32 (2017). |
| `baudart2021compiling` | `https://doi.org/10.1145/3453483.3454058` | Verified via ACM PLDI '21 (pp. 717–730, 2021). Note: `stanc3` itself is an open-source compiler (`https://github.com/stan-dev/stanc3`) without a standalone archival paper; cite `carpenter2017stan` + `baudart2021compiling` (and repo URL in footnote/software citation) for `stanc3` MIR architecture. |
| `rue2009inla` | `https://doi.org/10.1111/j.1467-9868.2008.00700.x` | Verified via Oxford/Wiley (*JRSS-B* 71(2):319–392, 2009). |
| `kristensen2016tmb` | `https://doi.org/10.18637/jss.v070.i05` | Verified all 5 authors via JSS Vol. 70, Issue 5, pp. 1–21 (2016). |
| `margossian2020hamiltonian` | `https://arxiv.org/abs/2004.12550` | Verified NeurIPS 2020 Vol. 33, pp. 9086–9097 and `arXiv:2004.12550`. |
| `curtis1974estimation` | `https://doi.org/10.1093/imamat/13.1.117` | Verified via Oxford Academic (*IMA J. Appl. Math.*, formerly *J. Inst. Math. Appl.*, 13(1):117–119, 1974). |
| `powell1979estimation` | `https://doi.org/10.1137/0716078` | Verified via SIAM (*SIAM J. Numer. Anal.* 16(6):1060–1074, 1979). |
| `gebremedhin2005what` | `https://doi.org/10.1137/S0036144504444711` | Verified via SIAM (*SIAM Review* 47(4):629–705, 2005). |
| `griewank2008evaluating` | `https://doi.org/10.1137/1.9780898717761` | Verified 2nd edition via SIAM (ISBN 978-0-89871-659-7, 2008). |
| `demoura2021lean4` | `https://doi.org/10.1007/978-3-030-79876-5_37` | Verified CADE-28, LNCS Vol. 12699, pp. 625–635, eds. Platzer & Sutcliffe (2021). |
| `mathlib2020lean` | `https://doi.org/10.1145/3372885.3373824` | Verified CPP '20, pp. 93–107 (2020). |
| `tassarotti2023verified` | `https://doi.org/10.1145/3591245` | Verified PACMPL Vol. 7, PLDI, Article 131 (131:1–131:23 / pp. 615–637, 2023); formalizes **ProbCompCert** in Coq for a Stan subset. |
| `bagnall2019certifying` | `https://doi.org/10.1609/aaai.v33i01.33012662` | Verified AAAI-19 Vol. 33(01), pp. 2662–2669 (2019); introduces MLCert in Coq. |
| `affeldt2023measure` | `https://doi.org/10.1007/s10817-023-09671-5` | Verified *Journal of Automated Reasoning* 67(3):28:1–28:27 (2023); primary MathComp-Analysis measure/integration formalization in Coq. |
| `ho2022aeneas` | `https://doi.org/10.1145/3547647` | Verified PACMPL Vol. 6, ICFP, Article 116, pp. 711–741 (2022). |
| `jung2020stacked` | `https://doi.org/10.1145/3371109` | **Year caveat:** Often informally cited as 2019 (preprint/online date), but formally published in PACMPL Vol. 4, Issue POPL, Article 41 (41:1–41:32), January **2020**. |
| `lattuada2023verus` | `https://doi.org/10.1145/3586037` | Verified all 9 authors, PACMPL Vol. 7, OOPSLA1, Article 85, pp. 286–315 (2023). |
| `vanhattum2022verifying` | `https://doi.org/10.1145/3510457.3513031` | Verified ICSE-SEIP '22, pp. 321–330 (2022); primary archival paper for the AWS Kani Rust Verifier. |
| `pnueli1998translation` | `https://doi.org/10.1007/BFb0054170` | Verified TACAS '98, LNCS Vol. 1384, pp. 151–166 (1998). |
| `necula2000translation` | `https://doi.org/10.1145/349299.349314` | Verified PLDI '00, pp. 83–94 (2000). |
| `jain2020mcoq` | `https://doi.org/10.1145/3377812.3382156` | Verified ICSE '20 Companion, pp. 89–92 (2020). Note: confirmed exact ACM DOI `3382156` (distinct from adjacent companion papers). |
| `carpenter2015stanmath` | `https://arxiv.org/abs/1509.07164` | Verified all 6 authors on arXiv (`1509.07164`, 2015). Preprint (no archival journal DOI). |
| `roualdes2023bridgestan` | `https://doi.org/10.21105/joss.05236` | Verified all 5 authors via JOSS Vol. 8, Issue 87, p. 5236 (2023). |
| `ieee754_2019` | `https://doi.org/10.1109/IEEESTD.2019.8766229` | Verified IEEE Std 754-2019 (published July 22, 2019, pp. 1–84). Note: `@standard` works in `biblatex`; switch to `@misc` or `@manual` if using classic BibTeX styles. |
| `demmel2015parallel` | `https://doi.org/10.1109/TC.2014.2345391` | Verified *IEEE Transactions on Computers* 64(7):2060–2070 (2015). |
| `salmon2011parallel` | `https://doi.org/10.1145/2063384.2063405` | Verified SC '11, Article 16, pp. 16:1–16:12 (2011); introduces Philox, Threefry, and ARS. |
| `mahani2015simd` | `https://doi.org/10.1016/j.csda.2015.02.010` | Verified *Computational Statistics & Data Analysis* Vol. 88, pp. 75–99 (2015). |

### Additional Verified Companion References (Optional Expansion)
If the final manuscript wishes to expand beyond 35 references for specific inline details, the following companion works were also verified against primary sources:
- **Kahn (1962)**, *Topological Sorting of Large Networks*, Commun. ACM 5(11):558–562, DOI `10.1145/368996.369025` (for Pass 1 Kahn-ordered DAG non-centering).
- **Gorinova, Gordon, & Sutton (2019)**, *Probabilistic Programming with Densities in SlicStan: Efficient, Flexible, and Deterministic*, PACMPL 3(POPL):35:1–35:30, DOI `10.1145/3290348`.
- **Ahrens, Demmel, & Nguyen (2020)**, *Algorithms for Efficient Reproducible Floating Point Summation*, ACM TOMS 46(3):22:1–22:49, DOI `10.1145/3389360` (journal culmination of ReproBLAS).
- **Villani, Hostert, Dreyer, & Jung (2025)**, *Tree Borrows*, PACMPL 9(PLDI), Article 188, pp. 1–24, DOI `10.1145/3735592` (Miri's newer aliasing model checked by `numenomics-kernels`).
- **Hairer, Lubich, & Wanner (2006)**, *Geometric Numerical Integration*, 2nd ed., Springer, DOI `10.1007/3-540-30666-8` (symplectic/time-reversible integrators).
- **Muller et al. (2018)**, *Handbook of Floating-Point Arithmetic*, 2nd ed., Birkhäuser, DOI `10.1007/978-3-319-76526-6` (FMA and rounding analysis).
- **Bou-Rabee, Carpenter, Kleppe, & Liu (2025)**, *The Within-Orbit Adaptive Leapfrog No-U-Turn Sampler*, `arXiv:2506.18746` (WALNUTS).
- **Jia & Harman (2011)**, *An Analysis and Survey of the Development of Mutation Testing*, IEEE TSE 37(5):649–678, DOI `10.1109/TSE.2010.62`.
- **Software repositories (non-archival):** `stanc3` (`https://github.com/stan-dev/stanc3`) and Google's `cargo-anneal` (`https://github.com/google/anneal`).
