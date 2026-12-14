# Prior Art & Empirical Baselines Notes for Paper 07

This note synthesizes the prior art and competing baselines for **Paper 07** (`07-compiler-reparam-hmc`: *"White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo"*), mapping how Paper 07's frozen white-box diffeomorphism $T = T_{\mathrm{nc}} \circ T_{\mathrm{flat}} \circ T_{\mathrm{aff}}$ compares to each family of methods and flagging key missing citations for `manuscript/main.typ`.

All new bibliographic entries are verified against primary sources and stored in `literature/prior_art_baselines.bib` (25 entries), complementing the 47 entries already present in `manuscript/references.bib`.

---

## 1. Comparison with Competing Paradigms & Baselines

### 1.1 Automatic Reparameterization in PPLs (SlicStan, VIP, NumPyro, PyMC, Tan & Nott)
* **SlicStan (`gorinova2019slicstan`, in `references.bib`) & VIP (`gorinova2020automatic`, in `references.bib`; `arXiv:1906.03028`)**: SlicStan uses static type/dataflow analysis on a generative PPL program to separate/reorder statements, while VIP learns continuous centering/non-centering interpolation parameters $\lambda \in [0, 1]$ by optimizing an ELBO (requiring stochastic variational gradients and access to generative `sample` sites).
  * **Paper 07 contrast**: Paper 07 operates *post-lowering* on a traceable JAX log-density graph without requiring generative-model annotations or effect handlers (`bingham2019pyro`, `phan2019numpyro`), and selects $\lambda_i^*$ analytically from local diagonal-precision probes (Theorem 2) anchored by a diagonal-Laplace-marginalized objective rather than ELBO optimization.
* **Partially Noncentered Parametrizations in VI (`tan2013variational`)**: Tan & Nott (2013) introduced data-adaptive partial non-centering for GLMMs in variational Bayes, tuning the non-centering weight to the prior-vs.-likelihood precision ratio.
  * **Paper 07 contrast**: Theorem 2's closed-form stationarity rule $\lambda_i^* = \alpha_i f_i$ is the local-curvature HMC analogue of Tan & Nott's precision-share intuition, extended to arbitrary exponents $\alpha_i$, sub-exponential links, and coupled with quadratic ridge shears and symmetric whitening.
* **Probabilistic Programming Frameworks (`abril2023pymc`, `ge2018turing`, `cusumano2019gen`, `roualdes2023bridgestan`)**: Paper 07 cites Stan, NumPyro, and BlackJAX, and uses BridgeStan 2.9.0 in Section 3.3, but omits `roualdes2023bridgestan` as well as PyMC (`abril2023pymc`), Turing.jl (`ge2018turing`), and Gen (`cusumano2019gen`).

### 1.2 Variational & Normalizing-Flow Preconditioning (NeuTra, Pathfinder, ADVI, Flows)
* **NeuTra (`hoffman2019neutra`), ADVI (`kucukelbir2017automatic`), Amortized Hierarchical VI (`agrawal2021amortized`), & Flow-Preconditioned MCMC (`gabrie2022adaptive`, `samsonov2022local`, `grenioux2023sampling`, `brofos2022adaptation`, `grumitt2022deterministic`)**:
  * NeuTra trains an inverse autoregressive flow via ADVI (`kucukelbir2017automatic`) and runs HMC in latent space. Recent analyses (`grenioux2023sampling`) show that flow-based reparameterization is more robust in high dimensions than independent flow proposals (`brofos2022adaptation`), while local-global kernels (`samsonov2022local`) alternate local HMC/MALA with global flow jumps to handle multimodality.
  * **Paper 07 contrast**: Neural flows typically require $10^3$–$10^5$ variational gradient evaluations and can struggle to match exact exponential tails or sharp ridges without overfitting. Paper 07 fits a structured, low-parameter diffeomorphism in $117$–$1{,}957$ gradient equivalents (0.44–4.23 s) with exact $O(d^2)$ inverse/Jacobian and zero variational stochasticity, at the cost of restricting to axis-aligned scales, depth-1 quadratic ridges ($d \le 40$), and a single mode.
* **Pathfinder (`zhang2022pathfinder`) & Fisher-Divergence Adaptation (`seyboldt2026fisher`)**:
  * Pathfinder uses quasi-Newton L-BFGS trajectories to build low-rank-plus-diagonal Gaussian approximations for fast initialization and mass-matrix estimation; `nutpie` minimizes Fisher divergence for diagonal preconditioning.
  * **Paper 07 contrast**: As noted in `main.typ` Section 1, affine preconditioning (including Pathfinder, `nutpie`, and Paper 07's Pass 2b alone) cannot flatten hierarchical funnels or quadratic ridges (e.g., 10D Rosenbrock), where Paper 07's Pass 1 and Pass 2a provide non-affine gains.

### 1.3 Laplace Marginalization & Latent Gaussian Models (INLA, Adjoint-Laplace HMC, Auxiliary MCMC)
* **INLA (`rue2009approximate`) & Adjoint-Differentiated Laplace HMC (`margossian2020hamiltonian`)**:
  * Both marginalize latent Gaussian blocks via Laplace approximations so inference operates only on low-dimensional hyperparameters.
  * **Paper 07 contrast**: Paper 07 uses the diagonal-block Laplace marginalization (Eq. `eq:marg`) *only* during Phase 1 to anchor $c_k$ without joint-MAP collapse, while Phase 2 still samples the full $d$-dimensional unpenalized pullback $\pi_z$. Section 4.1 explicitly notes exact Gaussian variable elimination as an extension; citing `rue2009approximate` and `margossian2020hamiltonian` grounds that discussion.
* **Auxiliary Gradient-Based Samplers (`titsias2018auxiliary`)**:
  * Titsias & Papaspiliopoulos (2018) construct auxiliary/marginalized gradient samplers tailored to latent Gaussian and hierarchical structures without changing the coordinate system via a global diffeomorphism.

### 1.4 Position-Dependent Metrics, Locally Adaptive Step Sizes & Kinetic Energy Variants
* **Riemannian & Explicit Geometric Integrators (`girolami2011riemann`, `betancourt2013general`, `brofos2021evaluating`, `lan2015markov`, `byrne2013geodesic`)**:
  * Standard RHMC requires $O(d^3)$ metric factorizations and implicit integrators; Lagrangian Monte Carlo (`lan2015markov`) replaces implicit generalized leapfrog with an explicit integrator, and Geodesic MC (`byrne2013geodesic`) handles embedded manifolds.
  * **Paper 07 contrast**: Paper 07 moves geometric adaptation *before* warmup into a frozen map $T$, keeping Phase 2 strictly Euclidean (explicit leapfrog, $O(d^2)$ map cost, no position-dependent metric tensor during sampling).
* **Locally Adaptive Samplers (`kleppe2019dynamically`, `kleppe2022connecting`, `modi2024delayed`, `bironlattes2024automala`, `bourabee2025walnuts`) & Learned Kernels (`levy2018generalizing`, `song2017anice`, `livingstone2019kinetic`)**:
  * Adaptive-step samplers (DR-HMC, autoMALA, WALNUTS, NGRHMC) adjust step sizes within trajectories, incurring extra gradient evaluations per step; L2HMC (`levy2018generalizing`) and A-NICE-MC (`song2017anice`) learn non-Euclidean/neural transition kernels. Paper 07 leaves the Euclidean NUTS kernel untouched, making it composable with any invariant kernel.

### 1.5 Active Subspaces & Higher-Order AD
* **Likelihood-Informed Subspaces (`cui2016dimension`, `zahm2022certified`)**:
  * DILI (`cui2016dimension`) and certified gradient-based dimension reduction (`zahm2022certified`) identify low-dimensional active/likelihood-informed subspaces from Hessian/gradient second-moment matrices. This directly parallels Paper 07's Section 4.2 (*Discovering scale directions from gradients* via Krylov/Lanczos Hessian variation and CGTT).
* **Taylor-Mode AD in JAX (`bettencourt2019taylor`)**:
  * Pass 2a computes third- and fourth-order directional derivatives via nested directional AD; Taylor-mode AD (`jax.experimental.jet`) is the natural primary reference for higher-order derivative costs in JAX.

---

## 2. Key Missing Citations Flagged for `manuscript/main.typ`

1. **`roualdes2023bridgestan`** — Section 3.3 explicitly uses `BridgeStan 2.9.0` without citing the JOSS paper.
2. **`rubin1981estimation` & `gelman2006prior`** — Eight Schools (`rubin1981estimation`) and hierarchical variance/half-Cauchy funnel priors (`gelman2006prior`) are central benchmarks/motivations.
3. **`tan2013variational`** — Direct precursor for data-adaptive partial non-centering based on prior-vs.-likelihood precision share.
4. **`margossian2020hamiltonian` (& `rue2009approximate`)** — Directly relevant to Eq. `eq:marg` (Laplace marginalization to avoid joint-MAP collapse) and Section 4.1 (exact Gaussian elimination).
5. **`kucukelbir2017automatic` & `grenioux2023sampling`** — Essential context when discussing NeuTra (`hoffman2019neutra`) and approximate transport map reparameterization vs. proposals.
6. **`lan2015markov` & `levy2018generalizing`** — Key baselines in geometric/learned HMC (explicit Lagrangian alternative to RHMC; neural-network generalized HMC on funnels).
7. **`cui2016dimension` & `zahm2022certified`** — Directly support Section 4.2's gradient/Hessian-based active-subspace discovery for rotated hierarchies.
8. **`abril2023pymc`** — Major Python PPL alongside Stan, NumPyro, and BlackJAX in Section 1.
9. **`bettencourt2019taylor`** — Supports higher-order AD discussion in Pass 2a and Section 2.
