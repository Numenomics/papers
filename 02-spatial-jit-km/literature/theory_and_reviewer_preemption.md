# Literature Review: Mathematical Foundations, Stiff Benchmarks & Reviewer Pre-emption

**Paper 2:** *Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC* (Harlequin `#105` + `#84` + `#20`)

---

## 1. Key Theoretical References

### 1.1 Krylov Subspace Methods, Matrix Exponentials & Exponential/Magnus Integrators
The Krylov-Magnus component (`#84`) eliminates linear stiffness from the leapfrog stability limit by analytically integrating the dominant stiff harmonic modes in a rank-$m$ Lanczos subspace while stepping only the smooth nonlinear residual with symmetric Strang kicks.

- **Lanczos (1950)** — *An iteration method for the solution of the eigenvalue problem of linear differential and integral operators* (`lanczos1950iteration`). Introduces the symmetric Lanczos tridiagonalization algorithm, enabling matrix-free projection of a large symmetric operator (here, the whitened negative Hessian $-D \nabla^2 \log p(\mu) D$) onto an $m$-dimensional Krylov subspace using only $m$ Hessian-vector products (HVPs).
- **Magnus (1954)** & **Blanes et al. (2009)** — *On the exponential solution of differential equations for a linear operator* (`magnus1954exponential`) and *The Magnus expansion and some of its applications* (`blanes2009magnus`). Establishes the exponential representation $\exp(\Omega(t))$ for linear non-autonomous differential equations and structure-preserving Magnus integrators that maintain geometric invariants (symplecticity, time-reversibility).
- **Saad (1992)** & **Sidje (1998)** — *Analysis of some Krylov subspace approximations to the matrix exponential operator* (`saad1992analysis`) and *Expokit* (`sidje1998expokit`). Provide *a priori* and *a posteriori* error bounds and practical algorithms for computing $e^{tA}v$ via small Krylov projections without forming dense $d \times d$ matrix exponentials.
- **Moler & Van Loan (2003)** — *Nineteen Dubious Ways to Compute the Exponential of a Matrix, Twenty-Five Years Later* (`moler2003nineteen`). Surveys numerical stability and roundoff trade-offs in matrix exponential evaluation, motivating the $O(m^3)$ eigendecomposition of the $m \times m$ Lanczos tridiagonal matrix $T_m$ followed by $O(md)$ analytic harmonic rotation.
- **Strang (1968)**, **Hairer, Lubich & Wanner (2006)**, & **Hochbruck & Ostermann (2010)** — *On the Construction and Comparison of Difference Schemes* (`strang1968construction`), *Geometric Numerical Integration* (`hairer2006geometric`), and *Exponential integrators* (`hochbruck2010exponential`). Establish symmetric Strang operator splitting, backward error analysis for structure-preserving integrators, and stiffness-independent error bounds for exponential integrators on stiff and highly oscillatory systems.

### 1.2 Auxiliary-Variable / Involutive MCMC, Exact Reversibility & Mixed-Precision Shears
Combining speculative fast-path integration with reversible deoptimization (`#105`) and `bfloat16` inner forces (`#20`) requires exact `float64` detailed balance despite discontinuous control flow and quantized gradients.

- **Duane et al. (1987)** & **Neal (2011)** — *Hybrid Monte Carlo* (`duane1987hybrid`) and *MCMC using Hamiltonian dynamics* (`neal2011mcmc`). Establish volume preservation (symplectic shear) and time-reversibility under momentum negation as the sufficient conditions for exact Metropolis-Hastings (MH) invariance in HMC.
- **Horowitz (1991)** — *A generalized guided Monte Carlo algorithm* (`horowitz1991generalized`). Introduces persistent / partial momentum refreshment (also surveyed in `neal2011mcmc`), which reduces random-walk behavior for short trajectories; relevant when analyzing how momentum-flip rejections on deoptimization bailouts interact with persistent momentum.
- **Tierney (1998)** — *A note on Metropolis-Hastings kernels for general state spaces* (`tierney1998note`). Provides the measure-theoretic necessary and sufficient conditions for MH kernels to satisfy detailed balance on general state spaces, including mixture kernels and state-dependent branch selection.
- **Neklyudov et al. (2020)** & **Cusumano-Towner et al. (2020)** — *Involutive MCMC: a Unifying Framework* (`neklyudov2020involutive`) and *Automating Involutive MCMC using Probabilistic and Differentiable Programming* (`cusumanotowner2020automating`). Formalize MCMC kernels via deterministic involutions $f(f(z)) = z$ on augmented state spaces. In Spatial-JIT (`#105`), the forward-backward guard check—requiring that if the fast path trips the stiffness guard from $(q, p)$, the reverse fast-path probe from $(q_{\text{safe}}, -p_{\text{safe}})$ must *also* trip the guard—enforces an exact involution on the $\{ \text{fast}, \text{safe} \}$ branch indicator.
- **Rasmussen (2003)** — *Gaussian Processes to Speed up Hybrid Monte Carlo for Expensive Bayesian Integrals* (`rasmussen2003gaussian`). Establishes the surrogate-trajectory HMC principle: any deterministic, time-reversible, volume-preserving integrator driven by an approximate force (here, `bfloat16` quantized gradients in `#20`) yields a symmetric proposal whose exact `float64` MH acceptance step preserves the exact `float64` target posterior.

### 1.3 Multiscale & Stiff Bayesian Benchmarks
- **Neal (2003)** — *Slice Sampling* (`neal2003slice`). Introduces **Neal's funnel**, the canonical multiscale benchmark where log-scale $v \sim \mathcal{N}(0, 9)$ induces exponentially varying curvature across the neck ($v < 0$) and mouth ($v > 0$).
- **Rubin (1981)** — *Estimation in Parallel Randomized Experiments* (`rubin1981estimation`). Introduces the **Eight Schools** hierarchical normal model, whose centered parameterization exhibits funnel geometry as group-level variance $\tau \to 0$.
- **Pagani, Wiegand & Nadarajah (2022)** — *An $n$-dimensional Rosenbrock distribution for Markov chain Monte Carlo testing* (`pagani2022ndim`). Provides an analytically tractable high-dimensional curved "banana" manifold where the stiff eigenspace rotates continuously along the ridge.
- **Carpenter (2018)**, **Kidger (2022)**, & **Magnusson et al. (2025)** — *Predator-Prey Population Dynamics: the Lotka-Volterra Model in Stan* (`carpenter2018predator`), *On Neural Differential Equations* / `diffrax` (`kidger2022neural`), and *posteriordb* (`magnusson2025posteriordb`). Standardize stiff ODE inverse-problem benchmarks (e.g., Hudson's Bay lynx-hare Lotka-Volterra) and reference-draw evaluation protocols.
- **Hoffman & Gelman (2014)** & **Bou-Rabee et al. (2025)** — *The No-U-Turn Sampler* (`hoffman2014nouturn`) and *WALNUTS: The Within-Orbit Adaptive Leapfrog No-U-Turn Sampler* (`bourabee2025walnuts`). Represent the state-of-the-art adaptive-path-length and within-orbit adaptive-step-size baselines.

---

## 2. Top 5 Likely Reviewer Objections & Concrete Pre-emptions

### Objection 1: *"Isn't this just WALNUTS (Bou-Rabee et al., 2025)?"*
- **Why reviewers will ask:** Both WALNUTS and Spatial-JIT Krylov-Magnus target multiscale/stiff posteriors (like Neal's funnel) by dynamically adjusting integration resolution within a trajectory while preserving exact reversibility.
- **Key differences:**
  1. **Spectral splitting vs. scalar step-size shrinking:** WALNUTS uses standard leapfrog on the full potential and shrinks the scalar step size via a dyadic micro-step schedule whenever local energy error exceeds a threshold. Our method (`#84`) *analytically integrates* the stiff linear subspace via a rank-$m$ Lanczos Krylov-Magnus flow, removing linear stiffness from the step-size constraint altogether.
  2. **Speculative fixed-shape fast path vs. dynamic NUTS trees:** WALNUTS builds recursive binary NUTS trees with nested dyadic micro-steps, which is inherently control-flow heavy on GPUs/TPUs. Spatial-JIT (`#105`) runs a speculative fixed-length fast path with an early-exit guard and a single reversible `lax.cond` bailout.
  3. **Mixed-precision inner forces:** WALNUTS evaluates all micro-steps in full precision (`fp64`), whereas our method (`#20`) uses `bfloat16` gradients for inner steps and `float64` only at MH endpoints.
- **Concrete pre-emption:** Include a structured comparison table contrasting WALNUTS, NUTS, and Spatial-JIT Krylov-Magnus across *stiffness mechanism*, *reversibility proof*, *XLA/GPU friendliness*, and *precision model*, and run a head-to-head benchmark on Neal's funnel and Lotka-Volterra reporting both gradient evaluations and wall-clock ESS/sec.

### Objection 2: *GPU/TPU Warp Divergence & Static-Shape Overhead in `lax.cond` and `lax.while_loop`*
- **Why reviewers will ask:** On SIMT accelerators (GPUs/TPUs), `jax.lax.cond` across vectorized chains (`vmap`) executes *both* branches whenever any chain in a warp trips the guard, and `lax.while_loop` stalls the warp until the slowest chain finishes.
- **Concrete pre-emption:**
  1. **Low guard-trip regime:** Show empirically that after Krylov-Magnus preconditioning (`#84`), the fast-path guard trips on only a small fraction of iterations (e.g., $\le 5\text{--}15\%$) in the bulk typical set, and measure the exact *wall-clock* overhead of `lax.cond` vs. unconditional safe integration on GPU/CPU.
  2. **Batched-chain design:** Discuss (and if possible evaluate) warp-coherent execution strategies—such as running single-chain-per-device or synchronizing/masking deoptimization only when needed—and report **both** hardware-agnostic cost (meter-weighted `fp64`-equivalent evaluations) and real **wall-clock ESS/sec** on GPU.

### Objection 3: *Sensitivity to Hyperparameters (`anchor_sigma` and `tau_stiff`)*
- **Why reviewers will ask:** Introducing a spatial trust-region/anchoring scale (`anchor_sigma`) and a stiffness guard threshold (`tau_stiff`, alongside `GUARD_DH` / `GUARD_GRAD`) risks brittle per-problem tuning that could invalidate claims of general-purpose robustness.
- **Concrete pre-emption:**
  1. **Scale-invariant defaults:** Derive `anchor_sigma` and `tau_stiff` in whitened coordinates (scaled by the diagonal warmup scale `ims` and dimension-independent per-step $|\Delta H| \sim O(1)$), so defaults transfer across targets without manual tuning.
  2. **2D sensitivity ablation:** Present a grid ablation varying `anchor_sigma` and `tau_stiff` over an order of magnitude on Neal's funnel and Rosenbrock, demonstrating (a) **zero bias** across all settings (guaranteed by exact reversible MH) and (b) a **broad performance plateau** in ESS per unit cost.

### Objection 4: *`float64` vs. `bfloat16` Memory Bandwidth, Casting Overhead & Mantissa-Loss Drift*
- **Why reviewers will ask:** `bfloat16` has only 7 mantissa bits ($\epsilon_{\text{mach}} \approx 2^{-7} \approx 7.8 \times 10^{-3}$). On small-to-medium problems, `fp64`↔`bf16` casting overhead can outweigh compute savings, while on stiff problems `bf16` gradient noise can cause huge $\Delta H$ spikes and MH rejection.
- **Concrete pre-emption:**
  1. **Synergy with Krylov-Magnus:** Explain *why* `#84` makes `#20` viable on stiff targets: the stiff linear modes are integrated analytically in `fp64` via the Lanczos harmonic rotation, so `bfloat16` only computes the *smooth residual force*, drastically reducing the dynamic range required of the `bf16` mantissa.
  2. **Crossover & failure-mode ablation:** Explicitly report the problem-dimension / gradient-cost crossover where `bf16` inner forces beat all-`fp64` in wall-clock time (not just synthetic cost units), and show acceptance rate $\alpha$ as a function of condition number $\kappa$ with and without Krylov-Magnus splitting.

### Objection 5: *Local Krylov Anchor Failure on Rotating Curvature & Multimodal Targets*
- **Why reviewers will ask:** A single rank-$m$ Lanczos subspace built at the warmup mean $\mu$ assumes the stiff eigenspace is approximately stationary. On curved ridges (Pagani et al. 2022 Rosenbrock) or funnels (Neal 2003), the stiff directions rotate or change scale by orders of magnitude across the typical set.
- **Concrete pre-emption:**
  1. **Complementary roles of `#84` and `#105`:** Frame the Spatial-JIT guard (`#105`) as the exact safety net for non-stationary curvature: wherever the local Krylov anchor remains accurate, the fast path takes giant steps; wherever rotating curvature causes the residual force or $|\Delta H|$ to spike past `tau_stiff`, the reversible deoptimization guard catches it and falls back to the tiny-step safe integrator without biasing the chain.
  2. **Honest scope statement:** Explicitly acknowledge in the limitations that Spatial-JIT Krylov-Magnus is a *local* geometric sampler (not a global mode-hopping/tempering algorithm) and relies on multi-chain initialization or tempering for separated modes.
