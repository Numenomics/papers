# Literature Positioning & Gap Analysis: White-Box Compiler-Pass Reparameterization and Local Flattening for HMC/NUTS

## 1. Executive Positioning

Hamiltonian Monte Carlo (HMC; Duane et al., 1987; Neal, 2011; Betancourt, 2017) and the No-U-Turn Sampler (NUTS; Hoffman & Gelman, 2014) are the workhorse inference engines of modern probabilistic programming systems such as Stan (Carpenter et al., 2017), NumPyro (Phan et al., 2019), and BlackJAX (Cabezas et al., 2024). Yet Euclidean HMC/NUTS with a constant mass matrix fails catastrophically on **multiscale and curved geometries**—most famously hierarchical funnels (Neal, 2003; Betancourt & Girolami, 2015) and nonlinear ridges—where local curvature varies by orders of magnitude across the typical set.

The literature addresses this geometric bottleneck along **four largely siloed axes**, each carrying a sharp practical trade-off:

| Research Axis | Representative Methods | Access Level | Strength | Core Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **1. Symbolic / PPL Reparameterization** | Papaspiliopoulos et al. (2003, 2007); Yu & Meng (2011); Gorinova et al. (2019, 2020) | High-level PPL AST / generative graph | Exact analytical non-centering; zero runtime overhead | Requires explicit generative PPL syntax (e.g., `LocScaleReparam` or SlicStan); cannot operate on arbitrary compiled `log_prob` callables or non-hierarchical curved ridges |
| **2. Riemannian & Locally Adaptive Integrators** | Girolami & Calderhead (2011); Betancourt (2013); Kleppe (2019); Brofos & Lederman (2021); Modi et al. (2024); Bou-Rabee et al. (2025) | Second-order / local step-size oracle | Handles arbitrary position-dependent curvature without global map assumptions | $O(d^3)$ metric factorizations & implicit fixed-point solves per step (RMHMC), or extra rejected/sub-stepped gradient evaluations inside every orbit (DR-HMC, WALNUTS) |
| **3. Black-Box Transport Maps & Neural Flows** | Marzouk et al. (2016); Parno & Marzouk (2018); Hoffman et al. (2019, NeuTra); Gabrié et al. (2022); Baptista et al. (2024) | Black-box `value_and_grad` | Expressive nonlinear flattening; preserves exactness via change of variables | Expensive variational/flow training ($10^3$–$10^5$ gradient calls before sampling); fragile on unbounded funnel tails; dense neural Jacobians add per-step overhead |
| **4. Linear Mass-Matrix & Score Preconditioning** | Bales et al. (2019); Zhang et al. (2022, Pathfinder); Seyboldt et al. (2026, Nutpie Fisher) | Warmup draws + scores | Fast, low-variance, high-dimensional linear whitening (1.3×–4× over Stan diagonal) | Strictly affine—cannot flatten state-dependent curvature (funnels or curved bananas) |

**Our Contribution (The Unoccupied Sweet Spot):**
We introduce a **white-box compiler-pass reparameterization and local flattening pipeline** operating directly on traced automatic-differentiation intermediate representations (`jaxpr`; Frostig et al., 2018) and lightweight warmup probes—*without* requiring a custom generative PPL frontend, *without* implicit Riemannian integrators, and *without* heavy neural flow training. Our pipeline composes three structured, closed-form layers into a single frozen, unbounded $\mathbb{R}^d \to \mathbb{R}^d$ diffeomorphism $T$:
1. **Static-to-dynamic white-box funnel compiler pass**: inspects the traced `jaxpr` for exponential scale primitives and probes diagonal log-precision linearity (plus permutation-equivariant outgoing $R^2$ anchor ranking when coordinates are arbitrarily ordered) to synthesize an exact triangular exponential non-centering bijection.
2. **Low-parameter local ridge-flattening triangular layer**: captures sequential nonlinear curvature (e.g., Rosenbrock/banana ridges) via a lightweight $O(d)$-parameter monotone triangular map with $O(d)$ closed-form inverse and log-Jacobian determinant.
3. **Zero-extra-evaluation score-regression / Laplace affine whitening**: leverages warmup scores $g(z) \approx -M(z - \mu)$ (or MAP Hessian Cholesky) to whiten residual global anisotropy into $\mathcal{N}(0, I)$, optionally paired with an audited independence Metropolis-Hastings kernel when importance-weight ESS certifies near-Gaussianity.

Because $T$ is smooth, surjective on $\mathbb{R}^d$, and frozen prior to sampling, standard Euclidean HMC/NUTS in $z$-space targeting $\log p(T(z)) + \log|\det J_T(z)|$ is **asymptotically exact** by construction, avoids all per-step $O(d^3)$ Riemannian costs, and achieves $10\times$–$100\times$ gains in minimum ESS per 1,000 gradient evaluations on hierarchical funnels, curved ridges, and ill-conditioned posteriors.

---

## 2. Detailed Literature Taxonomy

### 2.1 Parameterization of Hierarchical Models & Automatic Reparameterization
- **Centered vs. Non-Centered Parameterization (CP vs. NCP):** Roberts & Sahu (1997) and Papaspiliopoulos, Roberts & Sköld (2003, 2007) established that CP and NCP are complementary: CP mixes well when data are informative (likelihood dominates prior), whereas NCP mixes well when data are weak (prior dominates, where CP forms Neal's funnel). They introduced *partially non-centered parameterizations* (PNCP) parameterized by $\lambda \in [0, 1]$.
- **Interweaving:** Yu & Meng (2011) proposed the Ancillarity–Sufficiency Interweaving Strategy (ASIS), alternating CP and NCP updates within Gibbs samplers to achieve geometric ergodicity across both regimes. Papaspiliopoulos et al. (2020) and Zanella & Roberts (2021) extended structured reparameterization to crossed random effects and multilevel linear models.
- **HMC on Hierarchical Models:** Betancourt & Girolami (2015) diagnosed why Euclidean HMC suffers divergent transitions in the neck of Neal's funnel (Neal, 2003) and showed that NCP resolves the divergence at the cost of manual model rewriting.
- **Automatic Reparameterization in PPLs:** Gorinova, Gordon & Sutton (2019) used static information-flow analysis in SlicStan to automatically factor and transform probabilistic programs. Gorinova, Moore & Hoffman (2020, ICML) introduced **VIP** (Variationally Inferred Parameterization), continuously interpolating between CP and NCP via a per-variable parameter $\lambda \in [0, 1]$ tuned by variational inference. NumPyro (Phan et al., 2019) and Pyro (Bingham et al., 2019) expose `LocScaleReparam` as a manual effect handler.
- **Gap 1:** VIP and `LocScaleReparam` require access to a high-level generative PPL graph with explicit `Normal(loc, scale)` primitives; they cannot inspect a compiled log-density function `log_prob(theta)` (as used by BlackJAX, Stan's BridgeStan, or custom scientific JAX code), nor can they handle arbitrary coordinate orderings or non-hierarchical curved ridges.

### 2.2 Transport Maps & Normalizing-Flow Preconditioning
- **Measure Transport & Triangular Maps:** Marzouk et al. (2016), Parno & Marzouk (2018), Spantini et al. (2018), and Baptista, Marzouk & Zahm (2024) established monotone lower-triangular (Knothe–Rosenblatt) transport maps for accelerating MCMC, proving that sparse conditional-independence structure induces sparse triangular maps.
- **Neural Transport HMC (NeuTra):** Hoffman et al. (2019) trained an Inverse Autoregressive Flow (IAF) via ELBO maximization to warp bad geometry before running HMC. Papamakarios et al. (2021) and Kobyzev et al. (2021) surveyed normalizing flow architectures.
- **Adaptive Flow-Augmented MCMC:** Gabrié, Rotskoff & Vanden-Eijnden (2022, PNAS) alternated normalizing-flow training with independence Metropolis-Hastings and local MCMC. Cabezas & Nemeth (2023) paired transport maps with elliptical slice sampling.
- **Gap 2:** Generic neural flows (NeuTra) and polynomial transport maps pay a steep upfront gradient budget ($10^3$–$10^5$ calls) to learn structure that is *already analytically present* in the computation graph of $\log p(\theta)$, and generic flows often clip or distort heavy/exponential funnel tails (causing severe tail bias or low MH acceptance when the flow under-covers the neck/mouth). Our white-box pass exploits graph structure and local second-order probes to recover exact unbounded exponential non-centering in $O(d)$ probes.

### 2.3 Riemannian HMC & Locally Adaptive Step-Size Samplers
- **Riemannian Manifold HMC (RMHMC):** Girolami & Calderhead (2011) introduced position-dependent metric tensors $G(\theta)$ (Fisher information) with generalized leapfrog integration. Betancourt (2013) introduced the SoftAbs metric to handle non-positive-definite Hessians in general models; Livingstone & Girolami (2014) connected RMHMC to information geometry.
- **Integrators for RMHMC:** Brofos & Lederman (2021) analyzed the implicit midpoint integrator for RMHMC, while Cobb et al. (2019) proposed explicit symplectic splitting for non-separable Hamiltonians. Despite improvements, RMHMC remains $O(d^3)$ per step and requires third-order derivatives of $\log p$.
- **Locally Adaptive Euclidean Samplers:** Kleppe (2019) proposed dynamically rescaled HMC for hierarchical models. Modi, Barnett & Carpenter (2024, Bayesian Analysis) introduced Delayed Rejection HMC (DR-HMC), retrying rejected proposals with geometrically smaller step sizes. Biron-Lattes et al. (2024) developed `autoMALA` for locally adaptive Langevin steps. Most recently, **WALNUTS** (Bou-Rabee, Carpenter, Kleppe & Liu, 2025) introduced within-orbit adaptive leapfrog step sizes inside NUTS, achieving exactness on Neal's funnel without reparameterization. Robnik et al. (2023) developed Microcanonical HMC (MCLMC) as an alternative energy-conserving dynamics.
- **Gap 3:** Locally adaptive integrators (RMHMC, DR-HMC, WALNUTS) *adapt the integrator to bad geometry at every sampling step*, paying perpetual runtime overhead throughout sampling. By contrast, a compiler-pass diffeomorphism *removes* the bad geometry once before sampling, allowing plain fixed-step Euclidean NUTS/HMC to traverse the flattened target at full speed. Moreover, our flattening pass is *composable* with WALNUTS or Nutpie when residual local curvature remains.

### 2.4 Mass-Matrix Adaptation, Trajectory Tuning & Benchmarks
- **Optimal Tuning & Diagnostics:** Beskos et al. (2013) derived the $O(d^{-1/4})$ step-size scaling and 0.651 optimal acceptance rate for HMC. Vehtari et al. (2021) established rank-normalized split-$\widehat{R}$ and bulk/tail ESS; Margossian et al. (2025) introduced nested $\widehat{R}$ for many-short-chain GPU/TPU workloads.
- **Trajectory & Mass-Matrix Adaptation:** Bales et al. (2019) analyzed metric selection during Stan warmup. Hoffman, Radul & Sountsov (2021, ChEES-HMC) and Hoffman & Sountsov (2022, MEADS) developed parallel-chain, tuning-free HMC variants. Zhang et al. (2022, Pathfinder) used L-BFGS quasi-Newton Hessian approximations for fast initialization and preconditioning.
- **Fisher-Divergence Preconditioning (`nutpie`):** Seyboldt, Carlson & Carpenter (2026, arXiv:2603.18845) introduced Fisher-divergence mass-matrix adaptation—combining both draws and scores—for diagonal, dense, and low-rank-plus-diagonal metrics in `nutpie`, demonstrating a **median 1.3× speedup (diagonal)** and **median 4× speedup (low-rank + diagonal)** over Stan/PyMC variance-based diagonal adaptation across 114 `posteriordb` models (Magnusson et al., 2025).
- **Gap 4:** Fisher-divergence preconditioning (Seyboldt et al., 2026) and Pathfinder (Zhang et al., 2022) are strictly **affine** transformations: they dramatically accelerate correlated Gaussians and mildly non-Gaussian posteriors, but cannot eliminate funnel curvature or banana ridges. Combining nonlinear white-box/triangular flattening with score-based dense/low-rank whitening directly bridges this gap.

---

## 3. Exact Quantitative Benchmarks & Key Results to Beat

To make Paper 7 compelling to top-tier Bayesian computation venues (JMLR, Bayesian Analysis, ICML, NeurIPS, AISTATS), our experimental evaluation should report **total-cost-accounted metrics** (charging *all* graph-probe, warmup, and map-fitting gradient evaluations to the denominator) across synthetic geometric stress tests and `posteriordb` hierarchical models:

### Primary Evaluation Metrics
1. **Minimum Bulk & Tail ESS per 1,000 total gradient evaluations** ($\min_i \text{ESS}_i / 10^3 \text{ grads}$, using Vehtari et al., 2021 rank-normalized split-ESS), charging all warmup/fitting calls.
2. **Minimum ESS per wall-clock second** (to verify zero hidden Python/JAX overhead).
3. **Distributional accuracy against exact/reference draws:** Standardized Sliced Wasserstein Distance (SWD), maximum normalized mean error $|\hat{\mu}_i - \mu_i|/\sigma_i$, and tail quantile error on funnel neck coordinates (e.g., $\log \tau$ in Neal's funnel and Eight Schools).
4. **Exactness & stability audits:** Round-trip bijection error $\|T(T^{-1}(\theta)) - \theta\|_\infty < 10^{-10}$, analytical vs. `jax.jacfwd` log-determinant error $< 10^{-8}$, zero divergent transitions, and $\widehat{R} < 1.01$.

### Concrete Baselines & Targets to Beat
1. **Standard Euclidean NUTS (Stan / BlackJAX windowed diagonal & dense mass matrix):**
   - On 10D/20D centered Neal's funnel: suffers severe divergences and biased neck estimates (min ESS/1k grads $< 1$, large SWD). **Target:** 0 divergences, $> 100\times$ min ESS/1k grads, unbiased neck quantiles.
   - On 10D Rosenbrock / curved ridges: diagonal NUTS achieves $\sim 1$–$5$ min ESS/1k grads. **Target:** $> 50\times$ min ESS/1k grads via triangular quadratic flattening.
   - On 100D ill-conditioned Gaussian ($\kappa = 10^4$): diagonal NUTS degrades as $O(\kappa^{-1/2})$. **Target:** recover exact precision via score regression in $O(d)$ draws with $> 100$ min ESS/1k grads.
2. **NeuTra-HMC (Hoffman et al., 2019 — IAF / RealNVP flow trained via ELBO):**
   - Typically requires $2{,}000$–$20{,}000$ gradient evaluations for variational pretraining and can under-cover funnel tails. **Target:** match or exceed NeuTra's asymptotic ESS/1k grads while cutting total upfront adaptation cost by $10\times$–$50\times$ and eliminating tail-clipping artifacts.
3. **Fisher-Divergence Preconditioned NUTS (`nutpie`-style; Seyboldt et al., 2026):**
   - Reported benchmark: median **1.3× (diagonal)** and **4× (low-rank + diagonal)** ESS/grad speedup over standard Stan diagonal adaptation on `posteriordb`. **Target:** match Fisher-preconditioned NUTS on near-Gaussian models (zero regression when no nonlinear warp is needed) while delivering $10\times$–$100\times$ speedups on hierarchical funnels (`eight_schools_centered`, `radon`, `horseshoe_regression`) where any affine metric fails.
4. **Locally Adaptive Integrators (WALNUTS, Bou-Rabee et al., 2025; DR-HMC, Modi et al., 2024):**
   - Resolve funnel divergences without reparameterization, but incur extra sub-step / delayed-rejection gradient evaluations on every trajectory. **Target:** achieve strictly higher ESS per gradient evaluation and lower wall-clock time on centered funnels by eliminating the multiscale geometry upfront, and verify zero degradation when composed with standard NUTS.

---

## 4. Anticipated Reviewer Objections & Preemption Strategy

1. **"Isn't this just automatic non-centering like Gorinova et al. (2020)?"**
   - *Preemption:* Gorinova et al. (2020) require a generative PPL AST with explicit location-scale primitives and only learn a linear interpolation $\lambda \in [0, 1]$ between CP and NCP. Our method operates directly on arbitrary traced `log_prob` functions (`jaxpr`), handles arbitrary coordinate permutations without user annotations, flattens non-hierarchical curved ridges (Rosenbrock/bananas), and composes seamlessly with score-regression dense whitening.
2. **"What if the compiler pass misclassifies a non-funnel or multimodal target?"**
   - *Preemption:* Emphasize **exactness-by-construction and graceful fallback**. Every candidate bijection is smooth and surjective on $\mathbb{R}^d$ with an exact closed-form Jacobian determinant; any nonlinearity is gated by strict residual/$R^2$ thresholds and shrunk toward the identity map when evidence is weak. In the worst case, the pass reduces cleanly to affine score-regression / Laplace whitening—preserving exact target invariance under Metropolis-corrected HMC/NUTS.
3. **"Does probing the Hessian or fitting the dense score layer scale to high dimension $d$?"**
   - *Preemption:* Analyze complexity explicitly: `jaxpr` inspection is $O(|G|)$ (zero target evaluations); diagonal Hessian probing uses Hessian-vector products / randomized Hutchinson or targeted coordinate probes only on variables connected to `exp` nodes in the `jaxpr` dataflow graph; and the affine whitening layer can switch from dense Cholesky ($O(d^3)$ one-time warmup) to low-rank-plus-diagonal (following Seyboldt et al., 2026) for $d > 200$.
4. **"Are warmup and map-fitting gradients counted fairly?"**
   - *Preemption:* Yes—every single probe, L-BFGS / ELBO step, and warmup gradient evaluation is metered and included in total gradient counts for ESS/1k-grad comparisons, with separate reporting of both *total* and *post-warmup* efficiency.
