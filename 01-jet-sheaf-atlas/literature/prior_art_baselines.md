# Prior Art & Baselines: Jet-Sheaf Atlas

**Scope:** Literature review and baseline specification for Paper 1 — *"Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases"* (fusing Harlequin #77 `jax.jet` Radial-Ray Collapse and #79 Čech-Nerve Sheaf-Glued Local Atlas).

All citations below are verified against primary publication records (JMLR, JASA, Econometrica, Statistica Sinica, Statistical Science, J. Chem. Phys., JSS, NeurIPS, TMLR, Bayesian Analysis, IEEE SPM, and arXiv).

---

## 1. Structured Comparison vs. Jet-Sheaf Atlas

| Method / Family | Representative Citation(s) | Local Geometry / Proposal | Radial / Directional Decoupling | Multi-Chart / Multi-Mode Gluing | Weighting / Evidence Estimator | Taylor-Mode AD (`jax.jet`) | Normalizing-Flow-Free | Primary Limitation Addressed by Jet-Sheaf Atlas |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Multi-Path Pathfinder + PSIS** | Zhang et al. (2022); Vehtari et al. (2024) | L-BFGS inverse-Hessian Gaussians along optimization paths | None (full-$d$ Cartesian Gaussian) | Independent paths resampled via PSIS | PSIS / Pareto $\hat{k}$ diagnostic | No | Yes | Elliptical local proposals miss radial skewness/heavy tails; no overlap-aware chart gluing |
| **Multi-Modal Laplace Mixture + SNIS** | Egéa et al. (2026) | Weighted Gaussian mixture at local modes | None | Global mixture weights from local Laplace evidence | Self-normalized IS (SNIS) | No | Yes | Purely quadratic local log-density; breaks down on ridges, skewness, and overlapping chart boundaries |
| **Wrapped Gaussian Laplace on Manifolds** | Hartmann et al. (2026) | Tangent-space Gaussian pushed forward via closed-form contrast maps | None (geodesic / contrast-function pushforward) | Single chart or tangent-space pushforward | Closed-form density evaluation | No | Yes | Focused on manifold curvature; lacks radial Taylor collapse and Čech-nerve multi-chart gluing |
| **Spherical-Radial Integration & APS** | Monahan & Genz (1997); Bauwens et al. (2004); Geweke (1989) | Modal standardization + $(r, u) \in \mathbb{R}_+ \times S^{d-1}$ | Explicit radial $r$ vs. unit-sphere $u$ | Typically single-center (unimodal) | Quadrature in $r$ + randomized/QMC on $S^{d-1}$; or polar IS/CDF inversion | No | Yes | Single-mode centering fails on disconnected/non-convex atlases; no high-order AD jets along rays |
| **AMIS / Defensive & Generalized MIS** | Veach & Guibas (1995); Owen & Zhou (2000); Cornuet et al. (2012); Bugallo et al. (2017); Martino et al. (2017); Elvira et al. (2019) | Iterative parametric / layered mixture proposals | None | Balance / power heuristic; deterministic mixture | Unbiased / self-normalized MIS; defensive mixtures | No | Yes | Proposals remain standard parametric families (Gaussian/Student-$t$); no topological Čech nerve or radial jet collapse |
| **SeMIS (Sequential MIS)** | Li, Xiao, & Liao (2025/2026) | Softly truncated prior bridging to posterior | None | Sequential mixture across bridging temperatures | All-sample MIS evidence + importance resampling | No | Yes | Requires sequential bridging schedule; no local chart atlas or radial Taylor-mode collapse |
| **Bridge Sampling & MBAR** | Meng & Wong (1996); Shirts & Chodera (2008); Gronau et al. (2020) | Arbitrary pairs or $K$ equilibrium/proposal states | None | Optimal algebraic reweighting across overlapping states | Iterative optimal bridge / binless MBAR equations | No | Yes | Estimator/reweighting layer only; does not construct radial-collapsed local proposals |
| **Amortized Bayesian Workflow** | Li et al. (2026); Habermann et al. (2025) | Neural generative posterior (flows/transformers) | None | Neural global map | PSIS $\hat{k}$-gated fallback to MCMC | No | **No** (uses neural flows) | Requires upfront simulation training; not normalizing-flow-free |
| **Taylor-Mode AD (`jax.jet`)** | Bettencourt et al. (2019); Dangel et al. (2025) | Univariate/multivariate Taylor polynomials (jets) | N/A (AD primitive) | N/A | N/A | **Yes** | N/A | Used for Neural ODEs/PINNs/PDEs; not yet coupled with radial IS or sheaf-glued Bayesian atlases |
| **Jet-Sheaf Atlas (Ours)** | *Proposed* | Local charts $\{U_k\}$ with affine/Laplace preconditioning | **Yes:** 1D ray $r \mapsto \log \pi(\mu_k + r L_k u)$ | **Yes:** Čech-nerve overlap graph + sheaf gluing / partition of unity | Exact IS / PSIS / MBAR-consistent chart normalization | **Yes** (`jax.jet` along rays) | **Yes** | — |

---

## 2. Thematic Literature Review

### 2.1 Multi-Path Pathfinder, PSIS, and Amortized Workflows
* **Pathfinder** (Zhang et al., 2022, *JMLR*) runs L-BFGS along optimization trajectories, constructs normal approximations from quasi-Newton inverse-Hessian estimates, selects the minimum-KL candidate, and combines multiple independent runs via **Multi-Path Pathfinder** with Pareto-smoothed importance resampling. It achieves 1–3 orders of magnitude fewer log-density/gradient evaluations than ADVI or short HMC warmup.
* **Pareto Smoothed Importance Sampling (PSIS)** (Vehtari et al., 2024, *JMLR*) stabilizes heavy-tailed importance ratios by fitting a generalized Pareto distribution (GPD) to the upper tail and introduces the $\hat{k}$ diagnostic ($\hat{k} < 0.5$ / $0.7$) as a reliability gate.
* **Amortized Bayesian Workflow** (Li et al., 2026, *TMLR*) and **Amortized Bayesian Multilevel Models** (Habermann et al., 2025, *Bayesian Analysis*) use PSIS $\hat{k}$ diagnostics to gate fast neural amortized posteriors and fall back to MCMC when $\hat{k}$ signals poor overlap. Unlike Jet-Sheaf Atlas, these rely on trained neural density estimators (normalizing flows) rather than flow-free local geometry.

### 2.2 Spherical-Radial Integration & Directional/Polar Importance Sampling
* **Monahan & Genz (1997)** (*JASA*) introduced spherical-radial integration rules for Bayesian computation: centering/scaling at the posterior mode, transforming $\theta \to (r, u) \in \mathbb{R}_+ \times S^{d-1}$, and decoupling 1D radial integration (e.g., Gauss-Hermite/Simpson) from randomized spherical integration over $S^{d-1}$.
* **Geweke (1989)** (*Econometrica*) established split-$t$ and directional importance sampling diagnostics for econometric posteriors.
* **Bauwens, Bos, van Dijk, & van Oest (2004)** (*Journal of Econometrics*) developed **Adaptive Radial-Based Direction Sampling (ARDS / Adaptive Polar Sampling)**, sampling directions via MH/IS in a location-scale transformed polar subspace and inverting the conditional 1D radial CDF along each ray.
* **Gap:** Classical spherical-radial methods center on a single mode (or adapt a single global location-scale matrix) and evaluate the radial profile pointwise rather than collapsing it via high-order Taylor-mode AD (`jax.jet`).

### 2.3 Multiple Importance Sampling (MIS) & Adaptive IS (AMIS)
* **Veach & Guibas (1995)** (*SIGGRAPH*) formalized **Multiple Importance Sampling (MIS)** and proved near-optimality of the **balance heuristic** (and power heuristic), which defines a partition-of-unity weighting across multiple proposal distributions.
* **Owen & Zhou (2000)** (*JASA*) introduced **defensive mixture importance sampling** (combining targeted proposals with a heavy-tailed/safe component) and control variates to guarantee bounded variance.
* **Cornuet, Marin, Mira, & Robert (2012)** (*Scandinavian Journal of Statistics*) introduced **AMIS**, recycling all past and present samples via deterministic mixture weighting at each adaptive iteration.
* **Martino, Elvira, Luengo, & Corander (2017)** (*Statistics and Computing*) proposed **Layered Adaptive Importance Sampling (LAIS)**, decoupling MCMC-based proposal adaptation from MIS weight evaluation.
* **Bugallo et al. (2017)** (*IEEE Signal Processing Magazine*) and **Elvira, Martino, Luengo, & Bugallo (2019)** (*Statistical Science*) unified MIS sampling/weighting schemes under **Generalized Multiple Importance Sampling (GMIS)**, establishing variance rankings across deterministic-mixture and single-sample estimators.

### 2.4 Bridge Sampling, MBAR, and Local-Chart / Laplace Mixtures
* **Meng & Wong (1996)** (*Statistica Sinica*) derived the asymptotically optimal **bridge sampling** estimator for normalizing-constant ratios $c_1/c_2$, implemented for general Stan/Bayesian models in **`bridgesampling`** (Gronau, Singmann, & Wagenmakers, 2020, *JSS*).
* **Shirts & Chodera (2008)** (*J. Chem. Phys.*) generalized Bennett Acceptance Ratio (BAR) to $K \ge 2$ states via **MBAR**, providing the minimum-variance binless estimator for combining samples across overlapping local states/charts without histogram discretization.
* **Multi-modal Laplace-based sampling** (Egéa, Gu, Rudolf, & Sprungk, 2026, `arXiv:2611.03773`) derives non-asymptotic $O(n^{-1/2})$ Hellinger bounds (with polynomial dimension dependence) for weighted Gaussian Laplace mixtures used as SNIS and IMH proposals.
* **Beyond Laplace** (Hartmann et al., 2026, `arXiv:2607.01909`) pushes forward tangent-space Gaussians onto statistical manifolds via closed-form contrast-function approximations of exponential/logarithmic maps, avoiding ODE geodesic solvers.
* **Sequential Multiple Importance Sampling (SeMIS)** (Li, Xiao, & Liao, 2025/2026, `arXiv:2507.05114`) bridges prior and posterior using a softly truncated prior and all-sample MIS evidence estimation.

### 2.5 Taylor-Mode Automatic Differentiation (`jax.jet`) & JAX Ecosystem
* **Bettencourt, Johnson, & Duvenaud (2019)** (*NeurIPS Workshop*) introduced Taylor-mode AD in JAX (`jax.experimental.jet`), propagating truncated univariate/multivariate Taylor polynomials (jets) in a single forward pass to avoid the $O(\exp(k))$ overhead of nested `jvp`/`grad` calls.
* **Dangel, Siebert, Zeinhofer, & Walther (2025)** (*NeurIPS 2025*, `arXiv:2505.13644`) introduced **Collapsing Taylor Mode AD**, further compressing Taylor-mode computational graphs for differential operators.
* **BlackJAX** (Cabezas et al., 2024, `arXiv:2402.10797`) provides composable, JIT-compiled MCMC/SMC/VI kernels in JAX, serving as the natural ecosystem benchmark for GPU-accelerated NUTS/HMC and SMC baselines.

---

## 3. Exact Novelty Boundaries

### What Is Already Taken (Prior Art)
1. **Multi-mode / multi-path Laplace & quasi-Newton Gaussian mixtures + PSIS/SNIS:** Claimed by Multi-Path Pathfinder (Zhang et al., 2022), PSIS (Vehtari et al., 2024), and Multi-Modal Laplace-Based Sampling (Egéa et al., 2026).
2. **Spherical-radial coordinate decoupling ($r, u$) for Bayesian integration:** Claimed by Monahan & Genz (1997) and Adaptive Radial-Based Direction Sampling (Bauwens et al., 2004).
3. **Partition-of-unity / balance-heuristic MIS & adaptive mixture IS:** Claimed by Veach & Guibas (1995), Owen & Zhou (2000), Cornuet et al. (2012), and Elvira et al. (2019).
4. **Optimal multi-state normalizing-constant reweighting:** Claimed by Meng & Wong (1996) and MBAR (Shirts & Chodera, 2008).
5. **Taylor-mode AD (`jax.jet`) and graph collapsing:** Claimed by Bettencourt et al. (2019) and Dangel et al. (2025) for Neural ODEs/PDEs.

### What Is Genuinely Unclaimed (Jet-Sheaf Atlas White Space)
1. **1D Radial Taylor-Mode (`jax.jet`) Collapse for Bayesian Integration:** Propagating a single univariate Taylor jet along each ray $r \mapsto \log \pi(\mu_k + r L_k u)$ to obtain high-order radial polynomials/surrogates (capturing skewness, kurtosis, and tail decay along rays) in one vectorized `jax.jet` pass—eliminating both $O(\exp(k))$ nested AD and learned normalizing flows.
2. **Čech-Nerve Sheaf-Glued Local Atlases:** Explicitly constructing the Čech nerve $\mathcal{N}(\mathcal{U})$ of overlapping local charts $\{U_k\}$, enforcing sheaf-consistent overlap/gluing relations across chart intersections $U_i \cap U_j$, and combining chart normalizing constants via MBAR/bridge-consistent or partition-of-unity gluing rather than naive mixture weighting.
3. **The Fused Architecture:** Combining (1) and (2)—using radial Taylor-mode collapse *inside* each local chart of a Čech-nerve sheaf atlas so that non-Gaussian local geometry is resolved analytically along rays while global multimodality, ridges, and chart overlaps are glued with exact IS/PSIS guarantees.

---

## 4. Recommended Baseline Configurations for Experiments

To establish a rigorous, fair evaluation without normalizing flows, experiments should compare **Jet-Sheaf Atlas** against six complementary baselines on equal log-density/gradient evaluation budgets and wall-clock GPU time:

1. **Multi-Path Pathfinder + PSIS** (Zhang et al., 2022; Vehtari et al., 2024):
   - *Role:* Fast quasi-Newton VI + PSIS baseline.
   - *Config:* $K$ parallel L-BFGS paths (matched to number of atlas charts $K$), default history size $J=6$, PSIS resampling with $\hat{k}$ reporting.
2. **Multi-Modal Laplace Mixture + SNIS/PSIS** (Egéa et al., 2026):
   - *Role:* Direct ablation of *no radial jet collapse* and *no sheaf gluing* (purely quadratic local charts + standard mixture weights).
   - *Config:* Same chart centers $\{\mu_k\}$ and local Hessians as Jet-Sheaf Atlas, using Gaussian mixture proposal + balance-heuristic SNIS/PSIS.
3. **Monahan-Genz Spherical-Radial IS / Quadrature** (Monahan & Genz, 1997):
   - *Role:* Classical radial-directional baseline without `jax.jet` or multi-chart sheaf atlas.
   - *Config:* Modal standardization at MAP, randomized unit-sphere directions $u \sim \mathrm{Unif}(S^{d-1})$ (or RQMC Sobol), Gauss-Hermite/adaptive radial rule.
4. **Defensive AMIS (Balance Heuristic)** (Owen & Zhou, 2000; Cornuet et al., 2012; Elvira et al., 2019):
   - *Role:* Adaptive mixture IS baseline.
   - *Config:* $K$-component Student-$t$ ($\nu=4$) defensive mixture updated over $T$ adaptation rounds with deterministic mixture (balance-heuristic) weights.
5. **Bridge Sampling / MBAR** (Meng & Wong, 1996; Shirts & Chodera, 2008; Gronau et al., 2020):
   - *Role:* Gold-standard normalizing-constant / evidence estimator across overlapping local proposals.
   - *Config:* Iterative Meng-Wong / MBAR solver applied to local chart samples to benchmark evidence accuracy ($\log Z$) and variance.
6. **NUTS / HMC (BlackJAX)** (Cabezas et al., 2024):
   - *Role:* Gold-standard asymptotic MCMC reference for posterior expectations, 1-Wasserstein distance, and ESS per gradient evaluation.
   - *Config:* $K$ parallel chains in BlackJAX with standard window-adapted step size and mass matrix.
