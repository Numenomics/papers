# Prior Art & Baselines: CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling

This document surveys direct prior art and competing baselines for **Paper 5: CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling** (Harlequin #109 — Tier 0 finite-time exact i.i.d. Bayesian sampling via neural-network verification backward linear bound propagation over computation graphs).

---

## 1. Structured Comparison Table

| Method | Exactness / Guarantee | Target Distribution Class | Envelope / Bound Construction | Proposal / Base Family | Unbounded Support & Tails | Evidence ($\log Z$) Output | Primary Bottleneck / Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CROWN-OS\* (Ours)** | **Finite-time exact i.i.d.** (zero MCMC bias) | Arbitrary differentiable log-density computation graphs (DAGs) | **Backward linear bound propagation (CROWN / LiRPA)** yielding per-cell affine bounds $a_B^\top x + b_B$ | **Piecewise-tilted factorized Gaussian / Uniform** (linear tilt absorbed analytically) | **Exact unbounded tail slabs** (no compact truncation bias) | **Anytime deterministic upper/lower bounds** + unbiased importance/OS\* estimate | Curse of dimensionality when non-linearity / non-factorization forces many splits |
| **A\* Sampling** (Maddison et al., 2014) | **Finite-time exact i.i.d.** | Continuous densities with tractable per-region upper bounds | User-supplied / problem-specific upper bound $M_B$ on $\log \pi(x) - \log q(x)$ | Global **Gumbel process** over a fixed base measure $Q$ | Supported if $Q$ has unbounded tails and ratio is bounded | No direct deterministic $\log Z$ bound (requires separate estimator) | **Non-nested tilt trap**: Gumbel process coupling breaks when child cells adopt new, cell-specific linear tilts $a_B^\top x$ |
| **OS\*** (Dymetman et al., 2012) | **Finite-time exact i.i.d.** | High-dimensional discrete/continuous models with tractable local upper bounds | User-supplied / dynamic-programming functional upper bounds | Adaptive mixture of upper-bounding proposals $q_B(x)$ | Depends on user-supplied bounding family | Upper bound $Z_{\text{upper}} = \sum_B Z_B$ tightens monotonically | No general-purpose, automated, tight linear bounder for arbitrary differentiable DAGs |
| **Interval-Arithmetic Rejection Sampling (MRS)** (Sainudiin & York, 2006, 2013) | **Finite-time exact i.i.d.** (with validated numerics) | Locally Lipschitz arithmetical expressions | **Zeroth-order interval arithmetic** (boxwise constant upper/lower bounds) | Piecewise-constant (Uniform) over hyperrectangular partition | **Compact domain required** (tail truncation or ad-hoc transform) | Rigorous interval enclosure $[\underline{Z}, \overline{Z}]$ | **Dependency problem** (wrapping effect) of interval arithmetic yields loose constant bounds; no linear tilt absorption |
| **ARS & Generalized ARS** (Gilks & Wild, 1992; Martino & Míguez, 2011; Hörmann, 1995) | **Finite-time exact i.i.d.** | 1D log-concave (ARS) or $T$-concave / piecewise-bounded (TDR, GARS) | Tangent / secant lines to $\log \pi(x)$ (1D) | Piecewise-exponential (1D) | Exact exponential tails (under log-concavity) | 1D normalizing constant via piecewise integration | **1D / coordinate-wise only** (used inside Gibbs); does not natively scale to coupled $d$-D DAGs |
| **NUTS** (Hoffman & Gelman, 2014) | **Asymptotic** (ergodic MCMC; finite-time biased) | Smooth differentiable densities on $\mathbb{R}^d$ | None (uses gradients $\nabla \log \pi(x)$ for leapfrog trajectories) | Hamiltonian dynamics with recursive binary tree & dual averaging | Unbounded $\mathbb{R}^d$ via kinetic energy | **None** (cannot compute $\log Z$ directly) | **Multimodal trapping**, slow mixing across energy barriers, no finite-time exactness or $\log Z$ |

---

## 2. Exact Novelty Boundaries

Our method occupies a distinct, previously empty intersection of **neural-network verification**, **exact rejection/OS\* sampling**, and **exponential-family tilting**:

1. **Backward linear bound propagation (CROWN / LiRPA) over arbitrary differentiable log-density graphs:**
   Prior exact samplers either rely on hand-crafted problem-specific upper bounds (OS\*, A\* Sampling), 1D concavity/tangent constructions (ARS, TDR), or zeroth-order interval arithmetic (Moore Rejection Sampler). Interval arithmetic suffers severely from the *dependency problem* (treating correlated occurrences of $x_i$ as independent), producing loose constant bounds on each box. By adapting CROWN (Zhang et al., 2018) and general DAG LiRPA (Xu et al., 2020) to $\log \pi(x)$, we obtain **rigorous, first-order affine upper and lower bounds** $\underline{a}_B^\top x + \underline{b}_B \le \log \pi(x) \le \overline{a}_B^\top x + \overline{b}_B$ over any hyperrectangle $B \subseteq \mathbb{R}^d$ in a single GPU-parallelizable backward pass.

2. **Absorbing linear tilts into factorized Gaussian and Uniform bases:**
   Because CROWN produces a *linear* upper bound $\overline{a}_B^\top x + \overline{b}_B$ rather than a constant bound, the linear term $\overline{a}_B^\top x$ can be absorbed **analytically** into a factorized base distribution $q_0(x) = \prod_{i=1}^d q_{0,i}(x_i)$:
   - For a **Gaussian prior/base**, $\mathcal{N}(\mu, \Sigma_{\text{diag}}) \cdot \exp(\overline{a}_B^\top x)$ remains an exact factorized Gaussian (by completing the square), truncated to box $B$ with closed-form normalizing constant $Z_B$ and exact $\mathcal{O}(d)$ inverse-CDF sampling.
   - For a **Uniform prior/base**, $\exp(\overline{a}_B^\top x)$ on box $B$ factors into $d$ independent truncated exponential distributions, again with closed-form $Z_B$ and $\mathcal{O}(d)$ exact sampling.
   This eliminates the massive envelope slack that constant-bound interval methods incur whenever $\nabla \log \pi(x) \neq 0$.

3. **Exact unbounded tail slabs:**
   Interval-arithmetic samplers (Sainudiin & York, 2006, 2013) require compactly supported domains and must truncate unbounded posteriors, introducing truncation error. By pairing a bounded core partition with **unbounded tail slabs** (using factorized Gaussian bases or global quadratic/linear upper bounds that remain integrable on $\mathbb{R}^d \setminus \Omega_{\text{core}}$), CROWN-OS\* covers the entire unbounded support $\mathbb{R}^d$ with **zero truncation bias**.

4. **OS\* avoids the non-nested tilt trap of Gumbel A\* Sampling:**
   In A\* Sampling (Maddison et al., 2014), exactness relies on coupling a single global Gumbel process over a *fixed* base measure $Q$; partitioning a region $B$ into $B_1, B_2$ requires conditioning the Gumbel maximum on $B$ and splitting the same underlying base measure. When CROWN computes **new, tighter, cell-specific linear tilts** $\overline{a}_{B_1}, \overline{a}_{B_2}$ on child boxes, the resulting tilted proposals are **non-nested** ($q_{B_1}, q_{B_2}$ are not restrictions of $q_B$). Re-weighting or coupling a Gumbel process across non-nested tilted measures is nontrivial and breaks standard A\* heap invariants. By contrast, **OS\*** (Dymetman et al., 2012) maintains an explicit adaptive mixture proposal $q(x) = \sum_{B \in \mathcal{P}} \frac{Z_B}{Z_{\mathcal{P}}} q_B(x)$ where $Z_{\mathcal{P}} = \sum_B Z_B$ upper-bounds $Z$: replacing $B$ with $\{B_1, B_2\}$ equipped with arbitrary new tilted densities $q_{B_1}, q_{B_2}$ preserves exactness immediately, with no Gumbel-process coupling required.

---

## 3. Broader Literature Context

### 3.1 Exact Finite-Time Sampling via Gumbel / Adaptive Upper Bounds
- **OS\* (Dymetman, Bouchard, & Carter, 2012):** Introduced the joint optimization-and-sampling framework uniting ARS and A\* search via incremental refinement of functional upper bounds (`arXiv:1207.0742`). Demonstrated primarily on discrete graphical models and high-order HMMs.
- **A\* Sampling (Maddison, Tarlow, & Minka, 2014):** Cast exact continuous sampling as finding the maximum of a Gumbel process using A\* search (NeurIPS 2014). Achieves better sample-efficiency than naive rejection sampling when tight constant bounds on $\log(\pi/q)$ are known, but lacks automated DAG bound propagation and cannot trivially accommodate non-nested cell-specific linear tilts.

### 3.2 Adaptive Rejection Sampling & Piecewise Envelopes
- **ARS (Gilks & Wild, 1992):** Exact 1D sampling for log-concave densities using piecewise-exponential envelopes formed by tangents to $\log \pi(x)$ (*JRSS-C*, 1992).
- **Transformed Density Rejection (Hörmann, 1995; Hörmann, Leydold, & Derflinger, 2004):** Generalizes ARS to $T$-concave densities via concave transformations $T(f(x))$ (*ACM TOMS*, 1995).
- **Generalized ARS (Martino & Míguez, 2010, 2011):** Extends adaptive piecewise-linear / piecewise-exponential rejection envelopes beyond log-concavity to multimodal 1D targets (*Statistics and Computing*, 2011; *Signal Processing*, 2010). All of these methods are fundamentally 1D (or low-dimensional coordinate-wise) and do not generalize to coupled high-dimensional computation graphs.

### 3.3 Coupling From The Past (CFTP) & Exact Diffusion Simulation
- **CFTP (Propp & Wilson, 1996):** Exact stationary sampling of finite-state Markov chains via coalescing coupled trajectories from $t = -\infty$ (*Random Structures & Algorithms*, 1996).
- **Continuous-State & Dominated CFTP (Murdoch & Green, 1998; Kendall, 2004):** Extended CFTP to continuous state spaces (e.g., Multigamma coupler, *Scandinavian Journal of Statistics*, 1998) and geometrically ergodic chains via Foster–Lyapunov drift domination (*Electronic Communications in Probability*, 2004). Practical implementation requires problem-specific monotonicity or small-set minorization conditions that are unavailable for general Bayesian neural/differentiable models.
- **Exact Simulation of Diffusions (Beskos & Roberts, 2005; Pollock et al., 2016/2020):** Exact Algorithm (EA) for diffusions (*Annals of Applied Probability*, 2005) and **ScaLE** (Quasi-stationary Monte Carlo, *JRSS-B*, 2020 / `arXiv:1609.03436`) use Poisson thinning / Brownian bridges to avoid discretization error, but require boundedness or control-variate conditions on $|\nabla \log \pi|^2 + \Delta \log \pi$ that are restrictive for general DAGs.

### 3.4 Interval Analysis, Verified Integration, & Evidence Estimation
- **Interval Analysis & Rigorous Global Search (Moore, Kearfott, & Cloud, 2009; Kearfott, 1996; Neumaier, 1990):** Foundational frameworks for validated enclosure of functions, systems, and global optima using interval arithmetic and branch-and-bound.
- **Moore Rejection Sampler (Sainudiin & York, 2006, 2013):** Auto-validating rejection sampler using interval enclosures over locally Lipschitz arithmetical expressions (*Reliable Computing*, 2013; `arXiv:math/0611479`). Suffers from zeroth-order interval overestimation and compact-box requirements.
- **Bayesian Evidence Estimation — Nested Sampling & SunBURST (Skilling, 2006; Wolfson, 2026):** **Nested Sampling** (*Bayesian Analysis*, 2006) estimates $\log Z$ and posterior samples via stochastic iso-likelihood contour shrinkage, whereas **SunBURST** (`arXiv:2601.19957`, 2026) performs deterministic GPU-accelerated mode-centric Laplace integration for $\log Z$. Neither provides finite-time exact i.i.d. samples from arbitrary non-Gaussian posteriors, whereas CROWN-OS\* simultaneously delivers exact i.i.d. draws and deterministic anytime bounds on $\log Z$.
