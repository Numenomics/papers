# Verification Theory, Mathematical Bounds & Reviewer Pre-emption
**Paper 5:** *CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling* (Harlequin #109)  
**Scope:** Mathematical foundations, verified literature citations, and top-5 NeurIPS/ICML/JMLR reviewer objections with concrete pre-emptions.

---

## 1. Verified Mathematical Foundations

### 1.1 Neural Network Verification & Backward Linear Bound Propagation
- **IBP — Interval Bound Propagation (`gowal2018effectiveness`):** Gowal et al. (2018; ICCV 2019) demonstrated that simple layer-wise interval arithmetic can propagate axis-aligned box bounds $[l^{(k)}, u^{(k)}]$ through deep networks in $O(1)$ overhead relative to a forward pass. However, IBP suffers from the *wrapping effect* (loss of inter-neuron correlation), producing vacuous bounds on deep or unregularized networks.
- **CROWN (`zhang2018efficient`):** Zhang et al. (NeurIPS 2018) introduced backward linear bound propagation for general activation functions ($\text{ReLU}$, $\tanh$, $\text{sigmoid}$, $\arctan$). Rather than propagating intervals forward, CROWN propagates linear inequalities backward from the output to the input $x \in \mathcal{B}$:
  $$a_L^\top x + b_L \;\le\; f(x) \;\le\; a_U^\top x + b_U, \qquad \forall x \in [l, u].$$
  In piecewise-tilted OS\*, these linear upper and lower bounds directly induce **piecewise-linearly tilted Gaussian proposals** on each hyperrectangular cell $[l, u]$, where the linear tilt $a_U^\top x$ (or $a_L^\top x$) integrates in closed form against a Gaussian prior.
- **DeepPoly (`singh2019abstract`):** Singh et al. (POPL 2019) formalized a similar polyhedral-plus-interval abstract domain for certifying neural networks (ReLU, sigmoid, tanh, maxpool) and explicitly addressed **floating-point soundness** in abstract transformers via outward rounding.
- **$\text{auto\_LiRPA}$ (`xu2020automatic`):** Xu et al. (NeurIPS 2020) generalized Linear Relaxation-based Perturbation Analysis (LiRPA) to arbitrary PyTorch computational graphs, providing differentiable forward/backward bound propagation on general architectures (ResNets, Transformers, etc.).
- **$\alpha$-CROWN (`xu2021fast`) & $\beta$-CROWN (`wang2021beta`):**
  - Xu et al. (ICLR 2021) replaced CPU-bound LP solvers inside Branch-and-Bound (BaB) with GPU-accelerated backward LiRPA and optimizable relaxation slopes ($\alpha$-CROWN) plus batch splitting.
  - Wang et al. (NeurIPS 2021) added optimizable dual variables ($\beta$-CROWN) to encode per-neuron split constraints, achieving up to three orders of magnitude speedup over LP-based BaB. For Paper 5, $\alpha/\beta$-CROWN motivates **tightening cell-level linear tilts** via lightweight gradient steps or dual splits when a cell's acceptance gap $\exp(b_U - b_L)$ is large.

### 1.2 McCormick Envelopes & Global Optimization Relaxations
- **McCormick Relaxations (`mccormick1976computability`):** McCormick (1976) established systematic convex underestimators and concave overestimators for *factorable* nonconvex functions over box domains $[l, u]$. For a bilinear product $w = x_i x_j$ with $x_i \in [l_i, u_i]$ and $x_j \in [l_j, u_j]$, the McCormick envelope is:
  $$w \ge \max\{l_j x_i + l_i x_j - l_i l_j,\;\; u_j x_i + u_i x_j - u_i u_j\},$$
  $$w \le \min\{u_j x_i + l_i x_j - l_i u_j,\;\; l_j x_i + u_i x_j - u_i l_j\}.$$
  This is directly relevant whenever the target log-density $o(x)$ contains **quadratic, interaction, or multiplicative terms** (e.g., attention/gating products, bilinear likelihoods, or covariance quadratic forms) that must be linearly bounded over each partition cell $[l, u]$.
- **Spatial Branch-and-Bound:** Combined with domain subdivision, McCormick envelopes guarantee convergence of the gap between upper and lower bounds to zero as cell diameter $\max_i (u_i - l_i) \to 0$.

### 1.3 Exact Truncated Normal Sampling & Numerically Stable Log-CDF Differences
- **Extreme-Tail Univariate Truncated Normal Sampling (`robert1995simulation`):** Robert (1995) introduced accept-reject algorithms for one-sided and two-sided truncated normal variables $\mathcal{N}(0, 1)|_{[a, b]}$ that remain efficient far in the tails (using translated exponential proposals with optimal rate $\alpha^*(a) = \frac{a + \sqrt{a^2 + 4}}{2}$ when $a > 0$), avoiding the catastrophic rejection rates of naive Gaussian rejection or inverse-CDF clipping.
- **Minimax Tilting for Multivariate Truncated Normals (`botev2017normal`):** Botev (2017) studied exact i.i.d. simulation and rare-event probability estimation for linearly constrained multivariate normals via minimax exponential tilting, achieving vanishing relative error. (In Paper 5, axis-aligned cells factorize the tilted Gaussian across coordinates, reducing each cell's proposal normalization and sampling to $d$ independent 1D truncated normals—while Botev 2017 provides a natural comparison/extension for non-axis-aligned polytope splits.)
- **Numerically Stable Log-CDF Differences (`maechler2012accurately`):** Computing cell masses $\int_l^u \exp(-\frac{1}{2} x^2 + c^\top x)\,dx$ requires evaluating $\log(\Phi(b) - \Phi(a))$ without catastrophic cancellation when $a, b$ are close or both lie deep in the tail ($a, b \gg 0$ or $a, b \ll 0$). Mächler (2012) established the optimal two-branch `log1mexp(x)` algorithm (switching at $x = \log 2$ between $\log(-\text{expm1}(-x))$ and $\text{log1p}(-\exp(-x))$), which underpins numerically stable log-CDF differences (via `log_ndtr` + `log1mexp`) in modern libraries (R, TensorFlow Probability, JAX).

### 1.4 Exact Sampling, OS\* vs. A\* Sampling, & Certified Evidence Enclosures
- **Adaptive Rejection Sampling (`gilks1992adaptive`):** Gilks & Wild (1992) introduced ARS for univariate log-concave densities using piecewise-exponential upper envelopes and lower squeezing functions. Paper 5 generalizes this philosophy to *non-log-concave* multivariate densities by replacing tangents with CROWN linear relaxations over adaptive box partitions.
- **The OS\* Algorithm (`dymetman2012os`):** Dymetman, Bouchard, & Carter (2012) unified A\* optimization and adaptive rejection sampling into **OS\***, incrementally refining a piecewise upper-bound proposal over a partitioned state space to produce exact i.i.d. samples.
- **A\* Sampling (`maddison2014astar`):** Maddison, Tarlow, & Minka (2014) reframed continuous exact sampling as finding the maximum of a continuous **Gumbel process** via A\* search over bounded subregions.
- **Certified $\log Z$ Enclosures & Adaptive Partitioning (`kuck2019approximating`):** Kuck et al. (NeurIPS 2019, *ADAPART*) showed how adaptive partitioning converts deterministic upper bounds into nested structures for exact sampling and tight partition-function bounds. In Paper 5, every partition $\{B_k\}_{k=1}^K$ with cell-wise CROWN upper/lower linear bounds $(a_{U,k}, b_{U,k})$ and $(a_{L,k}, b_{L,k})$ yields a **deterministic certified enclosure** on the log-partition function:
  $$\log \sum_{k=1}^K \int_{B_k} p_0(x)\exp(a_{L,k}^\top x + b_{L,k})\,dx \;\le\; \log Z \;\le\; \log \sum_{k=1}^K \int_{B_k} p_0(x)\exp(a_{U,k}^\top x + b_{U,k})\,dx.$$

---

## 2. Top 5 Likely NeurIPS / ICML / JMLR Reviewer Objections & Pre-emptions

### Objection 1: Curse of Dimensionality / Axis-Aligned Wrapping Past $15\text{D}\text{--}20\text{D}$
- **The Objection:** *"Axis-aligned box partitioning scales as $O(2^d)$ in the worst case, and IBP/CROWN bounds suffer from the wrapping effect when the target density has strong off-axis correlations. Beyond $d \approx 15\text{--}20$, the partition tree will explode before the acceptance rate becomes non-trivial."*
- **Concrete Pre-emption:**
  1. **Acknowledge the exactness-vs-dimension boundary honestly:** Do not claim $1000\text{D}$ exact sampling. Position Paper 5 clearly for **moderate-dimensional exact inference ($d \le 20$)** (e.g., Bayesian ODEs, low-dimensional neural surrogates, physics/robotics posteriors, calibration) where certified $\log Z$ and exact i.i.d. draws are otherwise unavailable.
  2. **Highlight why linear tilts beat constant bounds:** Unlike constant-per-box OS\*, CROWN provides a *first-order linear tilt* $a_{U,k}^\top x + b_{U,k}$ per cell, reducing local approximation error from $O(\text{diam}(B_k))$ (Lipschitz/constant) to $O(\text{diam}(B_k)^2)$ (second-order curvature) for smooth $o(x)$.
  3. **Empirical & algorithmic mitigation:** Report acceptance rate and partition count $K$ vs. dimension $d \in \{2, 5, 10, 15, 20\}$ on both isotropic and correlated targets, and include a pre-whitening / Cholesky or PCA coordinate alignment (absorbing linear correlation into the Gaussian prior $p_0(x)$) so that axis-aligned splits align with principal curvature directions.

### Objection 2: Soundness Under Finite-Precision Floating-Point Arithmetic
- **The Objection:** *"CROWN and `log_ndtr` are executed in IEEE-754 floating-point arithmetic. As shown by Jia & Rinard (2021), real-arithmetic NN verifiers can produce unsound bounds due to rounding error. How can you claim your $\log Z$ enclosure and rejection acceptance probabilities are 'certified'?"*
- **Concrete Pre-emption:**
  1. **Cite the soundness literature directly:** Cite Jia & Rinard (`jia2021exploiting`) and Singh et al. (`singh2019abstract`) to show awareness of the $\mathbb{R}$ vs. $\mathbb{F}$ semantic gap.
  2. **Outward / directed rounding:** Ground the implementation in classical interval arithmetic (`moore1966interval`, `rump1999intlab`): round upper-bound slopes/intercepts toward $+\infty$ and lower-bound slopes/intercepts toward $-\infty$ (or add a rigorous IEEE-754 machine-epsilon accumulation bound $\Delta_{\text{fp}}$ per layer) when computing $(a_{U,k}, b_{U,k})$ and $(a_{L,k}, b_{L,k})$.
  3. **Precision accounting in $\log Z$:** Explicitly separate *mathematical relaxation soundness* (guaranteed by CROWN/McCormick + outward rounding) from *quadrature/CDF evaluation error* (bounded via `log1mexp` and `log_ndtr` error tolerances), and optionally verify a subset of $\log Z$ enclosures in double precision (`float64`) vs. `float32`.

### Objection 3: Requirement of a Global Upper Bound $M_{\text{global}}$ on $o(x)$ (Especially for Unbounded Domains)
- **The Objection:** *"Exact rejection / OS\* sampling requires a valid global upper bound on the target log-density (or residual $o(x)$) over the entire support $\mathbb{R}^d$. Neural networks on unbounded Gaussian priors have no a priori bounded domain $[l, u]$—how do you bound the tails outside the CROWN box?"*
- **Concrete Pre-emption:**
  1. **Explicitly handle unbounded tails:** Never silently truncate the Gaussian prior to $[-R, R]^d$ without accounting for the tail! Provide a rigorous tail-domination construction: e.g., (a) a known global quadratic/Lipschitz growth bound on $o(x)$ outside a core box $[-R, R]^d$ (such as spectral-norm / Lipschitz constant bounds on the network, or a bounded-domain likelihood model), or (b) an explicit **truncated-support certification** where the remaining Gaussian tail mass $\epsilon_{\text{tail}} = \mathbb{P}_{p_0}(x \notin [-R, R]^d)$ is bounded analytically and propagated into the $[\log Z_{\text{low}}, \log Z_{\text{high}}]$ enclosure.
  2. **Verify no silent bias:** Prove that if $o(x) \le M_{\text{tail}}(x)$ on $\mathbb{R}^d \setminus [-R, R]^d$ with integrable $\exp(M_{\text{tail}}(x)) p_0(x)$, the outer tail region simply becomes an additional (rarely proposed) cell in the OS\* mixture, preserving **100% exactness** on $\mathbb{R}^d$.

### Objection 4: Why OS\* Instead of Gumbel A\* Sampling Under Variable Tilts?
- **The Objection:** *"Maddison et al. (2014) already proposed A\* Sampling for exact continuous sampling using upper bounds over partitioned domains. Why use piecewise-tilted OS\* instead of A\* Sampling?"*
- **Concrete Pre-emption:**
  1. **Amortization across i.i.d. draws:** Gumbel A\* Sampling (`maddison2014astar`) draws a *fresh* Gumbel process realization for every single sample, requiring a new A\* tree traversal per sample. In contrast, OS\* (`dymetman2012os`) constructs and refines a **reusable piecewise proposal distribution** $\{q_k\}_{k=1}^K$ that amortizes the CROWN bound-propagation cost over all $N$ subsequent i.i.d. draws.
  2. **Native compatibility with variable linear tilts:** In A\* Sampling, each node's Gumbel bound depends on the *base measure integral* $\int_{B_k} p_0(x)\,dx$. Under CROWN, each cell $B_k$ has its *own* variable linear tilt $\exp(a_{U,k}^\top x + b_{U,k})$—absorbing this tilt into the cell's proposal turns $q_k$ into a tilted truncated Gaussian whose exact integral and exact sample (via Robert 1995) are available in closed form.
  3. **Simultaneous $\log Z$ certification:** The OS\* partition directly yields deterministic lower and upper bounds $[\log Z_{\text{low}}, \log Z_{\text{high}}]$ at zero extra algorithmic cost, whereas A\* Sampling alone does not produce deterministic evidence enclosures.

### Objection 5: Cost of Partitioning & Bound Propagation vs. NUTS
- **The Objection:** *"Why pay the exponential/tree-building cost of CROWN partitioning when NUTS (Hoffman & Gelman, 2014) runs in milliseconds per gradient evaluation and scales to high dimensions?"*
- **Concrete Pre-emption:**
  1. **Different inferential guarantees (Exact + Certified $\log Z$ vs. Asymptotic MCMC):** NUTS (`hoffman2014no`) is asymptotically exact only in the $t \to \infty$ limit, produces correlated samples, has no finite-time total-variation guarantee, and **cannot** compute certified bounds on $\log Z$ (nor reliably jump across separated modes with deep energy barriers).
  2. **Multimodal & sharp-ridge failure modes:** Demonstrate at least one synthetic/real multimodal or narrow-ridge posterior where NUTS suffers mode collapse or poor ESS/$\hat{R}$, while CROWN-OS\* discovers all modes deterministically via bound-guided splitting and achieves zero autocorrelation.
  3. **Amortized wall-clock breakeven:** Show total wall-clock time to reach a target **effective sample size (ESS)** *plus* evidence estimation (e.g., NUTS + bridge sampling/AIS vs. CROWN-OS\*), highlighting that once the partition is built, i.i.d. sampling from the piecewise-tilted Gaussian mixture is embarrassingly parallel on GPU.
