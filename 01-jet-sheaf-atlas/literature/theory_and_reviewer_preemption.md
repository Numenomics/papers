# Mathematical Foundations, Diagnostics & Reviewer Pre-emption
**Paper 1:** *Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases* (Harlequin #77 + #79)  
**Companion BibTeX:** [`theory_and_reviewer_preemption.bib`](./theory_and_reviewer_preemption.bib)

---

## 1. Mathematical Building Blocks & Key References

### 1.1 Taylor-Mode Automatic Differentiation (1D Directional Jets)
- **Griewank & Walther (2008), Ch. 13 (`griewank2008evaluating`)**: Establishes univariate Taylor arithmetic as an extension of forward-mode AD. Propagating a truncated $K$-th order Taylor polynomial along a single direction $v \in S^{D-1}$ costs $\mathcal{O}(K^2)$ (or $\mathcal{O}(K)$ for linear/elementwise primitives with FFT/recursive rules) per evaluation, avoiding the exponential $\mathcal{O}(e^K)$ / combinatorial explosion of nested first-order AD.
- **Bettencourt, Johnson, & Duvenaud (2019) (`bettencourt2019taylor`)**: Introduces `jax.experimental.jet`, propagating truncated Taylor polynomials through JAX computation graphs via generalized Faà di Bruno rules. Crucially, `jet` gives exact $K$-th order directional derivatives of $\log \pi(x_0 + r v)$ along a ray $v$ in a single forward pass without materializing $D \times D$ Hessians or higher-order tensors.
- **Yachmenev, Vogt, Fernández Corral, & Saleh (2025) (`yachmenev2025vibrojet`)**: *Vibrojet* demonstrates modern Taylor-mode AD in JAX for high-order series expansions of complex coordinate transformations and linear-algebra primitives, confirming its practical viability for high-order scientific computing beyond toy Neural ODEs.
- **Bilodeau, Stringer, & Tang (2024) (`bilodeau2024stochastic`)**: Establishes stochastic convergence rates for adaptive quadrature in Bayesian inference, providing statistical precedent for using local higher-order/quadrature structure to normalize posteriors.

### 1.2 Sinh-Arcsinh (SAS) & Heavy-Tailed Radial Proposals in Log-Radius Coordinates
- **Jones & Pewsey (2009) (`jones2009sinh`)**: Defines the four-parameter normal sinh-arcsinh (NSAS) family via the monotone bijection
  $$Z = \sinh\!\left(\delta \sinh^{-1}(X) - \varepsilon\right),$$
  where $\varepsilon \in \mathbb{R}$ controls skewness and $\delta > 0$ controls tail weight ($\delta < 1$ yields heavier-than-Gaussian tails; $\delta > 1$ yields lighter tails).
- **Role in Jet-Sheaf Atlas**: In polar/spherical coordinates around a chart center $c_i$ with local whitening $L_i$, the volume element introduces a $(D-1)\log r$ Jacobian term; working in log-radius $u = \log r$ maps $(0, \infty)$ to $\mathbb{R}$ and makes the radial target density $\log p(u \mid v) = \log \pi(c_i + e^u L_i v) + D u$ smooth and unimodal along typical rays, yet asymmetric (skewed toward the typical-set shell). Matching the first $K \ge 4$ jet derivatives of $\log p(u \mid v)$ to a SAS or Student-$t$ proposal in $u$-space captures mode, curvature, skewness, and tail heaviness in closed form with exact tractable log-density.

### 1.3 Sheaf Laplacians, Čech Nerve Synchronization & Holonomy Diagnostics
- **Curry (2014) (`curry2014sheaves`)** & **Hansen & Ghrist (2019) (`hansen2019spectral`)**: Formalize cellular sheaves $\mathcal{F}$ over cell complexes (here, the Čech nerve $\mathcal{N}(\mathcal{U})$ of overlapping local charts $\{U_i\}$) and the **sheaf Laplacian** $L_{\mathcal{F}} = \delta^0{}^\top \delta^0$. Key theorem: the kernel $\ker L_{\mathcal{F}} \cong H^0(\mathcal{N}; \mathcal{F})$ consists of globally consistent sections (reconciled log-normalizing constants / chart weights), while nonzero energy $s^\top L_{\mathcal{F}} s = \|\delta^0 s\|^2$ measures **obstruction / cycle inconsistency (holonomy)** across overlapping charts.
- **Singer (2011) (`singer2011angular`)** & **Bandeira, Singer, & Spielman (2013) (`bandeira2013cheeger`)**: Establish spectral relaxation and Cheeger-type inequalities for the **graph connection Laplacian** (an $O(d)$ / $U(1)$ special case of cellular sheaf Laplacians). Their spectral gap results justify using the lowest eigenvalues/eigenvectors of $L_{\mathcal{F}}$ both to synchronize local chart offsets under noisy overlap estimates and to bound worst-case synchronization error via the algebraic connectivity $\lambda_2(L_{\mathcal{F}})$.

### 1.4 Quasi-Monte Carlo on Spheres & Angular Central Gaussian (ACG) Proposals
- **Tyler (1987) (`tyler1987statistical`)**: Introduces the **Angular Central Gaussian (ACG)** distribution on $S^{D-1}$ with density $p_{\text{ACG}}(v; \Sigma) \propto (v^\top \Sigma^{-1} v)^{-D/2}$, arising from projecting $\mathcal{N}(0, \Sigma)$ onto the unit sphere, along with its MLE / scatter matrix estimator. Using ACG (or whitened-sphere) directional proposals aligns rays with the local covariance $\Sigma_i$ of chart $i$.
- **Brauchart & Grabner (2015) (`brauchart2015distributing`)** & **Dick, Kuo, & Sloan (2013) (`dick2013high`)**: Survey low-discrepancy point sets on $S^{D-1}$ (minimal energy configurations, spherical $t$-designs) and high-dimensional QMC integration. Randomized QMC on the sphere (e.g., mapped Sobol/Halton sequences) reduces directional Monte Carlo variance from $\mathcal{O}(N^{-1/2})$ to near-$\mathcal{O}(N^{-1})$ for smooth radial integrals, though standard QMC theory warns that worst-case discrepancy degrades with dimension unless effective dimension is controlled by local whitening.

### 1.5 PSIS, Multiple Importance Sampling & High-Dimensional Typical-Set Geometry
- **Betancourt (2017) (`betancourt2017conceptual`)** & **Vershynin (2018) (`vershynin2018high`)**: Formalize high-dimensional concentration of measure: posterior mass concentrates in a thin shell (**typical set**) away from the mode, where the volume element $r^{D-1} dr$ balances the decaying density $\pi(x)$. This directly motivates radial-shell parameterizations around local centers rather than mode-centric Laplace approximations.
- **Vehtari, Simpson, Gelman, Yao, & Gabry (2024) (`vehtari2024pareto`)**: *Pareto Smoothed Importance Sampling (PSIS)* fits a generalized Pareto distribution to the upper tail of importance ratios and introduces the **Pareto $\hat{k}$ diagnostic**. Empirically and theoretically, $\hat{k} \le 0.5$ indicates finite variance, $\hat{k} \in (0.5, 0.7]$ indicates acceptable finite-sample convergence, and $\hat{k} > 0.7$ flags unreliable importance weights—providing an automatic, principled audit of every chart and of the global atlas.
- **Veach & Guibas (1995) (`veach1995optimally`)**, **Owen & Zhou (2000) (`owen2000safe`)**, & **Elvira, Martino, Luengo, & Bugallo (2019) (`elvira2019generalized`)**: Establish **Multiple Importance Sampling (MIS)** and the **balance heuristic**, proving that mixture-denominator MIS weighting achieves near-optimal variance across heterogeneous proposals (bounded relative to the best single proposal, unlike naive unweighted averages).
- **Bugallo et al. (2017) (`bugallo2017adaptive`)**: Surveys Adaptive Importance Sampling (AIS), highlighting the necessity of separating proposal adaptation from final importance weighting (or using valid MIS denominators) to avoid adaptive bias.
- **Zhang, Carpenter, Gelman, & Vehtari (2022) (`zhang2022pathfinder`)**: *Pathfinder* and **Multi-Path Pathfinder**, the primary variational baseline, which runs $M$ parallel L-BFGS paths and combines them via uniform $1/M$ importance resampling.

---

## 2. Top 5 Likely NeurIPS / ICML / JMLR Reviewer Objections & Pre-emptions

### Objection 1: "Why is sheaf-glued atlas weighting better than Multi-Path Pathfinder's simple $1/M$ importance resampling?"
- **The Critique**: Multi-Path Pathfinder (`zhang2022pathfinder`) already combines multiple local Gaussian approximations via $1/M$ resampling. Why introduce Čech-nerve sheaf synchronization?
- **Pre-emption**:
  1. **Theoretical**: Uniform $1/M$ weighting in Multi-Path Pathfinder ignores *overlap* between paths: if $k$ out of $M$ paths collapse to the same mode while 1 path finds a distinct mode of equal mass, $1/M$ overweights the redundant cluster unless corrected by the full mixture denominator. By MIS theory (`veach1995optimally`; `owen2000safe`; `elvira2019generalized`), the balance heuristic $w(x) = \pi(x) / \sum_{i=1}^M \alpha_i q_i(x)$ is provably near-optimal in variance.
  2. **Algorithmic**: Computing optimal mixture weights $\alpha_i \propto Z_i$ requires consistent relative normalizing constants $\log Z_i$ across charts. Solving the sheaf Laplacian $L_{\mathcal{F}}$ on the Čech nerve (`hansen2019spectral`) reconciles pairwise overlap ratios $\log(Z_i / Z_j)$ into a globally consistent section $\ker L_{\mathcal{F}}$ *and* exposes inconsistent overlaps via the holonomy residual $\|\delta^0 s\|^2$ before Phase 2 sampling.
  3. **Empirical**: Include an ablation on a multimodal / imbalanced-basin target comparing $1/M$ resampling vs. balance-heuristic MIS with sheaf-reconciled $\alpha_i$, reporting ESS and $\hat{k}$.

### Objection 2: "Uniform (or QMC) rays on $S^{D-1}$ will exponentially miss thin curved ridges in $D \ge 50$."
- **The Critique**: In $D=50$, a thin curved ridge (e.g., Rosenbrock or Neal's funnel) subtends an exponentially small solid angle on $S^{D-1}$ (`betancourt2017conceptual`; `vershynin2018high`), so directional rays from a single center will have $\hat{k} \gg 0.7$.
- **Pre-emption**:
  1. **Clarify the geometry**: We do *not* shoot unpreconditioned uniform rays from a single origin. Each chart $i$ uses a **local whitened / ACG directional proposal** (`tyler1987statistical`) aligned with the local Hessian/scatter $\Sigma_i$, and the **multi-chart atlas** covers curved ridges piecewise (so each chart only needs to be locally star-shaped within its trust region, not globally).
  2. **Honest scope & diagnostic**: Explicitly acknowledge that strongly non-star-shaped or globally twisted ridges in high $D$ remain hard for any single-chart radial method; show that (a) multi-chart covering + ACG whitening keeps $\hat{k} < 0.7$ where single-chart fails, and (b) when $D$ or curvature outstrips the chart budget, **PSIS $\hat{k}$ (`vehtari2024pareto`) and sheaf holonomy fail loudly** rather than silently returning biased estimates.

### Objection 3: "Two-phase Plan/Execute introduces adaptive bias if Phase 1 samples are reused or proposal parameters depend on the data."
- **The Critique**: Fitting SAS/Student-$t$ parameters, ACG scatter, and sheaf weights in Phase 1 and then using them for importance sampling in Phase 2 violates standard IS independence (`bugallo2017adaptive`).
- **Pre-emption**:
  1. **Strict sample-splitting**: Phase 1 ("Plan") constructs and freezes the atlas $\{q_i, \alpha_i\}_{i=1}^M$. Phase 2 ("Execute") draws *fresh, independent* QMC/MC samples from the frozen mixture $\sum_i \alpha_i q_i$ and never reuses Phase 1 evaluations in the Phase 2 estimator. Conditional on Phase 1, the Phase 2 unnormalized IS estimator $\hat{Z}$ is **strictly unbiased**, and the self-normalized estimator is consistent (`owen2000safe`).
  2. **Budget accounting**: Report total target evaluations as `Phase 1 + Phase 2` in all wall-clock and NFE comparisons against Pathfinder and HMC so Phase 1 is never hidden.

### Objection 4: "Is 1D Taylor-mode AD (`jet`) actually cheaper than HMC/L-BFGS, and what happens outside the Taylor radius of convergence?"
- **The Critique**: Computing $K$-th order jets per ray could be expensive or diverge on non-analytic / steep targets (e.g., funnels, boundaries).
- **Pre-emption**:
  1. **Complexity**: Along a 1D ray, Taylor-mode AD scales linearly/quadratically in $K$ ($\approx 4$–$6$ for SAS) and avoids $\mathcal{O}(D^2)$ Hessian assembly (`griewank2008evaluating`; `bettencourt2019taylor`; `yachmenev2025vibrojet`).
  2. **Exactness**: The Taylor jet is used *only* to fit the radial proposal $q(u \mid v)$ in log-radius $u$. Phase 2 importance weights evaluate the **exact** target $\log \pi(x)$, so Taylor truncation error or finite radius of convergence *never* introduces asymptotic bias—it only degrades proposal quality, which is immediately quantified by PSIS $\hat{k}$ (`vehtari2024pareto`).

### Objection 5: "Is the cellular sheaf machinery (`Hansen & Ghrist 2019`) necessary, or just relabeled weighted least squares on a graph?"
- **The Critique**: Reconciling scalar log-normalizing constants $\log Z_i$ across overlapping charts is just a scalar graph Laplacian problem; invoking "sheaves" and "Čech nerves" may look like mathematical over-engineering.
- **Pre-emption**:
  1. **Two concrete payoffs**: First, when charts carry **local frame / covariance transitions** (not just scalar $\log Z_i$, but local coordinate transformations $g_{ij}$ on overlaps $U_i \cap U_j$), the operator is genuinely a **connection/sheaf Laplacian** (`hansen2019spectral`; `bandeira2013cheeger`), not a scalar graph Laplacian. Second, even in the scalar/abelian case, the cohomological framing gives a principled **holonomy / cycle-consistency diagnostic** ($\|\delta^0 s\|^2$ around triangles in the Čech nerve) that distinguishes *noisy overlap* from *topological/geometric inconsistency* (e.g., a chart bridge crossing a barrier or missing a mode).
  2. **Ablation**: Show empirically that the sheaf holonomy residual correlates strongly with global $\hat{k}$ and KL/TV error, catching poorly glued atlases without needing ground-truth samples.

---

## 3. Verified Citation Summary

| Citekey | Authors & Year | Venue / Identifier | Role in Paper 1 |
| :--- | :--- | :--- | :--- |
| `griewank2008evaluating` | Griewank & Walther (2008) | SIAM Book (2nd ed.) | Taylor arithmetic foundations (Ch. 13) |
| `bettencourt2019taylor` | Bettencourt et al. (2019) | NeurIPS PTML Workshop | `jax.experimental.jet` Taylor-mode AD |
| `yachmenev2025vibrojet` | Yachmenev et al. (2025) | *J. Chem. Phys.* 163(7), 072501 | Modern JAX Taylor-mode AD (`vibrojet`) |
| `bilodeau2024stochastic` | Bilodeau et al. (2024) | *JASA* 119(545), 690–700 | Adaptive quadrature convergence in Bayes |
| `jones2009sinh` | Jones & Pewsey (2009) | *Biometrika* 96(4), 761–780 | Sinh-arcsinh (SAS) radial family |
| `hansen2019spectral` | Hansen & Ghrist (2019) | *J. Appl. Comput. Topol.* 3, 315–358 | Spectral sheaf theory & sheaf Laplacian |
| `curry2014sheaves` | Curry (2014) | PhD Thesis / `arXiv:1303.3255` | Cellular sheaves & Čech nerve formalism |
| `singer2011angular` | Singer (2011) | *ACHA* 30(1), 20–36 | Spectral synchronization on graphs |
| `bandeira2013cheeger` | Bandeira et al. (2013) | *SIMAX* 34(4), 1611–1630 | Connection Laplacian Cheeger inequality |
| `tyler1987statistical` | Tyler (1987) | *Biometrika* 74(3), 579–589 | Angular Central Gaussian (ACG) on $S^{D-1}$ |
| `brauchart2015distributing` | Brauchart & Grabner (2015) | *J. Complexity* 31(3), 293–326 | Spherical designs & point distributions |
| `dick2013high` | Dick, Kuo, & Sloan (2013) | *Acta Numerica* 22, 133–288 | High-dimensional QMC integration |
| `vehtari2024pareto` | Vehtari et al. (2024) | *JMLR* 25(72), 1–58 | PSIS & Pareto $\hat{k}$ diagnostic |
| `betancourt2017conceptual` | Betancourt (2017) | `arXiv:1701.02434` | Typical set & high-D posterior geometry |
| `vershynin2018high` | Vershynin (2018) | Cambridge Univ. Press | Concentration of measure / thin shells |
| `zhang2022pathfinder` | Zhang et al. (2022) | *JMLR* 23(306), 1–49 | Pathfinder & Multi-Path $1/M$ baseline |
| `veach1995optimally` | Veach & Guibas (1995) | SIGGRAPH '95 | MIS & balance heuristic |
| `owen2000safe` | Owen & Zhou (2000) | *JASA* 95(449), 135–143 | Safe & effective importance sampling |
| `elvira2019generalized` | Elvira et al. (2019) | *Stat. Sci.* 34(1), 129–155 | Generalized MIS variance analysis |
| `bugallo2017adaptive` | Bugallo et al. (2017) | *IEEE SPM* 34(4), 60–79 | Adaptive IS & sample-splitting |
