# Mathematical Foundations & Reviewer Pre-emption
**Paper 6:** *FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes (Sheaf Model Selection)* (Harlequin #110)  
**Scope:** Graph Laplacian / Dimension-Lifting Theory, Experimental Design, & Reviewer Pre-emption

---

## 1. Mathematical Foundations & Key References

### 1.1 Product-Space & Dimension-Lifted Bayesian Model Selection
Comparing $K$ competing Bayesian models $\{M_1, \dots, M_K\}$ with parameter vectors $\theta_i \in \Theta_i \subseteq \mathbb{R}^{d_i}$ requires estimating pairwise log-Bayes factors $\Delta_{ij} = \log(Z_i / Z_j)$, where $Z_i = \int_{\Theta_i} p(y \mid \theta_i, M_i) p(\theta_i \mid M_i)\,d\theta_i$. Four foundational works govern how dimension mismatches across models are resolved:

* **Reversible Jump MCMC (RJMCMC)** — **Green (1995)** introduces trans-dimensional Metropolis–Hastings moves between $\Theta_i$ and $\Theta_j$ via dimension-matching bijections $(\theta_i, u_i) \leftrightarrow (\theta_j, u_j)$ with Jacobian determinant $|\partial(\theta_j, u_j)/\partial(\theta_i, u_i)|$. While exact, designing high-acceptance bijections globally across $K$ models is brittle.
* **Product-Space MCMC & Pseudo-Priors** — **Carlin & Chib (1995)** embed all models into a single fixed-dimensional product space $\Theta = \prod_{k=1}^K \Theta_k$ by introducing *pseudo-priors* $p(\theta_k \mid M_i)$ ($k \neq i$) that do not affect the marginal posterior $p(M_i \mid y)$ but control mixing when switching models.
* **Composite Model Space Unification** — **Godsill (2001)** proves that RJMCMC and Carlin–Chib product-space sampling are special cases of a composite parameter space $\Theta_{\mathrm{comp}}$ where shared parameters $\theta_{\mathrm{shared}}$ are retained across models and private blocks $\theta_i^{\mathrm{priv}}$ are marginalized or lifted via pseudo-priors.
* **Gibbs RJMCMC via Auxiliary Variables** — **Barker & Link (2013)** show that RJMCMC can be recast as a Gibbs sampler over a fixed-dimensional "palate" of parameters using conditional pseudo-priors, allowing independent single-model MCMC outputs to be recycled into pairwise model transitions.
* **Normalizing Constant Estimation** — **Gelman & Meng (1998)** formalize importance, bridge, and path sampling for estimating $Z_i / Z_j$, establishing that intermediate bridging distributions dramatically reduce Monte Carlo variance when direct overlap between posteriors is small.

**Role in Paper 6:** Instead of lifting all $K$ models into one massive $\prod_{k=1}^K \Theta_k$ product space (which scales poorly in dimension and pseudo-prior tuning), Paper 6 lifts *only along edges* $e = (i, j) \in E$ into pairwise Godsill/Carlin–Chib spaces $\Theta_{ij} = \Theta_{\mathrm{shared}(i,j)} \times \Theta_i^{\mathrm{priv}} \times \Theta_j^{\mathrm{priv}}$, then synchronizes the resulting pairwise log-Bayes factors $\hat{\Delta}_{ij}$ globally on the model graph $G = (V, E)$.

---

### 1.2 Weighted Graph Laplacians, Effective Resistance, & GLS Diagnostics
Given a directed model graph $G = (V, E)$ with $|V| = K$ models, incidence matrix $B \in \mathbb{R}^{|E| \times K}$, edge estimates $\hat{\Delta} \in \mathbb{R}^{|E|}$, and inverse-variance weights $W = \mathrm{diag}(w_e)$ ($w_e = \hat{\sigma}_e^{-2}$):

* **GLS Potential Synchronization & Effective Resistance** — **Spielman & Srivastava (2011)** establish the spectral equivalence between weighted graph Laplacians $L_w = B^\top W B$ and electrical resistor networks. The Generalized Least Squares (GLS) estimator of log-evidences $\hat{f} = (\log \hat{Z}_1, \dots, \log \hat{Z}_K)^\top$ (anchored up to an additive constant) is $\hat{f} = L_w^+ B^\top W \hat{\Delta}$ with posterior/estimation covariance $\mathrm{Cov}(\hat{f}) = L_w^+$. The **effective resistance** between nodes $i$ and $j$ is $R_{\mathrm{eff}}(e) = b_e^\top L_w^+ b_e$, and the **edge leverage score** is $h_e = w_e R_{\mathrm{eff}}(e) \in [0, 1]$.
* **Leave-One-Edge-Out (LOEO) & Sherman–Morrison Diagnostics** — **Cook (1977)** and **Belsley, Kuh, & Welsch (1980)** derive exact rank-1 deletion formulas for linear regression diagnostics (hat-matrix leverage $h_e$, studentized residuals, and Cook's distance $D_e$). Applying the Sherman–Morrison identity to $L_w - w_e b_e b_e^\top$ yields exact, closed-form LOEO discrepancies without re-solving the linear system:
  $$\hat{\Delta}_e^{(-e)} - \hat{\Delta}_e = \frac{-r_e}{1 - h_e}, \qquad \mathrm{Var}\!\left(\hat{\Delta}_e^{(-e)} - \hat{\Delta}_e\right) = \frac{1}{w_e(1 - h_e)},$$
  where $r_e = \hat{\Delta}_e - (b_e^\top \hat{f})$ is the GLS cycle-closure residual. Notice that $h_e = 1$ (e.g., on a bridge edge) makes $1 - h_e = 0$, rendering LOEO auditing impossible.

---

### 1.3 Cycle Space, Combinatorial Hodge Theory, & Cellular Sheaves
* **Combinatorial Hodge Decomposition** — **Jiang, Lim, Yao, & Ye (2011)** (HodgeRank) decompose any edge flow $\hat{\Delta} \in C^1(G; \mathbb{R})$ orthogonally with respect to $W$ into:
  $$\hat{\Delta} = \underbrace{B f}_{\text{gradient (exact)}} + \underbrace{B_2^\top \Phi}_{\text{curl / cycle holonomy}} + \underbrace{h_{\mathrm{harm}}}_{\text{harmonic}},$$
  where $\mathrm{im}(B)$ is the space of globally consistent log-evidence differences and $\ker(B^\top W)$ is the **cycle space** (first homology $H_1(G)$). Because true log-Bayes factors $\Delta_{ij} = \log Z_i - \log Z_j$ must be exact 1-coboundaries ($\Delta \in \mathrm{im}(B)$), any non-zero projection onto the cycle space (non-zero **cycle holonomy** $\oint_c \hat{\Delta} \neq 0$) is a direct certificate of Monte Carlo bias, pseudo-prior collapse, or convergence failure.
* **Cellular Sheaves over Model Graphs** — **Hansen & Ghrist (2019)** generalize graph Laplacians to *cellular sheaves* $\mathcal{F}$, attaching distinct vector spaces (stalks) $\mathcal{F}(v)$ to vertices and $\mathcal{F}(e)$ to edges with linear restriction maps $\mathcal{F}_{v \trianglelefteq e}: \mathcal{F}(v) \to \mathcal{F}(e)$. In multi-model Bayes, vertex stalks correspond to model parameter spaces $\Theta_i$ (of varying dimensions $d_i$), while edge stalks correspond to shared/projected parameter subspaces $\Theta_{\mathrm{shared}(i,j)}$ (or predictive distributions) along which pairwise bridges are constructed.

---

### 1.4 Optimal Experimental Design, 2-Edge-Connectivity, & Overlap Distances
* **Optimal Measurement Networks (DiffNet / FEP)** — **Bennett (1976)** (BAR), **Shirts & Chodera (2008)** (MBAR), and **Wang et al. (2015)** (FEP+) established pairwise relative free-energy networks with cycle-closure error checking in computational chemistry. **Xu (2019)** (*DiffNet*) formulated optimal sampling allocation over such networks using A-, D-, and E-optimality on $L_w^+$.
* **Convex Graph Design & OED** — **Pukelsheim (1993)** provides the general convex theory of A-, D-, and E-optimal experimental design, while **Ghosh & Boyd (2006)** solve edge-weight / topology selection to maximize algebraic connectivity $\lambda_2(L_w)$ and minimize $\mathrm{tr}(L_w^+)$.
* **2-Edge-Connected Spanning Subgraphs (2-ECSS)** — **Khuller & Vishkin (1994)** study minimum-weight 2-edge-connected spanning subgraphs. In Paper 6, 2-edge-connectivity is the *minimal topological requirement* for self-auditing: a tree ($b_1 = 0$) has $h_e = 1$ on every edge and zero cycle redundancy, whereas a 2-ECSS guarantees $b_1 \ge 1$ and $h_e < 1$ for every edge $e \in E$, ensuring every edge participates in at least one cycle and has a finite LOEO diagnostic.
* **Bhattacharyya Overlap & Edge Weighting** — **Bhattacharyya (1943)** defines the Bhattacharyya coefficient $\rho(p, q) = \int \sqrt{p(\theta)q(\theta)}\,d\theta \in [0, 1]$ and distance $D_B = -\log \rho$. Since pairwise bridge/pseudo-prior variance scales inversely with posterior overlap, $D_B$ (estimated from cheap single-model pilot runs) provides an *a priori* edge-cost proxy for designing sparse, well-conditioned 2-ECSS topologies.

---

## 2. Top 5 Likely Reviewer Objections & Concrete Pre-emptions

### Objection 1: *"Isn't this just DiffNet / FEP cycle closure (Xu 2019; Wang et al. 2015) applied to Bayesian model selection?"*
* **Why NeurIPS / ICML / Bayesian Analysis reviewers will raise it:** The GLS estimator $\hat{f} = L_w^+ B^\top W \hat{\Delta}$, cycle-closure residuals, and A/D-optimal design look algebraically identical to FEP+ and DiffNet.
* **Concrete Pre-emption:**
  1. **Dimension-lifted / heterogeneous stalks vs. single-Hamiltonian states:** In FEP/DiffNet, all nodes represent thermodynamic states in the *same* molecular configuration space (or alchemical $\lambda$-coordinates), and overlap depends solely on physical phase-space overlap. In multi-model Bayes, nodes are *structurally distinct statistical models* with different parameterizations and dimensions $\Theta_i \subseteq \mathbb{R}^{d_i}$. Constructing an edge requires dimension-lifting via Carlin–Chib / Godsill pseudo-priors or sheaf projections onto shared parameter blocks.
  2. **Non-local pseudo-prior failure modes:** In FEP, poor overlap is symmetric/local to the alchemical path; in Bayesian model graphs, misspecifying a pseudo-prior on $\theta_j^{\mathrm{priv}}$ can cause *asymmetric* trapping of the Markov chain in model $M_i$, producing severe bias with deceptively small within-chain variance—making cycle-closure auditing *even more critical* than in FEP.
  3. **Explicit attribution:** Explicitly credit Bennett (1976), Shirts & Chodera (2008), Wang et al. (2015), and Xu (2019) in Section 2 as the methodological inspiration, and state clearly that Paper 6's contribution is lifting this paradigm from fixed-dimension physical states to dimension-mismatched Bayesian model spaces with sheaf-structured edges and LOEO holonomy diagnostics.

---

### Objection 2: *"Edges $(i, j)$ and $(i, k)$ share node $i$ (and the same dataset $y$). Doesn't ignoring off-diagonal edge-edge covariance invalidate GLS and $L_w^+$?"*
* **Why reviewers will raise it:** Standard weighted Laplacian GLS assumes $\mathrm{Cov}(\hat{\Delta}) = W^{-1}$ is diagonal. If samples from model $i$ are reused across multiple incident edges (e.g., Barker–Link recycling or MBAR), $\mathrm{Cov}(\hat{\Delta}_{ij}, \hat{\Delta}_{ik}) \neq 0$.
* **Concrete Pre-emption:**
  1. **Distinguish Monte Carlo variance from data-sampling variance:** Conditioned on the observed dataset $y$, the true log-marginal likelihoods $\log p(y \mid M_i)$ are deterministic constants. The randomness in $\hat{\Delta}_{ij}$ is *purely Monte Carlo error*.
  2. **Independent pairwise chains $\implies$ exact diagonality:** When each edge $e = (i, j)$ is estimated by an independent pairwise Carlin–Chib / bridge-sampling run, Monte Carlo errors across distinct edges are strictly independent, so $\Sigma = W^{-1}$ is **exact** (diagonal).
  3. **Correlated general case:** When node samples *are* shared across incident edges (e.g., Barker–Link recycling), explicitly note that the diagonal $W$ generalizes to the full precision matrix $\Sigma^{-1}$ via $\hat{f} = (B^\top \Sigma^{-1} B)^+ B^\top \Sigma^{-1} \hat{\Delta}$ (analogous to MBAR, Shirts & Chodera 2008), with block Sherman–Morrison updates for LOEO diagnostics. Include a brief ablation or remark comparing independent-edge diagonal GLS against correlated-edge GLS.

---

### Objection 3: *"Holonomy-triggered adaptive refinement (re-running or downweighting edges with large cycle residuals) introduces selection bias / post-selection inference distortion."*
* **Why reviewers will raise it:** Inspecting cycle residuals $r_c$ and selectively re-running, pruning, or downweighting discrepant edges conditions the final estimator on the observed noise—a classic selective-inference pitfall (Taylor & Tibshirani 2015).
* **Concrete Pre-emption:**
  1. **Two-stage replace-don't-cherry-pick protocol:** When an edge $e$ is flagged in Stage 1 by LOEO Cook's distance or cycle holonomy, **discard** the flagged Stage 1 estimate $\hat{\Delta}_e^{(1)}$ entirely and replace it with an *independent* fresh Stage 2 run (e.g., with improved pseudo-prior calibration or longer chain), rather than keeping the Stage 1 value when it happens to look good or taking the minimum-residual run.
  2. **Zero-signal null space:** Unlike regression on noisy data $y$ where model selection can overfit true signal, the cycle space $\ker(B^\top W)$ contains **zero true signal** because exact log-Bayes factors satisfy $\Delta_{\mathrm{true}} \in \mathrm{im}(B)$ and thus have *identically zero* projection onto the cycle space. Flagging large cycle projections therefore targets pure Monte Carlo error or bias, not true model differences.
  3. **Transparency & pre-specified stopping:** Report both the unrefined Stage 1 GLS estimates (with $\chi^2$ cycle-consistency $p$-value) and the post-refinement Stage 2 estimates, with a fixed maximum refinement budget.

---

### Objection 4: *"Pseudo-prior misspecification in high-dimensional private blocks $\theta_j^{\mathrm{priv}}$ causes catastrophic variance or stuck chains. How does the graph fix a broken edge?"*
* **Why reviewers will raise it:** Carlin & Chib (1995) and Barker & Link (2013) are famously fragile when $\dim(\theta_j^{\mathrm{priv}})$ is moderate-to-high: if $p(\theta_j^{\mathrm{priv}} \mid M_i)$ does not closely match the posterior $p(\theta_j^{\mathrm{priv}} \mid y, M_j)$, acceptance rates collapse and $\hat{\sigma}_{ij}^2$ is severely underestimated.
* **Concrete Pre-emption:**
  1. **Pairwise local calibration vs. global product space:** Global Carlin–Chib requires tuning $K(K-1)$ pseudo-priors simultaneously. Edge-wise lifting only requires calibrating a *single* pair $(i, j)$ at a time using cheap single-model pilot posteriors (Laplace, VI, or pilot MCMC moments), as in Barker & Link (2013).
  2. **Bhattacharyya-guided bridging topologies:** Do not force direct edges between models with large dimension gaps or low posterior overlap. Use pilot Bhattacharyya distances $D_B$ (Bhattacharyya 1943) to route comparisons through intermediate bridging models (analogous to path sampling, Gelman & Meng 1998), keeping every edge in a high-overlap regime.
  3. **Automatic detection of silent collapse:** Even if a single edge suffers pseudo-prior collapse and reports an artificially low within-chain variance, its bias creates non-zero holonomy on *every* cycle containing that edge, which LOEO Cook's distance ($D_e$) immediately isolates.

---

### Objection 5: *"Why build a pairwise graph at all instead of computing $\log Z_i$ independently per model (e.g., via Nested Sampling or SMC)? And does this work for non-nested models?"*
* **Why reviewers will raise it:** Independent marginal likelihood estimation takes $O(K)$ runs with no pseudo-priors and naturally handles non-nested models. Reviewers will ask when $O(|E|)$ pairwise edges actually beat $O(K)$ independent $\log Z_i$ estimates.
* **Concrete Pre-emption:**
  1. **Variance cancellation on shared structure:** When competing models share high-dimensional common structure (e.g., hierarchical random effects, GP hyperparameters, or shared likelihood nuisance parameters), independent $\log Z_i$ estimators pay the full normalizing-constant variance of the shared block $K$ times. Pairwise lifting cancels the shared block's normalizing constant (just as relative FEP cancels bulk solvation energy), yielding orders-of-magnitude lower variance on $\log(Z_i / Z_j)$.
  2. **Non-nested models via Godsill (2001) & sheaf stalks:** Non-nested models $M_i, M_j$ do *not* require nested parameterizations. In Godsill's composite space, $\theta_{\mathrm{shared}(i,j)}$ can be any shared interpretable subset—or even empty ($\theta_{\mathrm{shared}} = \emptyset$), in which case the edge reduces to a pure Carlin–Chib / bridge comparison coupled only through the data $y$.
  3. **Self-auditing certificate:** Independent $\widehat{\log Z}_i$ runs provide *no* cross-check against silent non-convergence. A 2-edge-connected model graph (Khuller & Vishkin 1994) provides a global $\chi^2$ cycle-consistency test and per-edge LOEO diagnostics, turning model comparison from a blind point estimate into an auditable network.
