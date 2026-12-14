# Theory, Foundations & Reviewer Preemption Notes (Paper 07)

Concise theoretical grounding and anticipated reviewer objections for *White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo* (`07-compiler-reparam-hmc`). Citation keys refer to `manuscript/references.bib` and `literature/theory_and_reviewer_preemption.bib`.

---

## 1. Theoretical Foundations

### 1.1 Centered vs. Non-Centered Parameterization & Crossover
- **Classical crossover**: Roberts & Sahu (`roberts1997updating`) and Papaspiliopoulos, Roberts & Sköld (`papaspiliopoulos2003noncentered`, `papaspiliopoulos2007general`) establish that centered parameterizations (CP) mix well when data precision dominates prior precision, whereas non-centered parameterizations (NCP) dominate when data are weak. Yu & Meng (`yu2011center`) formalize ancillarity–sufficiency interweaving (ASIS) to capture both regimes, and Papaspiliopoulos, Roberts & Zanella (`papaspiliopoulos2020scalable`) / Zanella & Roberts (`zanella2021multilevel`) extend this to crossed and multilevel structures.
- **HMC-specific geometry**: Betancourt & Girolami (`betancourt2015hamiltonian`) show how hierarchical funnels create order-of-magnitude curvature variation across the typical set, causing fixed-step-size leapfrog integrators to diverge in the neck or crawl in the tails.
- **Paper 07 connection (Theorem 2)**: Theorem 2 derives the closed-form partial non-centering exponent $\lambda_i^* = \alpha_i f_i$ (`eq:lambda_opt`) by setting $\partial \log \tilde{P}_{ii} / \partial u_k |_{u_k = c_k} = 0$, directly translating the data-vs-prior precision ratio $f_i = A_i e^{-2\alpha_i c_k} / (A_i e^{-2\alpha_i c_k} + B_i)$ into a coordinate-wise HMC curvature stationarity condition. Unlike `papaspiliopoulos2007general`, `eq:pnc` retains full location shift $c_{im} u_m$ even for partial scale $\lambda_i \in (0, \alpha_i)$.

### 1.2 Diffeomorphic Pushforward HMC Invariance & Symplectic Structure
- **Phase separation without diminishing adaptation**: Adaptive MCMC requires diminishing adaptation and containment (`roberts2007coupling`). By freezing $T = T_{\mathrm{nc}} \circ T_{\mathrm{flat}} \circ T_{\mathrm{aff}}$ at the end of Phase 1 (`Theorem 1`), Phase 2 runs standard Euclidean NUTS on the fixed pullback $\ell_z(z) = \ell(T(z)) + \log |\det DT(z)|$, so any $\pi_z$-invariant kernel induces $T_\# \pi_z = \pi$ with zero adaptive-MCMC bias.
- **Symplectic preservation**: In $z$-coordinates, the Störmer–Verlet (leapfrog) integrator remains symplectic and volume-preserving on the cotangent bundle $T^*\mathbb{R}^d$ (`hairer2006geometric`, `bourabee2018geometric`), preserving backward-error modified Hamiltonians without the $O(d^3)$ implicit midpoint solves of Riemannian HMC (`girolami2011riemann`, `brofos2021evaluating`).

### 1.3 Triangular / Knothe–Rosenblatt Transports & Ridge Flattening
- **Measure transport lineage**: Rosenblatt (`rosenblatt1952remarks`) and Knothe (`knothe1957contributions`) introduced triangular couplings; Bogachev, Kolesnikov & Medvedev (`bogachev2005triangular`) established existence/regularity of triangular measure maps; Marzouk et al. (`marzouk2016sampling`), Parno & Marzouk (`parno2018transport`), Spantini et al. (`spantini2018inference`), and Baptista et al. (`baptista2024representation`) formalized monotone triangular maps for Bayesian inference.
- **Paper 07 specialization (`Pass 2a`, `Proposition 1`)**: Rather than fitting general polynomial/spline triangular maps with $10^3$–$10^5$ variational gradients (`hoffman2019neutra`, `gabrie2022adaptive`), Pass 2a restricts $T_{\mathrm{flat}}$ to depth-1 quadratic shears $u_c = w_c + \hat{q}_{p(c)\to c} u_{p(c)}^2$, guaranteeing unit triangular Jacobian ($\log |\det DT_{\mathrm{flat}}| = 0$), $O(d)$ exact inversion, and degree $\le 2$ (avoiding $2^L$ blowup).

### 1.4 AD, Static Graph Analysis & Laplace Marginals in PPLs
- **Program tracing & higher-order AD**: Griewank & Walther (`griewank2008evaluating`) and Baydin et al. (`baydin2018automatic`) establish forward/reverse AD complexity; Bettencourt, Johnson & Duvenaud (`bettencourt2019taylor`) introduce Taylor-mode AD in JAX (`frostig2018compiling`). Paper 07 uses JAX expression-graph taint analysis (analogous to static dependency analysis in SlicStan `gorinova2019slicstan` and VIP `gorinova2020automatic`, but without generative-model annotations) plus nested directional AD for $T_{c,p,p}$ and $Q_{p,p,p,p}$, and Hutchinson Rademacher trace estimation (`hutchinson1989stochastic`) for $d > 64$.
- **Diagonal-block Laplace marginalization (`eq:marg`)**: Avoiding joint-MAP collapse ($\tau \to 0$) by maximizing a Laplace-marginalized objective mirrors Tierney & Kadane (`tierney1986accurate`) and INLA (`rue2009approximate`), solved via L-BFGS-B (`byrd1995limited`).
- **Extensions (Section 4)**: Exact elimination of conditionally Gaussian blocks (`obermeyer2019tensor`, `casella1996rao`) and gradient-based active subspace discovery (`zahm2020gradient`).

---

## 2. Anticipated Reviewer Objections & Preemptions

### Objection 1: "Diffeomorphisms preserve the stationary distribution (Theorem 1), but can local flattening break *geometric ergodicity* or hurt *global tail geometry*?"
- **Why it is valid**: Stationary invariance ($T_\# \pi_z = \pi$) does not imply geometric ergodicity (`roberts1996geometric`, `jarner2000geometric`). Livingstone et al. (`livingstone2019geometric`) and Durmus et al. (`durmus2020irreducibility`) prove that HMC geometric ergodicity depends critically on tail gradient growth ($\|\nabla \ell_z(z)\|$ must neither decay too slowly nor grow super-linearly in a way that destabilizes fixed-step leapfrog). Johnson & Geyer (`johnson2012variable`) show that nonlinear diffeomorphisms can either *create* or *destroy* geometric ergodicity depending on tail matching.
- **Concrete failure modes already observed in Paper 07**:
  1. **Mismatched tail links**: On the `softplus(v)` scale-link variant, the exponential map $e^{\lambda u_k}$ cannot match the linear positive tail, leaving 57 divergences and $\hat{R} = 1.024$ (`Section 3.2`).
  2. **Spurious ridge shears on scale parents**: Before the depth-1 safety gate, Pass 2a fit $q = -2.85$ from $\log \tau$ to the first school on centered Eight Schools, distorting global tails and causing 153 divergences (`Section 3.2`). Excluding Pass-1 scale parents and adding the $\rho_{\mathrm{multi}}$ acceptance gate reduced divergences to 2.
  3. **Mode-anchored whitening on heavy-tailed / multimodal targets**: Local Hessian whitening $T_{\mathrm{aff}}$ at a single mode $w^*$ fails when curvature varies globally or when joint MAP inflates modes (e.g., non-centered Eight Schools, where Pass 3's score gate $\rho_{\mathrm{aff}} = 0.549 > 0.40$ rightly rejects $T_{\mathrm{aff}}$).
- **Preemptive framing**: Explicitly cite `livingstone2019geometric`, `durmus2020irreducibility`, and `johnson2012variable` alongside Theorem 1 to distinguish *stationarity* (guaranteed by $C^2$ diffeomorphism) from *ergodicity and leapfrog stability* (empirical/tail-dependent, motivating Pass 2a's $\rho_{\mathrm{multi}}$ gate and Pass 3's $\rho_{\mathrm{aff}}$ gate).

### Objection 2: "Why rely on axis-aligned probes and local derivatives at $0$ / $u^*$ instead of global variational/transport maps or Riemannian HMC?"
- **Preemption**:
  - Variational/flow preconditioning (`hoffman2019neutra`, `parno2018transport`, `gabrie2022adaptive`) spends $10^3$–$10^5$ gradients before sampling; Paper 07's Phase 1 spends 117–1,957 gradient equivalents total (and 0 target gradients when Pass 1's graph check finds no scale ops).
  - Riemannian HMC (`girolami2011riemann`, `brofos2021evaluating`) incurs $O(d^3)$ per step; Paper 07's frozen $T$ incurs $O(d^2)$ deterministic cost.
  - Honest scope: Paper 07 explicitly concedes that dense orthogonal rotations hide axis-aligned scales (`Section 4`), cubic/depth-$\ge 2$ ridges lie outside the family (`Section 5`), and dense Hessians scale poorly for $d \gg 200$ (`seyboldt2026fisher`).

### Objection 3: "Pass 3's score residual $\rho_{\mathrm{aff}}$ (`eq:rho_aff`) only probes $\pm \mathbf{1}/\sqrt{d}$, which can be fooled by anisotropic non-Gaussianity; and short 600-draw chains don't prove asymptotic superiority."
- **Preemption**: Paper 07 already documents the exact counterexample $\ell(x) = -\|v\|^2/2 - 10^4(v_1 - v_2)^4$ where $\rho_{\mathrm{aff}} = 0$, and explicitly frames Pass 3 as an empirical heuristic gate rather than a sufficiency certificate. Similarly, break-even extrapolations (`Section 3.2`) acknowledge that dense NUTS overtakes at $\sim 5{,}400$ draws (Bodyfat) and $\sim 17{,}940$ draws (Linespots), and `betancourt2016diagnosing` / `gelman2020bayesian` motivate checking divergences alongside $\hat{R}$ (`vehtari2021rank`).

### Objection 4: "White-box graph inspection at $\theta = 0$ can miss stationary inputs or piecewise-smooth branches."
- **Preemption**: Paper 07 explicitly notes the stationary-input counterexample $-\exp((x_0 - 0.13)^2 + x_1) - \|x\|^2$ (`Section 2.1`) and piecewise-smooth clipping in Linespots (`Section 2`). Framing Pass 1 as a *sound-when-bijective* heuristic (Theorem 1 holds for *any* frozen $C^2$ diffeomorphism regardless of whether Pass 1's structural guess was complete) cleanly separates correctness from heuristic coverage.
