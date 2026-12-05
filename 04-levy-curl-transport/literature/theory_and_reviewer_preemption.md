# Mathematical Foundations & Reviewer Pre-emption
**Paper 4:** *Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges* (Harlequin `#98` + `#86` + `#56`, optionally `#80`)

---

## 1. Mathematical Foundations & Verified References

All citations below are verified against primary bibliographic records and collected in [`theory_and_reviewer_preemption.bib`](./theory_and_reviewer_preemption.bib).

### 1.1 Subordinated $\alpha$-Stable Lévy Bridges & CMS Simulation (`#98`)
* **Chambers, Mallows, & Stuck (1976)** (`chambers1976method`): Introduced the exact, closed-form nonlinear transformation of a uniform $V \sim \mathrm{Unif}(-\pi/2, \pi/2)$ and an independent unit exponential $W \sim \mathrm{Exp}(1)$ to sample arbitrary $\alpha$-stable random variables without numerical CDF inversion.
* **Weron (1996)** (`weron1996chambers`): Provided the formal equality-in-law proof for the Chambers–Mallows–Stuck (CMS) algorithm and resolved the $\alpha=1$ boundary case.
* **Samorodnitsky & Taqqu (1994)** (`samorodnitsky1994stable`) & **Sato (1999)** (`sato1999levy`): Standard references for $\alpha$-stable processes, Lévy–Khinchine representations, and **normal-scale subordination**. Specifically, an isotropic (elliptical) $\alpha$-stable Lévy increment $\Delta L_k \sim \mathrm{S}\alpha\mathrm{S}(\sigma \Delta t^{1/\alpha})$ for $\alpha \in (0, 2)$ admits the exact hierarchical representation:
  $$\Delta L_k \stackrel{d}{=} \sqrt{\tau_k} \, \epsilon_k, \qquad \epsilon_k \sim \mathcal{N}(0, \Delta t \, I_d),$$
  where $\tau_k$ is an independent positive $(\alpha/2)$-stable subordinator increment sampled via CMS. Crucially, **conditioned on $\tau_{1:K}$**, the forward/reverse bridge transitions remain **Gaussian**, preserving closed-form conditional transition densities and Girsanov/Radon–Nikodym path-space likelihood ratios.
* **Generative Lévy Diffusion Baselines:**
  * **Yoon et al. (NeurIPS 2023)** (`yoon2023score`): *Lévy-Itô Model (LIM)*—continuous-time score-based generative model using isotropic $\alpha$-stable Lévy SDEs and fractional score matching.
  * **Shariatian, Simsekli, & Durmus (ICLR 2025)** (`shariatian2025heavy`): *Denoising Lévy Probabilistic Models (DLPM)*—discrete-time DDPM generalization using $\alpha$-stable noise for heavy-tailed and imbalanced data.

### 1.2 Non-Reversible / Curl-Augmented Diffusions & Divergence-Free Gauges (`#86`)
* **Hwang, Hwang-Ma, & Sheu (1993, 2005)** (`hwang1993accelerating`, `hwang2005accelerating`): Proved that adding a divergence-free, measure-preserving drift to an overdamped Langevin diffusion strictly accelerates convergence to equilibrium (increasing the spectral gap) for both Gaussian and general diffusions.
* **Lelièvre, Nier, & Pavliotis (2013)** (`lelievre2013optimal`): Derived optimal non-reversible linear drifts maximizing the spectral gap of convergence to equilibrium while leaving the target invariant measure unchanged.
* **Rey-Bellet & Spiliopoulos (2015)** (`reybellet2015irreversible`): Used large deviation theory for empirical measures to prove that adding an irreversible (antisymmetric/curl) drift preserving the target Gibbs measure strictly increases the large deviation rate function and reduces asymptotic variance of ergodic averages.
* **Duncan, Lelièvre, & Pavliotis (2016)** (`duncan2016variance`): Analyzed variance reduction as a function of non-reversibility via skew-symmetric/antisymmetric perturbations $J \nabla U$ or $\pi^{-1} \nabla \cdot (A \pi)$ ($A = -A^\top$).
* **Benamou & Brenier (2000)** (`benamou2000computational`) & **Albergo, Boffi, & Vanden-Eijnden (2023)** (`albergo2023stochastic`): In the continuity equation $\partial_t \rho_t + \nabla \cdot (\rho_t v_t) = 0$, adding any gauge field $u_t$ satisfying $\nabla \cdot (\rho_t u_t) = 0$ leaves the marginal density path $\rho_t$ invariant while altering the particle trajectories and path-space action/work.

### 1.3 Wasserstein-Fisher-Rao (WFR) Birth-Death Flows & Feynman-Kac SMC (`#56`)
* **Chizat, Peyré, Schmitzer, & Vialard (2018)** (`chizat2018unbalanced`, `chizat2018interpolating`): Established the dynamic and Kantorovich formulations of Unbalanced Optimal Transport (UOT) and the Wasserstein–Fisher–Rao (WFR) metric, coupling Wasserstein transport with Fisher–Rao mass creation/annihilation.
* **Lu, Lu, & Nolen (2019)** (`lu2019accelerating`) & **Lu, Slepčev, & Wang (2023)** (`lu2023birth`): Formulated Langevin sampling augmented with a nonlocal birth–death reaction term as a WFR gradient flow of the KL divergence, proving convergence rates **independent of energy barrier heights** between separated modes (overcoming metastability).
* **Rotskoff, Jelassi, Bruna, & Vanden-Eijnden (2019)** (`rotskoff2019global`) & **Domingo-Enrich & Pooladian (2023)** (`domingoenrich2023explicit`): Analyzed global convergence of particle birth–death dynamics and explicit KL expansions along Fisher–Rao gradient flows.
* **Del Moral (2004)** (`delmoral2004feynman`) & **Chopin & Papaspiliopoulos (2020)** (`chopin2020introduction`): Rigorous Feynman–Kac Sequential Monte Carlo (SMC) theory establishing that adaptive/partial resampling with unbiased offspring counts ($\mathbb{E}[N_k^{(i)} \mid \mathcal{F}_k] = N w_k^{(i)}$) yields **strictly unbiased finite-$N$ normalizing constant estimators** $\hat{Z}_N$.

### 1.4 Log-Variance Divergence, Zero-BPTT Path Control (`#80`), & Fluctuation Theorems
* **Richter, Boustati, Nüsken, Ruiz, & Akyildiz (NeurIPS 2020)** (`richter2020vargrad`): Introduced *VarGrad* and the log-variance loss $\mathrm{Var}_q(\log(p/q))$, showing its gradient matches the ELBO gradient with lower variance and no score-function blowup.
* **Nüsken & Richter (2021)** (`nusken2021solving`): Unified path-measure divergences for controlled diffusions and HJB PDEs, proving that the **log-variance divergence** $D_{\mathrm{LV}}(\mathbb{Q}^u \| \mathbb{P}) = \mathrm{Var}_{\mathbb{Q}^{\tilde{u}}}(\log \frac{d\mathbb{Q}^u}{d\mathbb{P}})$ allows **zero-BPTT** off-policy/detached-trajectory training without differentiating through the SDE discretization.
* **Vargas, Padhy, Blessing, & Nüsken (ICLR 2024)** (`vargas2024transport`): *Controlled Monte Carlo Diffusions (CMCD)*—connects optimal transport, variational inference, Schrödinger bridges, and Jarzynski–Crooks path weights for annealed Boltzmann sampling.
* **Jarzynski (1997)** (`jarzynski1997nonequilibrium`) & **Crooks (1999)** (`crooks1999entropy`): Nonequilibrium work relations ($\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$ and $P_F(W)/P_R(-W) = e^{\beta(W - \Delta F)}$) underpinning exact importance weights for finite-time annealed bridges.
* **Vehtari, Simpson, Gelman, Yao, & Gabry (JMLR 2024)** (`vehtari2024pareto`): *Pareto Smoothed Importance Sampling (PSIS)* and the Pareto $\hat{k}$ diagnostic for detecting and stabilizing heavy-tailed importance weight ratios.

---

## 2. Top 5 Likely ICML / ICLR / NeurIPS Reviewer Objections & Concrete Pre-emptions

### Objection 1: *"Too many moving parts / kitchen-sink architecture — ablate `#98` vs `#86` vs `#56` (and `#80`) cleanly."*
* **Why reviewers ask this:** Combining heavy-tailed noise (`#98`), curl gauges (`#86`), WFR birth–death (`#56`), and log-variance control (`#80`) risks looking like an ad-hoc stack of tricks unless each component's necessity and interaction are isolated.
* **Concrete Pre-emption:**
  1. **Orthogonal Generator Decomposition:** Frame the three core mechanisms as mathematically orthogonal operators in the Fokker–Planck–Kolmogorov / Feynman–Kac generator:
     * `#98` modifies the **diffusion/jump operator** (via subordinated $\alpha$-stable increments $\sqrt{\tau_k}\epsilon_k$) to enable long-range mode jumping.
     * `#86` modifies the **antisymmetric transport operator** (divergence-free / $\pi_t$-preserving curl gauge) to accelerate intra-mode mixing and reduce dissipated work without altering instantaneous equilibrium marginals.
     * `#56` modifies the **zeroth-order reaction operator** (WFR birth–death / partial resampling) to reallocate mass across modes at a rate independent of barrier height.
  2. **Factorial / Progressive Ablation at Matched Compute:** Include a clean ablation table with matched NFE and wall-clock budget:
     * `Base` (Gaussian annealed bridge)
     * `Base + #98` (Subordinated Lévy bridge)
     * `Base + #86` (Gaussian + Curl gauge)
     * `Base + #56` (Gaussian + WFR partial resampling)
     * `Base + #98 + #86` (Lévy-Curl without WFR)
     * `Full` (`#98 + #86 + #56`, plus `#80` log-variance vs. KL/ELBO).
  3. **Targeted Diagnostic Tasks:** Show *where* each piece is indispensable (e.g., `#98` alone fails when modes have vastly different volumes without `#56`; `#56` alone struggles to discover distant modes without `#98`; `#86` cuts $\log Z$ variance and improves ESS in anisotropic/curved valleys).

### Objection 2: *"What is the relationship to DLPM (Shariatian et al., ICLR 2025) and LIM (Yoon et al., NeurIPS 2023)?"*
* **Why reviewers ask this:** Both LIM and DLPM already use $\alpha$-stable Lévy processes in diffusion/generative models. Reviewers will ask whether Lévy-Curl Transport is merely a minor tweak of DLPM.
* **Concrete Pre-emption:**
  1. **Problem Class & Objective:** LIM and DLPM are *data-to-noise generative models* trained via fractional score matching or discrete denoising on empirical samples. Paper 4 solves *Boltzmann sampling and partition function ($\log Z$) estimation* given an unnormalized target energy $U(x)$ without target samples.
  2. **Conditional Gaussianity via Subordination vs. Fractional Calculus:** Unlike LIM (which requires fractional Laplacians and fractional score matching) and DLPM (which lacks an exact path-space Radon–Nikodym weight for an arbitrary energy $U(x)$), normal-scale subordination (`#98`) yields **exact Gaussian transitions conditioned on $\tau_{1:K}$**. This makes exact Jarzynski–Crooks path weights, Girsanov likelihoods, and zero-BPTT log-variance control (`#80`) immediately tractable.
  3. **Curl Gauge & WFR:** Neither LIM nor DLPM incorporates non-reversible curl gauges (`#86`) or WFR birth–death mass rebalancing (`#56`).

### Objection 3: *"Heavy-tail weight variance when the subordinator $\tau_k$ is huge ($\alpha < 2$ has infinite variance!)."*
* **Why reviewers ask this:** For $\alpha < 2$, $\mathbb{E}[\tau_k] = \infty$. A single extreme draw of $\tau_k$ can fling a particle into a high-energy region ($U(x) \gg 1$), causing catastrophic importance weight degeneracy or infinite second moments $\mathbb{E}[w^2] = \infty$.
* **Concrete Pre-emption:**
  1. **Conditional Path-Space Evaluation & Log-Variance Loss (`#80`):** Because the forward and backward kernels are evaluated *conditioned on the realized subordinator sequence $\tau_{1:K}$*, the Radon–Nikodym ratio only measures the discrepancy of the *controlled drift* relative to the reference Gaussian transition at scale $\tau_k$. Moreover, the log-variance loss (Nüsken & Richter, 2021) optimizes $\mathrm{Var}(\log \frac{d\mathbb{Q}}{d\mathbb{P}})$, which remains well-behaved even when the unlogged ratio has heavy tails.
  2. **Tempered / Capped Subordinator & Early WFR Pruning (`#56`):** Explicitly state and ablate whether $\tau_k$ is tempered/truncated ($\tau_k \wedge \tau_{\max}$ or exponentially tilted) to guarantee finite moments of the incremental weights, and show empirically that WFR partial resampling (`#56`) kills outlier particles with collapsed weights *at intermediate step $k$* before weight variance compounds over $K$ steps.
  3. **Empirical Tail Diagnostics:** Report **ESS** and **Pareto $\hat{k}$** (Vehtari et al., 2024) across $\alpha \in \{1.2, 1.5, 1.8, 2.0\}$ to demonstrate controlled weight tails in practice.

### Objection 4: *"Finite-$N$ unbiasedness of partial WFR cloning/killing (`#56`) and $\log Z$ estimation."*
* **Why reviewers ask this:** Mean-field WFR birth–death PDEs (Lu et al., 2019; 2023) hold as $N \to \infty$. At finite particle count $N$, ad-hoc cloning/killing can bias $\hat{Z}_N$.
* **Concrete Pre-emption:**
  1. **Feynman–Kac SMC Formulation:** Formulate partial WFR cloning/killing as a **Feynman–Kac Sequential Monte Carlo** step (Del Moral, 2004; Chopin & Papaspiliopoulos, 2020). If resampling (whether full systematic/multinomial or partial killing/cloning) is triggered adaptively using only $\mathcal{F}_k$-measurable weights and satisfies the unbiasedness condition $\mathbb{E}[N_k^{(i)} \mid \mathcal{F}_k] = N w_k^{(i)}$, then the particle estimate $\hat{Z}_N = \prod_{k=1}^K \left(\frac{1}{N}\sum_{i=1}^N G_k^{(i)}\right)$ is **strictly unbiased** ($\mathbb{E}[\hat{Z}_N] = Z$) for **every finite $N \ge 1$**.
  2. **Clear Distinction for $\log \hat{Z}_N$:** Explicitly note that while $\hat{Z}_N$ is unbiased, $\mathbb{E}[\log \hat{Z}_N] \le \log Z$ by Jensen's inequality with $O(1/N)$ bias, and verify empirically that $\log \hat{Z}_N$ converges cleanly as $N$ increases.

### Objection 5: *"Does the divergence-free curl gauge (`#86`) actually help in finite time, or is it a redundant network?"*
* **Why reviewers ask this:** A naive divergence-free field ($\nabla \cdot u = 0$) does not preserve a non-uniform density $\rho_t$ ($\nabla \cdot (\rho_t u) = u \cdot \nabla \rho_t \neq 0$), whereas a $\rho_t$-preserving curl field leaves the equilibrium marginal unchanged—leading reviewers to ask why it matters in a finite-time bridge.
* **Concrete Pre-emption:**
  1. **Exact Measure-Preserving Parameterization:** Parameterize the curl gauge via a skew-symmetric matrix field $A_\theta(x, t) = -A_\theta(x, t)^\top$ as $u_{\mathrm{curl}}(x, t) = A_\theta(x,t) \nabla \log \pi_t(x) + \nabla \cdot A_\theta(x,t)$ (or constant/block-skew $J \nabla \log \pi_t$ where $\nabla \cdot J = 0$), which satisfies $\nabla \cdot (\pi_t u_{\mathrm{curl}}) = 0$ **by construction** without Hutchinson trace estimators.
  2. **Finite-Time Bridge Benefit:** By Lelièvre et al. (2013), Rey-Bellet & Spiliopoulos (2015), and Duncan et al. (2016), breaking reversibility accelerates relaxation toward $\pi_t$ along level sets and reduces asymptotic variance. In a finite-time annealed bridge $\pi_t$, keeping particles closer to $\pi_t$ reduces lag and directly lowers **Jarzynski–Crooks dissipated work** ($\langle W \rangle - \Delta F$) and path-weight variance, which we verify via ESS and $\log Z$ RMSE ablations against `Base + #98` (without `#86`).
