# Prior Art & Baselines — Lévy-Curl Transport (Paper 4)

> **Scope:** Verified literature baseline survey for *"Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges"* (Harlequin #98 + #86 + #56, optionally #80). Every citation below has been verified via web search and is accompanied by a valid entry in [`prior_art_baselines.bib`](prior_art_baselines.bib).

---

## 1. Exact Comparison Table vs. Direct Competitors

The table below compares **Lévy-Curl Transport (Ours)** against the six primary direct competitors across driving noise, problem setting, exactness/unbiasedness mechanism, non-reversible/curl dynamics, and mass transport/resampling.

| Method | Reference | Setting / Access | Driving Noise / Path | Exact Unbiasedness / Weights | Non-Reversible Curl Gauge | Resampling / Mass Transport |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CMCD** | Vargas et al. (ICLR 2024, `arXiv:2307.01050`) | Unnormalized target $\pi(x)$ | Brownian motion (Gaussian SDE, learned forward + backward control) | Continuous-time / path-space Girsanov–Jarzynski weights (discretization bias in finite $K$ unless corrected) | None | None (vanilla path-space VI / importance weighting) |
| **NETS** | Albergo & Vanden-Eijnden (ICML 2025, PMLR 267, `arXiv:2410.02711`) | Unnormalized target $\pi(x)$ | Brownian / Langevin SDE + learned drift (PINN-style / simulation-free loss) | Generalized Jarzynski importance weights (unbiasedness via trajectory reweighting) | None | Optional standard resampling / ESS tuning via diffusion coefficient |
| **SCLD** | Chen et al. (ICLR 2025, `arXiv:2412.07081`) | Unnormalized target $\pi(x)$ | Brownian / controlled Langevin diffusion | Path-space SMC + Girsanov/Jarzynski weights along annealed intermediates | None | Standard multinomial/systematic SMC resampling |
| **SLIPS** | Grenioux et al. (ICML 2024, PMLR 235, `arXiv:2402.10758`) | Unnormalized target $\pi(x)$ | Gaussian stochastic localization observation process | Approximate (MCMC-estimated denoiser; no exact path-space Jarzynski correction) | None | None |
| **DLPM** | Shariatian, Simsekli, Durmus (ICLR 2025, `arXiv:2407.18609`) | **Generative modeling** (i.i.d. data samples; no unnormalized $\pi$) | **$\alpha$-stable Lévy noise** via discrete-time DDPM / scale-mixture subordination | N/A (data-driven score matching; no importance weights or Jarzynski estimator) | None | None |
| **LLMC** | Behme & Lütke Schwienhorst (*Extremes* 2026, `arXiv:2507.10320`) | Unnormalized heavy-tailed target $\pi(x)$ | Compound Poisson / jump-driven Langevin SDE (MCMC) | Asymptotic convergence to invariant measure (unadjusted discretization bias; no finite-$K$ bridge weights) | None | None |
| **Lévy-Curl Transport (Ours)** | This work | Unnormalized target $\pi(x)$ (including heavy-tailed & multimodal) | **Subordinated $\alpha$-stable Lévy bridges** (Gaussian scale-mixture conditioning) | **Exact finite-$K$ discrete Girsanov–Jarzynski weights** for subordinated Lévy bridges | **Low-rank skew-symmetric curl gauges** (divergence-free drift) | **Strictly unbiased partial WFR birth–death cloning** |

---

## 2. Exact Novelty Boundaries

To maintain strict scholarly accuracy, Paper 4 **must** draw clear boundaries between established prior art and our novel contributions:

### What We Do NOT Claim as New
1. **$\alpha$-Stable Subordination / Scale-Mixture Noise in Diffusion:**
   We do **not** claim $\alpha$-stable subordination or Gaussian scale-mixture representations of Lévy noise as novel. **DLPM** (Shariatian, Simsekli, and Durmus, ICLR 2025) prominently established that replacing Gaussian noise with $\alpha$-stable Lévy noise via elementary discrete-time / scale-mixture representations yields heavy-tailed diffusion models with superior tail coverage and fewer backward steps. Earlier, **LIM** (Yoon et al., NeurIPS 2023) formulated continuous-time score-based generative models driven by isotropic $\alpha$-stable Lévy processes.
2. **Jump-Driven Langevin MCMC for Heavy-Tailed Targets:**
   We do **not** claim heavy-tailed jump-driven Langevin dynamics for sampling unnormalized targets as novel in itself; **LLMC** (Behme and Lütke Schwienhorst, *Extremes* 2026) proves exponential convergence of compound-Poisson-driven Langevin SDEs for heavy-tailed and multimodal targets.
3. **Path-Space Controlled Diffusions & Jarzynski Importance Weighting:**
   Using controlled diffusions with Girsanov/Jarzynski weights for unnormalized targets builds directly on **AIS** (Neal, 2001), **SMC samplers** (Del Moral, Doucet, and Jasra, 2006), **PIS** (Zhang and Chen, ICLR 2022), **DDS** (Vargas, Grathwohl, and Doucet, ICLR 2023), **CMCD** (Vargas et al., ICLR 2024), **SCLD** (Chen et al., ICLR 2025), and **NETS** (Albergo and Vanden-Eijnden, ICML 2025).
4. **Nonlocal Birth–Death / WFR Gradient Flows:**
   The mean-field Wasserstein–Fisher–Rao (WFR) birth–death PDE for accelerating multimodal Langevin sampling was introduced by Lu, Lu, and Nolen (2019).

### What Paper 4 Owns (Core Novelty)
1. **Exact Finite-$K$ Discrete Girsanov–Jarzynski Weights for Subordinated Lévy Bridges on Unnormalized Targets:**
   While DLPM applies $\alpha$-stable subordination to *data-driven generative modeling* (where $\pi$ is known only via samples) and CMCD/NETS/SCLD derive path-space weights only for *Gaussian/Brownian* diffusions, Paper 4 derives **exact finite-$K$ discrete-time Girsanov–Jarzynski Radon–Nikodym weights** conditioned on the subordinator path for **subordinated Lévy bridges** targeting **unnormalized densities $\pi(x)$**. This yields unbiased partition-function ($\log Z$) and expectation estimators even at coarse, finite step counts $K$.
2. **Low-Rank Skew-Symmetric Curl Gauges:**
   We introduce parameterized **low-rank skew-symmetric (divergence-free) curl gauges** into the controlled bridge drift. Because the curl gauge is divergence-free with respect to the intermediate reference measure (or exact gauge-invariant under the discrete bridge), it induces non-reversible circulation that accelerates mode exploration and reduces path-space dissipation/weight variance without biasing the target.
3. **Strictly Unbiased Partial WFR Birth–Death Cloning:**
   Rather than relying on standard SMC multinomial/systematic resampling (as in SCLD or RDSMC) or asymptotic mean-field birth–death PDEs (Lu et al., 2019), we formulate a **strictly unbiased partial Wasserstein–Fisher–Rao (WFR) birth–death cloning** mechanism that preserves exact unbiasedness of the normalizing constant estimator $\hat{Z}$ in finite particle ensembles while curbing weight degeneracy across heavy-tailed jumps.

---

## 3. Extended Landscape & Supporting Baselines

In addition to the six primary competitors in Section 1, the following verified works define the broader 2001–2026 frontier:

### Foundational Monte Carlo & Annealing
- **Annealed Importance Sampling (AIS)** — Neal (2001), *Statistics and Computing*, 11(2):125–139. Introduces annealing paths with MCMC transitions and importance weights for unnormalized densities and partition functions.
- **Sequential Monte Carlo Samplers (SMC)** — Del Moral, Doucet, and Jasra (2006), *JRSS-B*, 68(3):411–436. Generalizes AIS and particle filters to sequences of distributions on a common space by adding resampling steps to prevent weight degeneracy.
- **Birth–Death Accelerated Langevin (WFR)** — Lu, Lu, and Nolen (2019), `arXiv:1905.09863`. Couples overdamped Langevin diffusion with nonlocal birth–death dynamics (WFR gradient flow of KL), proving barrier-height-independent asymptotic convergence rates.

### Early Neural Controlled Diffusion Samplers
- **Path Integral Sampler (PIS)** — Zhang and Chen (ICLR 2022), `arXiv:2111.15141`. Frames sampling from unnormalized densities as Schrödinger bridge stochastic optimal control using Girsanov's theorem and path-integral importance weighting.
- **Denoising Diffusion Samplers (DDS)** — Vargas, Grathwohl, and Doucet (ICLR 2023), `arXiv:2302.13834`. Adapts denoising diffusion time-reversal to unnormalized targets via variational inference and optimal control, enabling normalizing constant estimation.

### 2025–2026 Diffusion-SMC Samplers
- **Reverse Diffusion Sequential Monte Carlo Samplers (RDSMC)** — Wu, Han, Naesseth, and Cunningham (NeurIPS 2025), `arXiv:2508.05926`. Uses reverse denoising diffusion samplers as SMC proposals over intermediate targets to eliminate discretization and score-estimation biases.
- **Diffusion Path Samplers via Sequential Monte Carlo** — Young, Cordero-Encinar, Reich, Duncan, and Akyildiz (NeurIPS 2026), `arXiv:2601.21951`. Evolves auxiliary variables along conditional distributions (OU time-reversals, stochastic interpolants, diffusion-annealed Langevin) with low-overhead control-variate score schedules inside an SMC framework.

### Heavy-Tailed Generative Diffusion (Predecessor to DLPM)
- **Lévy-Itô Model (LIM)** — Yoon, Park, Kim, and Lim (NeurIPS 2023), *Score-based Generative Models with Lévy Processes*. Derives continuous-time reverse-time SDEs for isotropic $\alpha$-stable Lévy processes and fractional denoising score matching for generative modeling.
