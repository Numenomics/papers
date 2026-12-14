# Prior Art & Empirical Baselines Synthesis: Paper 11

**Target paper:** *Speculative Parallel-in-Time HMC on a T4 GPU* (`11-speculative-parallel-hmc`)
**Bibliography:** [prior_art_baselines.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/11-speculative-parallel-hmc/literature/prior_art_baselines.bib) (23 verified entries)

---

## 1. Speculative & Prefetching MCMC

Paper 11 adapts classical CPU-era speculative MCMC scheduling to batched GPU density evaluation while holding a frozen Laplace-draft HMC proposal fixed:

- **Full-tree prefetching:** `brockwell2006parallel` introduced speculative prefetching by evaluating all $2^D - 1$ branches of a binary accept/reject decision tree in parallel, guaranteeing $D$ exact transitions per batch regardless of acceptance rate. Paper 11's depth-$5$ binary tree ($B=31$) directly instantiates this schedule on a T4 GPU, achieving a $1.58\times$ warm speedup over serial surrogate HMC on $N=100{,}000$ logistic regression (though compilation overhead erased the gain in cold 4-chain totals).
- **Level-shared draws & predicted paths:** `strid2010efficient` introduced sharing random draws across tree depths and prioritizing high-probability paths (including approximate accept/reject predictions). Paper 11's binary tree uses level-shared draws, while its linear lookahead schedule ($K=8$ or $K=16$) predicts both acceptances and rejections using the surrogate Metropolis probability $\tilde{\alpha}$.
- **Surrogate-guided predictive prefetching:** `angelino2014accelerating` (building on `byrd2010speculative`) used fast approximate target densities to predict likely Metropolis outcomes and speculatively evaluate future states. Paper 11 applies this idea to HMC with a frozen Laplace draft, showing that when surrogate-true decision agreement is high ($\hat{q}_{\text{post}} = 0.9679$ on the 1.15M-row OSF archive), linear lookahead advances $7.11$ transitions per batch for a $3.38\times$ warm speedup over serial surrogate HMC (beating the $B=31$ tree's $2.05\times$). Conversely, as agreement drops under perturbation, linear throughput collapses ($7.8\times$ drop) while the binary tree remains constant.
- **Multi-proposal & Rao-Blackwellized parallel MCMC:** `calderhead2014general`, `schwedes2021rao`, and `glattholtz2024parallel` parallelize within a *single* transition by evaluating a cloud of $B$ proposals simultaneously (with `glattholtz2024parallel` scaling to $10^5$ GPU proposals via TensorFlow). Paper 11 instead parallelizes *across* consecutive transitions of a single Markov chain, preserving the serial transition kernel (up to `float32` reduction-order differences).

## 2. Parallel-in-Time ODE/PDE Integration & Fixed-Point Sequential Parallelization

- **Parareal & multiple shooting:** `lions2001parareal` and the convergence analysis of `gander2007analysis` established the coarse-fine predictor-corrector paradigm for parallel-in-time ODE/PDE integration. Paper 11's linear lookahead is structurally analogous to a single-round Parareal predictor-corrector: the frozen Laplace leapfrog trajectory acts as a fast coarse propagator, and the batched GPU log-density evaluation acts as the fine corrector, truncating at the first discrete Metropolis disagreement rather than iterating to a fixed point.
- **Parallel Newton / fixed-point methods for sequential models:** `lim2024parallelizing` (DEER) and `gonzalez2025unifying` formulate nonlinear sequential recurrences as global fixed-point problems solved via parallel Newton or linear-dynamical-system scans. Unlike smooth neural ODEs or RNNs, Metropolis-corrected HMC has discontinuous accept/reject indicators ($u < \alpha$), preventing smooth Newton linearization across transitions and motivating Paper 11's discrete speculative tree/lookahead branching.

## 3. Parallel-in-Time Langevin, Diffusion, and Picard Sampling

Recent theoretical and generative-modeling work parallelizes continuous-time or unadjusted sampling trajectories via Picard iteration:

- **Diffusion & Langevin Picard iteration:** `shih2023parallel` (ParaDiGMS) uses Picard fixed-point iterations to parallelize diffusion denoising steps on GPUs ($2$–$4\times$ wall-clock speedup), and `anari2024fast` proves polylogarithmic parallel round complexity for Langevin and underdamped Langevin sampling under isoperimetry.
- **Picard maps for MCMC & HMC (2025–2026):** `grazzi2026parallel` reformulates zeroth-order Metropolis chains via Picard maps to achieve $\mathcal{O}(\sqrt{d})$ parallel speedups on log-concave targets; `chen2026smoothed` introduces Smoothed Picard HMC combining Gaussian smoothing, Picard iteration, and higher-order discretization; and `wei2026picard` (PiX-MC) applies Picard iteration to proximal Langevin dynamics for parallel Bayesian imaging.
- **Contrast with Paper 11:** Picard-based samplers iteratively refine a trajectory block until convergence (or target an unadjusted/smoothed distribution), whereas Paper 11 uses a single-pass speculative batch with exact Metropolis verification against the true target density, requiring zero target gradients after the initial Laplace fit.

## 4. GPU-Batched Multi-Chain HMC & Surrogate / Delayed-Acceptance Baselines

- **Throughput-oriented GPU HMC:** `lao2020tfpmcmc` (`tfp.mcmc`), `hoffman2021adaptive` (ChEES-HMC), `hoffman2022tuning` (MEADS), `rioudurand2023adaptive` (Adaptive MALT), and `cabezas2024blackjax` (BlackJAX) exploit GPU SIMD parallelism by running dozens to thousands of *independent* chains in lockstep, avoiding NUTS's divergent control flow via cross-chain adaptation of trajectory lengths or damping parameters.
- **Empirical baseline gap in Paper 11:** Paper 11 measures *single-chain latency* (4 chains executed sequentially) against unbatched BlackJAX HMC and NUTS. Its standalone $B=31$ density+gradient timing on logistic regression projects $\sim 5{,}700$ transitions/s ($\sim 2{,}000$ bulk ESS/s) for 31 batched HMC chains versus $2{,}571$ bulk ESS/s for the depth-5 tree (or $\sim 33{,}000$ transitions/s for 31 batched serial surrogate chains), leaving direct timed comparisons against GPU-batched ChEES-HMC, MEADS, and MALT as the primary next baseline experiment.
- **Surrogate-proposed MH vs. delayed acceptance:** `christen2005markov` and `banterle2019accelerating` use a cheap surrogate as a first-stage screen before evaluating the true target. As Paper 11 notes, one-stage Metropolis verification of a frozen Laplace-draft proposal weakly dominates two-stage delayed acceptance in Peskun order ($\min(1,x)\min(1,y) \le \min(1,xy)$) while preserving detailed balance in real arithmetic.
