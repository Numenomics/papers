# Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges — and How Terminal Pareto $\hat{k}$ Hid a 2-Nat Bias

We set out to test a clean hypothesis: at small step counts ($K = 24, N = 1024$), controlled diffusion bridges fail on heavy-tailed posteriors and curved ridges, so adding truncated $\alpha_k$-stable Lévy noise and a low-rank skew-symmetric curl drift should fix both.

When we ran the matched $2 \times 2$ factorial experiment across nine 10D targets (4 seeds each = 72 paired $|\log \hat{Z}|$ comparisons per factor), the data gave a blunt answer: **neither mechanism helped.**

- **Truncated $\alpha_k$-stable subordination vs. Gaussian ($\alpha_k \equiv 2$):** won **24/72 (33%)** paired comparisons (12/36 without curl, 12/36 with curl), including **0/4** cells on `student_t_far6_10d` (with curl), `twisted_banana_10d` (no curl), and `neals_funnel_10d` (no curl).
- **Skew-symmetric curl drift vs. no curl:** won **36/72 (50%)** paired comparisons (17/36 Gaussian, 19/36 Lévy)—a coin flip.

Even more interesting than the negative result was *why* both mechanisms failed, and a diagnostic trap we caught along the way: terminal Pareto $\hat{k}$ and terminal ESS looking completely healthy while hiding a **$-2.15$ nat bias**.

---

## Why the "Lévy" Kernel Didn't Jump—It Shrank

In our Chambers-Mallows-Stuck subordinated kernel, the step innovation variance is:
$$\sigma_k^2 = 2 (\Delta t_k)^{2/\alpha_k} \tau_k^{\text{cap}}, \qquad \tau_k^{\text{cap}} = \text{clip}(\tau_k, 10^{-4}, \tau_{\max})$$
with $\tau_{\max} \in [3.5, 6.0]$.

At $K = 24$ ($\Delta t_k = 1/24$), the time-step factor $(\Delta t_k)^{2/\alpha_k - 1}$ is $0.30$ at $\alpha_k = 1.45$ and $0.51$ at $\alpha_k = 1.65$. Because the subordinator cap truncates extreme draws ($P(\tau > \tau_{\max}) = 5.0\%$ to $14.7\%$), the realized kernel **shrinks typical step variance to $0.27\times$–$0.45\times$ median Brownian** (mean $0.41\times$–$0.72\times$).

There are no heavy-tailed jumps. The $\alpha_k < 2$ vs. $\alpha_k = 2$ contrast is confounded with a step-size reduction—which also explains why `Adapt. Lévy (No Curl)` beats the control on `aniso_rot_gauss_10d` ($\kappa = 400$: RMSE $0.057$ vs. $0.196$, $4/4$ wins), while combining it with curl (`Adaptive Lévy-Curl + WFR`, RMSE $0.212$) erases the gain.

## Why Curl Contributed Zero Leading-Order Work

Our curl drift uses a low-rank skew-symmetric matrix $\tilde{J}_k = -\tilde{J}_k^\top$ acting on the score $s_k = \nabla \log \tilde{\gamma}_k$. Because the trace of a skew matrix times a symmetric Hessian is zero ($\nabla \cdot (\tilde{J}_k s_k) \equiv 0$) and $(\tilde{J}_k s_k)^\top s_k \equiv 0$:
$$\nabla \cdot (\tilde{\gamma}_k \tilde{J}_k s_k) \equiv 0.$$
In the small-$h$ expansion of $\mathbb{E}[\log G_k \mid x_{k-1}, \tau_k]$, the curl term contributes **zero** to the leading-order mean log-weight—only zero-mean fluctuations. Theory gave no mechanism for curl to cut weight variance, and the 4-seed experiments agreed.

## The Cauchy Infinite-Variance Trap

Our theorems prove unbiasedness $\mathbb{E}[\hat{Z}_N] = Z$ at any finite $K$ and even $N$, **without** guaranteeing finite variance. On `cauchy_shifted_10d` ($\nu = 1.0$), the adaptive base clamps $\nu_0 \in [2.2, 3.5]$. Because $\nu_0 \ge 2\nu = 2.0$ and the forward kernel has bounded scale and tamed drift, $\mathbb{E}[W^2] = \infty$ (consistent with observed $\hat{k} \in [0.46, 0.71]$). The reported 4-seed RMSE ($0.077$–$0.152$, where `t-Base Gauss (No Curl)` actually beats dynamic $\alpha_k < 2$ at $0.077$ vs. $0.152$) is a finite-sample estimate of an infinite-variance quantity.

---

## Spotlight: Terminal Pareto $\hat{k}$ Hiding a $-2.15$ Nat Bias

The most useful finding in the paper is **Figure 3** (`fig3_reliability_frontier.svg`) and the ancestor-survival audit:

On `rosenbrock_10d`, partial tempered resampling ($\lambda_k \in [0, 0.75]$) clones particles across an average of **22.8 of 24 steps**. Mean minimum pre-clone ESS drops to **5.5%**, mean maximum pre-clone $\hat{k}$ hits **0.88**, and **initial-ancestor survival collapses to 6.7%**.

Yet because resampling resets most of the visible weight skew before termination:
- Terminal ESS jumps to **12.5%** ($68\times$ the uncalibrated Gaussian bridge's $0.18\%$).
- Mean terminal Pareto $\hat{k}$ sits below the single-step IS cutoff ($0.668$ at $N = 1024$).
- Meanwhile, all 16 adaptive runs on Rosenbrock suffer negative $\log \hat{Z}$ errors with **$-2.153$ nats bias** ($-0.543$ nats on `neals_funnel_10d` at $8.5\%$ ancestor survival).

Unbiasedness $\mathbb{E}[\hat{Z}] = Z$ holds only through rare large draws. In a cloned SMC bridge, **terminal ESS and terminal $\hat{k}$ cannot certify evidence accuracy**; you have to inspect pre-clone $\hat{k}$ and initial-ancestor survival.

---

## What Actually Worked (and What Harlequin Fixes Next)

What *did* drive the real gains was the **adaptive Student-$t$ base, energy-spread $\beta_k$ schedule, antithetic pairing, and partial resampling package**—cutting Rosenbrock $\log Z$ RMSE from $5.213$ to $1.978$–$2.331$ and GMM RMSE from $0.553$ to $0.202$–$0.305$ in $0.28$–$0.69$ s post-JIT CPU time (excluding $6.7$–$10.7$ s XLA compilation), while still trailing RWMH BlackJAX SMC ($0.896$) and NUTS on `neals_funnel_10d`.

On `posteriordb`, Frozen Phase-1 Laplace preconditioning stabilized `blr` ($256.5 \to 0.108$ nats), though $K = 0$ `Laplace t5 IS` reached $0.015$ RMSE at $1/50$ the evaluation cost ($1{,}024$ vs. $51{,}200$). On non-Gaussian `eight_schools_noncentered` ($\log Z = -32.004$), `Laplace t5 IS` collapsed ($0.857$ RMSE, ESS $0.8\%$, $\hat{k} = 1.22$) while `Laplace + Lévy-Curl` reached $0.474$ RMSE vs. $1.359$ for `Laplace + Adapt. Gauss` (driven by one outlier seed; on the other 3 seeds Gaussian scored $0.42$ vs. $0.54$).

In **Harlequin**, three issues directly address these failure modes:
- **`#98` (Genealogy-aware resampling & diagnostics):** Tracks initial-ancestor survival and pre-clone step $\hat{k}$ so cloning-masked bias is surfaced immediately.
- **`#06` (Matched-budget gradient SMC & Laplace-IS oracles):** Benchmarks bridges against tuned, budget-matched gradient baselines rather than untuned $0.5/\sqrt{d}$ RWMH SMC.
- **`#50` (Stein-audited & tail-consistent verification):** Enforces tail-index consistency ($\nu_0 < 2\nu$) and score-based discrepancy audits on finite-$K$ bridges.
