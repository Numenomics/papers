# Speculative Parallel-in-Time HMC on a T4 GPU: 3.38× on 1.15M Rows, `float32` Pathwise Decorrelation, and When You Should Just `vmap` Chains

On a dataset with $N = 100{,}000$ or $1{,}152{,}000$ rows, a single HMC chain wastes most of its time waiting on GDDR6 memory reads for one parameter vector at a time. Multi-chain `jax.vmap` solves *throughput* when you want 32 chains, but it cannot make a single chain advance faster.

We tested **Speculative Parallel-in-Time HMC** on an NVIDIA Tesla T4 (`float32`, 4 sequential chains): freeze a Phase-1 Laplace quadratic surrogate, draft $L_{\text{draft}} = 12$–$16$ leapfrog steps using only the surrogate (zero target gradients, exact detailed balance in real arithmetic), and verify multiple speculative states in one GEMM-batched `log_prob_batch` call.

We compared two schedules:
- **Linear-Lookahead ($K$):** draft $K$ sequential steps, verify all $K$ in one batch, commit up to the first accept/reject mismatch.
- **Binary-Tree ($D$):** draft all $2^D - 1$ nodes of a depth-$D$ accept/reject tree in parallel, verify in one batch, and deterministically commit $D$ transitions per batch regardless of acceptance rate.

Here is what the benchmarks actually showed, including where the method wins, where `float32` breaks pathwise coupling, and when you should just `vmap` chains instead.

---

## The Two-Factor Decomposition: Surrogate vs. Scheduling

Most of the headline speedup comes from switching to the frozen surrogate kernel itself, not from speculative parallelism:

1. **Factor 1 (Frozen surrogate kernel vs. unbatched HMC/NUTS):** Across our four large-$N$ 6-suite targets, `Serial Surrogate HMC` runs **5.86×–8.50×** faster than tuned unbatched BlackJAX HMC and **19.68×–56.42×** faster than BlackJAX NUTS.
2. **Factor 2 (Speculative scheduling `vs. Surr`, warm kernels):**
   - On the 6-benchmark suite, Binary-Tree ($D = 5$) adds **0.91×–1.58×** over `Serial Surrogate HMC` (peaking at **1.58×** on `logreg_100k_d128`, 0.328 s/chain, 2,570.7 Bulk-ESS/s = 15.7× HMC, 20.3× NUTS; trailing at **0.91×** on `poisson_glmm_100k_d64` where $B = 1$ `log_prob` is too fast to amortize 5-level tree drafting). Across the three converged 6-suite targets, Binary-Tree spans **0.36×–15.7×** Bulk-ESS/s vs. unbatched HMC (trailing on `curved_student_t_100k_d32` where exact gradients track the curved paraboloid better).
   - Linear-Lookahead ($K = 8$) hits **1.31×** on `logreg_100k_d128` and drops to **0.30×–0.76×** on the rest of the 6-benchmark suite.
3. **The 1.15M-Row Reversal (`osf`, $N = 1,152,000, d = 60$):** On the 276.5 MB `osf` meta-regression, the frozen Laplace surrogate reaches **96.45% acceptance** ($\hat{q}_{\text{post}} = 0.9679$) and $B = 8$ is $1.25\times$ cheaper per batch than $B = 31$. Linear-Lookahead ($K = 8$) commits 7.11 steps/batch and jumps to **3.38×** over `Serial Surrogate HMC` (0.812 s/chain; **112.76×** over NUTS; 94.4 Bulk-ESS/s = **23.3×** NUTS), beating Binary-Tree ($D = 5$) at **2.05×**.
4. **Cold XLA compilation flips Factor 2:** Static tree unrolling makes cold compile heavier (on `logreg_100k_d128`, 4-chain cold totals are 17.19 s for Tree vs. 14.13 s for Serial Surrogate and 13.63 s for Linear—still 1.85× faster than cold HMC and 4.97× than cold NUTS).

---

## `float32` Pathwise Decorrelation

In `float64` CPU unit tests, both speculative schedules match `Serial Surrogate HMC` to `0.00e+00`. On a T4 running `float32` at $N = 10^5$–$10^6$, $|\log \tilde{p}|$ sits around $10^5$ (1 ULP $\approx 8 \times 10^{-3}$, rising to $0.03$–$0.06$ nats on `osf`). Scalar `sgemv` vs. batched `sgemm` reduction order introduces 1-ULP coordinate rounding from step 0 and occasional Metropolis-Hastings threshold flips (earliest flip at step 18–57 on `covtype`, step 72 on `logreg`, 132–168/7,000 differing flags on `osf`).

Once a chain flips, trajectories **decorrelate** completely from the serial reference (`Max |Diff|` up to 1.98), though posterior moments still match independent NUTS within `max |z| = 2.05`–`2.94` (1.0%–2.6% median SD error).

---

## When You Should Just `vmap` Chains (and Missing Baselines)

If your goal is multi-chain throughput rather than single-chain latency, **just `vmap` chains**:
- From our own `roofline.csv` on `logreg_100k_d128`, `vmap(value_and_grad)` takes 0.449 ms at $B = 1$ and 1.088 ms at $B = 31$. Thirty-one vmapped exact-HMC chains ($L = 5$) would deliver ~5,700 transitions/s (~2,000 Bulk-ESS/s vs. Binary-Tree's 2,571 Bulk-ESS/s), and 31 vmapped `Serial Surrogate` chains would hit ~33,000 transitions/s.
- Because all benchmarks used a **quadratic Laplace surrogate**, two cheaper baselines were left on the table: precomputing the $L$-step affine map $A^L$ (one $2d \times 2d$ matvec instead of 12–16 sequential ones), and running Laplace Independence MH (verifying $B$ independent proposals with zero speculation waste when acceptance is 90%–96%).
- Using diagonal mass $M^{-1} = \text{diag}(H_{\text{MAP}})^{-1}$ instead of dense Cholesky from $H_{\text{MAP}}$ also left `covtype_200k` unresolved ($\hat{R} = 1.180$) and capped `osf` ESS/draw at ~5% (291–312 / 5,600).

---

## Two Numerical Lessons from `numenomics`'s Rust Port

When we ported the engine to Rust (`crates/numenomics-gpu/src/speculative_hmc.rs`), we baked in two numerical safeguards:

1. **Shift-invariant Hamiltonian difference (`compute_neg_delta_h`):** Computes `(lp_prop - lp_curr) + (k0 - k1)` after verifying all four terms are finite, avoiding catastrophic cancellation when $|\ell| \approx 10^5$ dwarfs kinetic energy $K$.
2. **Prefix-safe batch error fallback:** If `log_density_batch` errors on a speculative batch, the commit loop falls back to evaluating proposals `j = 0..k_active` one-by-one so a numerical error on a discarded tail proposal never aborts a valid prefix commit.

**Planned upgrades (`#13`/`#20`/`#69`):** `#13` adds vmapped multi-chain controls, Cholesky mass preconditioning, and adaptive tree schedules; `#20` adds `float64` / MAP-centered log-likelihood differences to eliminate `float32` threshold flips; and `#69` adds non-quadratic surrogates alongside precomputed $A^L$ and Laplace-IMH baselines.
