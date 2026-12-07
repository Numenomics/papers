#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Speculative Parallel-in-Time HMC on a T4 GPU",
  subtitle: "3.38x on 1.15M Rows, float32 Pathwise Decorrelation, and When You Should Just vmap Chains",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    Single-chain HMC and NUTS underutilize GPUs on tall datasets because each leapfrog step waits on serial memory reads. We benchmarked Speculative Parallel-in-Time HMC on an NVIDIA Tesla T4 (`float32`, 4 sequential chains), pairing a frozen Phase-1 Laplace surrogate with GPU-compiled GEMM-batched verification under Linear-Lookahead ($K$) and Binary-Tree ($D$, $2^D - 1$ nodes) schedules. A two-factor decomposition separates the tested surrogate kernel (`Serial Surrogate HMC`, 5.86x to 8.50x faster than tuned unbatched BlackJAX HMC and 19.68x to 56.42x faster than NUTS on four large-$N$ targets) from speculative scheduling: on the 6-benchmark suite, Binary-Tree ($D = 5$) adds 0.91x to 1.58x warm speedup over `Serial Surrogate HMC` (0.36x to 15.7x Bulk-ESS/s vs. unbatched HMC on converged targets), while on a million-row meta-regression (`osf`, $N = 1,152,000$), 96.45% acceptance reverses the ranking and gives Linear-Lookahead ($K = 8$) a 3.38x scheduling gain (112.76x over NUTS, 23.3x Bulk-ESS/s) vs. 2.05x for Binary-Tree. Cold XLA compilation reverses scheduling gains at short horizons, `float32` reduction order decorrelates GPU trajectories, and unbenchmarked `vmap` multi-chain HMC, precomputed $A^L$ maps, and Laplace independence MH define the exact single-chain niche. We also document two numerical fixes from `numenomics`'s Rust port and planned `#13`/`#20`/`#69` upgrades.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "speculative execution",
    "GPU acceleration",
    "prefetching MCMC",
    "float32 precision",
  ),
  bib-path: "/11-speculative-parallel-hmc/manuscript/references.bib",
)

#show table: set text(size: 7.8pt)
#show table: set par(justify: false)

= The Single-Chain GPU Bottleneck—and Two-Phase Speculation

Evaluating $log pi(q)$ and $nabla log pi(q)$ on $N = 10^5$ rows reads tens of megabytes from GDDR6 for a single matrix-vector product. In standalone T4 microbenchmarks on our large-$N$ targets, batching $B = 31$ evaluations takes $1.97$ to $3.62$ times as long as $B = 1$ ($8.6$x to $15.7$x per-evaluation throughput, though our $N = 8$ control shows $0.094$ ms at $B = 1$ from fixed dispatch overhead). Standard multi-chain `vmap` @lao2020tfpmcmc @hoffman2021adaptive amortizes reads across chains, not within a single chain's serial warmup or mixing path.

Our two-phase architecture freezes a quadratic Laplace surrogate $tilde(U)(q)$ in Phase 1 (consuming only planning PRNG $kappa_"plan"$; state-dependent online surrogates break $pi$-invariance, proved in Proposition 2 of `full_paper_v1.typ` and demonstrated at $z = -18.64$ on GPU). In Phase 2, we draft proposals using $L_"draft"$ symplectic leapfrog steps of $tilde(U)$ plus momentum negation—a volume-preserving involution that preserves $pi$ in real arithmetic with *zero target gradients*, dominating two-stage Delayed-Acceptance HMC in Peskun ordering @peskun1973optimum—and verify multiple speculative proposals in one batched `log_prob_batch` ($X W^top$) call:
- *Linear-Lookahead (`jax.lax.while_loop`):* drafts $K$ coupled steps sequentially, verifies all $K$ in one batch, and commits through the first mismatch ($EE[tau_"lin"(K)] = 1 + sum_(j=1)^(K-1) S_j$, approximated by $(1 - q^K)/(1 - q)$).
- *Binary-Tree (`jax.lax.scan`):* drafts all $2^D - 1$ nodes of a depth-$D$ accept/reject tree level-by-level in parallel using level-shared draws @strid2010efficient @brockwell2006parallel, committing $D$ transitions per full batch regardless of acceptance rate.

= Two-Factor GPU Results on Tesla T4

All runs execute 4 *sequential* chains (350 warmup + 1,400 draws, dispersed starts $w_"MAP" + s_"disp" "sd"_"MAP" xi_c$, in-kernel `fold_in` PRNG) in `float32` on a Tesla T4 (JAX 0.11.1, BlackJAX 1.7.1), with study convergence gate $Rhat < 1.02$ and pooled min bulk ESS $>= 100$ (looser than Vehtari et al.'s @vehtari2021rank $Rhat < 1.01$ and ESS $>= 400$, under which `curved_student_t` at $Rhat = 1.017$ and tail ESS $82$--$83$ would be unresolved). Surrogate step sizes ($epsilon in [0.095, 0.22]$, $L_"draft" in \{12, 14, 16\}$) are hand-set per target with zero tuning time charged, whereas HMC and NUTS are charged warm tuning.

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig1_gpu_speedup.svg", width: 96%),
  caption: [Single-chain warm wall-clock time (top) and multi-chain min Bulk-ESS/s (bottom) across 6 T4 benchmarks (4 sequential chains). Rows failing $Rhat < 1.02$ or bulk ESS $>= 100$ are marked `unres.`],
) <fig:gpu-speedup>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table2_main_benchmarks.typ",
  caption: [Main T4 multi-chain results (4 sequential chains, 350 warmup + 1,400 draws). `vs. Surr` isolates speculative scheduling over `Serial Surrogate HMC`; `vs. HMC` and `vs. NUTS` compare complete unbatched configurations.],
) <tab:main-bench>

@fig:gpu-speedup and @tab:main-bench reveal a clean two-factor split across the four large-$N$ 6-suite targets:
1. *Factor 1 (Frozen surrogate kernel vs. unbatched HMC/NUTS):* `Serial Surrogate HMC` runs *5.86x to 8.50x* faster than tuned unbatched BlackJAX HMC ($L = 5$ to $6$) and *19.68x to 56.42x* faster than NUTS.
2. *Factor 2 (Speculative scheduling `vs. Surr`, warm kernels):* Binary-Tree ($D = 5$) adds *1.58x* on `logreg_100k_d128` (0.328 s/chain, 2,570.7 Bulk-ESS/s = 15.7x HMC, 20.3x NUTS), *1.06x* on `covtype_200k` (unresolved, $Rhat = 1.180$), *1.05x* on `curved_student_t_100k_d32` (294.1 Bulk-ESS/s vs. HMC's 807.6 = 0.36x), and *0.91x* on `poisson_glmm_100k_d64` (where fast serial `log_prob` makes 5-level tree drafting too expensive). Linear-Lookahead ($K = 8$) hits *1.31x* on `logreg_100k_d128` ($alpha = 0.908$) and drops to *0.30x--0.76x* elsewhere.
3. *Cold XLA compilation:* Static tree unrolling makes cold compile heavier: on `logreg_100k_d128`, 4-chain cold totals are 17.19 s (Binary-Tree), 14.13 s (Serial Surrogate), and 13.63 s (Linear), vs. 31.79 s (HMC) and 85.36 s (NUTS). Factor 2's 1.58x gain is strictly a warm-kernel effect.

== Regime Reversal on 1.15M Rows (`osf`, $N = 1,152,000$)

On the 6-benchmark suite, Linear-Lookahead ($K = 8$) looks strictly inferior to Binary-Tree ($D = 5$). On the million-row `osf.io/xgkzv` meta-regression ($N = 1,152,000, d = 60$, 276.5 MB design matrix, @tab:osf-megascale), the ranking *reverses*:

#figure(
  include "/11-speculative-parallel-hmc/results/tables/tab_osf_megascale.typ",
  caption: [Million-row `osf` benchmark ($N = 1,152,000, d = 60$; 4 sequential chains, warm Phase-1 Laplace 78.3 ms). All five samplers clear $Rhat <= 1.0069$ and min Bulk-ESS $>= 290.9$.],
) <tab:osf-megascale>

With 96.45% acceptance ($hat(q)_"post" = 0.9679$) and $B = 8$ costing $1.25$x less per batch than $B = 31$, Linear-Lookahead ($K = 8$) commits 7.11 steps/batch and achieves *3.38x* over `Serial Surrogate HMC` (0.812 s vs. 2.743 s/chain; *112.76x* over NUTS; 94.4 Bulk-ESS/s = *23.3x* NUTS), beating Binary-Tree ($D = 5$) at *2.05x* (1.335 s/chain). Inferred compiled-kernel batch times (~3.8 ms Tree vs. ~3.3 ms Linear) put the crossover near $q^* approx 0.80$, well below 0.968. Across the `logreg` perturbation stress test ($eta in [0, 0.8]$, @fig:stress), Binary-Tree ($D = 5$) holds a flat 5,399--5,440 steps/s even at $q = 0$, while Linear ($K = 16$) drops 7.8x (3,875 to 496 steps/s), with baseline batch-cost transfer matching Linear throughput within 5.9% median error (7.1% max).

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig3_surrogate_stress_crossover.svg", width: 96%),
  caption: [Surrogate degradation stress test on `logreg_100k_d128`: Linear ($K = 16$) degrades 7.8x as $hat(q)_"full"$ drops from 0.909 to 0.000, while Binary-Tree ($D = 5$) stays flat at ~5,400 steps/s.],
) <fig:stress>

= `float32` Pathwise Decorrelation

In `float64` CPU unit tests, both speculative schedules match `Serial Surrogate HMC` to `0.00e+00`. On GPU `float32` (@tab:exactness), batched `sgemm` vs. scalar `sgemv` reduction order on $|log ptilde| approx 10^5$ (ULP $approx 8 times 10^(-3)$, rising to $0.03$--$0.06$ nats on `osf`) causes 1-ULP coordinate rounding from step 0 and occasional accept/reject flips (`1st Flip = 72` on `logreg`, `18`--`57` on `covtype`, `141` on `curved_student_t`, yielding 12--136 differing flags out of 7,000 on converged 6-suite targets and 132--168 on `osf`). Once a flip occurs, trajectories *decorrelate* from the serial chain (`Max |Diff|` up to 1.98), though posterior moments still agree with independent NUTS within `max |z| = 2.05`--`2.94` (1.0%--2.6% median SD error).

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table5_exactness_diagnostics.typ",
  caption: [All-chain `float32` numerical coupling and agreement audit (4 chains $times$ 1,750 steps = 7,000 transitions/row).],
) <tab:exactness>

= When You Should Just `vmap` Chains (and Other Missing Baselines)

Readers should know the exact niche of this method—every benchmark here uses sequential chains and a diagonal-mass quadratic Laplace surrogate, leaving three stronger alternatives unbenchmarked:
1. *`vmap` multi-chain exact HMC:* From our own `roofline.csv` on `logreg_100k_d128`, `vmap(value_and_grad)` takes 0.449 ms at $B = 1$ and 1.088 ms at $B = 31$. Running 31 vmapped exact-HMC chains ($L = 5$) gives ~5,700 transitions/s (~2,000 Bulk-ESS/s) vs. Binary-Tree's 2,571 Bulk-ESS/s—and 31 vmapped `Serial Surrogate` chains would reach ~33,000 transitions/s. *If you want multi-chain throughput, `vmap` chains.* Speculative parallel-in-time HMC only makes sense for *single-chain / low-chain-count latency* at large $N$.
2. *Precomputed $A^L$ and Laplace Independence MH:* For a quadratic surrogate, $L$ leapfrog steps are a fixed affine map $(q_L, p_L) = A^L (q - mu, p)$, replacing 12--16 sequential matvecs with one $2d times 2d$ matvec, and Independence MH on the Laplace fit verifies $B$ independent proposals with zero speculation waste when acceptance is 90%--96%.
3. *Dense Cholesky mass preconditioning:* Diagonal mass leaves `covtype_200k` unresolved ($Rhat = 1.180$) and caps `osf` ESS/draw at ~5% (291--312 / 5,600) despite 96% acceptance; a Cholesky factor from $H_"MAP"$ is already available from Phase 1.

= Two Numerical Lessons from `numenomics`'s Rust Port

Porting the speculative HMC engine to Rust (`crates/numenomics-gpu/src/speculative_hmc.rs`) surfaced two clean numerical engineering fixes:
1. *Shift-invariant Hamiltonian difference (`compute_neg_delta_h`, lines 256–268):* Rather than computing `(lp_prop - k1) - (lp_curr - k0)`, which loses precision when $|ell| approx 10^5$ dwarfs kinetic energy $K$, the Rust kernel checks finiteness of all four scalars and computes `(lp_prop - lp_curr) + (k0 - k1)`.
2. *Prefix-safe batch error fallback (lines 619–644):* If `log_density_batch` returns an error on a speculative batch of $k_"active"$ proposals, the commit loop falls back to evaluating individual proposals `j = 0..k_active` sequentially (`log_density_batch(..., 1, ...)`), so a numerical failure on a discarded tail proposal never aborts a valid prefix commit.

*Planned upgrades (`#13`/`#20`/`#69`):* `#13` adds vmapped multi-chain controls, Cholesky mass preconditioning, and adaptive tree schedules; `#20` implements `float64` / MAP-centered log-likelihood differences to eliminate `float32` threshold flips; and `#69` adds non-quadratic surrogates alongside precomputed $A^L$ and Laplace-IMH baselines.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
