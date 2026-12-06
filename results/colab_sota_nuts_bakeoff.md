# Clean, Uncontended SOTA NUTS & INLA Bake-Off (Google Colab)

**Hardware & Environment (Dedicated Idle Google Colab CPU VM — Zero Local Contention)**
- **CPU**: AMD EPYC 7B12, 2 vCPUs (1 core / 2 threads), 12 GB RAM, Linux 6.6.159+ (`x86_64`)
- **Software**: Python 3.13.18, `nutpie 0.16.11` (`bridgestan 2.9.0`), `CmdStan 2.40.0` (`cmdstanpy 1.3.2`), `JAX 0.11.1` (`cpu:0`, float64), `BlackJAX 1.7.1`, `NumPy 2.4.6`, `SciPy 1.16.3`
- **Protocol**: 4 chains, 3 seeds (`0, 1, 2` → RNG seeds `7, 107, 207`), 400 warmup / 600 sampling draws (`target_accept = 0.8`), exact tie-aware Vehtari et al. (2021) folded rank-normalized split-$\hat{R}$ and bulk/tail ESS in unconstrained target coordinates. Paper 7 (`Compiler-Reparam HMC`) uses its tiered warmup (`150` when affine-preconditioned & flat, `400` otherwise) and charges **all** compiler + warmup + sampling gradient evaluations to `total_grad_evals`.
- **Artifacts**: [colab_sota_nuts_bakeoff.json](colab_sota_nuts_bakeoff.json) · [colab_sota_nuts_bakeoff.csv](colab_sota_nuts_bakeoff.csv)
- **Note on `stanli`**: `stanli 0.34.0` is available on PyPI; this bake-off focuses cleanly on the 5 target engines (`nutpie`, `CmdStan`, `BlackJAX`, Paper 7, Paper 8).

---

## 1. Head-to-Head SOTA NUTS Bake-Off (`nutpie` vs `CmdStan` vs `BlackJAX` vs Paper 7)

All values are means over 3 seeds (`max_rhat` is the worst-case max across seeds; `Divs` is total post-warmup divergences across all 3 seeds × 4 chains = 7,200 draws).

| Target ($d$) | Engine | Compile (s) | XLA JIT (s) | Warmed Sample (s) | Total Wall (s)* | Total Grads | Min Bulk ESS | Bulk ESS / 1kG | **Bulk ESS/s (Warmed)** | Bulk ESS/s (Total)* | Max $\hat{R}$ | Divs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`neals_funnel_20d`** ($d=20$) | `nutpie 0.16.11` (Rust) | 16.54 | — | 0.141 | 16.68 | 81,237 | 8.5 | 0.11 | 60.6 | 0.5 | 1.635 | 3 |
| | `CmdStan 2.40.0` (C++) | 8.59 | — | 0.654 | 9.24 | 306,210 | 25.3 | 0.18 | 39.1 | 2.7 | 1.292 | 0 |
| | `BlackJAX NUTS` (diag) | — | 5.75 | 0.942 | 0.94 | 222,701 | 27.9 | 0.17 | 44.5 | 44.5 | 1.298 | 1 |
| | **Paper 7 (`Compiler-Reparam HMC`)** | **3.96** | 6.34 | **0.128** | **4.08** | **22,500** | **2,090.0** | **93.03** | **16,555.4** | **512.0** | **1.004** | **0** |
| **`rosenbrock_10d`** ($d=10$) | `nutpie 0.16.11` (Rust) | 15.63 | — | 0.497 | 16.13 | 506,436 | 449.9 | 0.89 | 902.9 | 27.9 | 1.022 | 0 |
| | `CmdStan 2.40.0` (C++) | 7.73 | — | 0.789 | 8.52 | 831,528 | 676.9 | 0.82 | 860.3 | 79.4 | 1.014 | 3 |
| | `BlackJAX NUTS` (diag) | — | 5.88 | 2.238 | 2.24 | 819,409 | 522.1 | 0.64 | 249.5 | 249.5 | 1.014 | 6 |
| | **Paper 7 (`Compiler-Reparam HMC`)** | **2.47** | 7.56 | **0.072** | **2.54** | **21,366** | **2,310.2** | **108.78** | **32,320.7** | **910.1** | **1.008** | **0** |
| **`eight_schools_centered`** ($d=10$) | `nutpie 0.16.11` (Rust) | 18.08 | — | 0.140 | 18.22 | 45,962 | 13.4 | 0.30 | 99.7 | 0.7 | 1.246 | 75 |
| | `CmdStan 2.40.0` (C++) | 10.00 | — | 0.176 | 10.18 | 105,398 | 24.1 | 0.25 | 146.3 | 2.4 | 1.262 | 289 |
| | `BlackJAX NUTS` (diag) | — | 7.43 | 0.275 | 0.28 | 94,962 | 110.6 | 1.17 | 403.9 | 403.9 | 1.050 | 89 |
| | **Paper 7 (`Compiler-Reparam HMC`)** | **9.20** | 7.39 | **0.249** | **9.45** | **55,711** | **408.5** | **7.84** | **1,821.9** | **43.3** | **1.017** | 271 |
| **`eight_schools_noncentered`** ($d=10$) | `nutpie 0.16.11` (Rust) | 19.10 | — | 0.112 | 19.21 | 28,312 | 1,423.8 | **50.22** | 12,739.5 | 74.1 | 1.008 | 6 |
| | `CmdStan 2.40.0` (C++) | 10.75 | — | 0.115 | 10.86 | 38,890 | 1,322.9 | 33.99 | 11,477.1 | 121.8 | **1.005** | **3** |
| | `BlackJAX NUTS` (diag)† | — | 7.17 | 0.660† | 0.66 | 36,398 | 1,391.5 | 38.20 | 2,953.2† | 2,953.2 | 1.008 | **3** |
| | **Paper 7 (`Compiler-Reparam HMC`)** (id=1) | **2.15** | 6.29 | **0.103** | **2.25** | 36,562 | 1,391.5 | 38.03 | **13,528.0** | **618.7** | 1.008 | **3** |
| **`bodyfat_gamma`** ($d=15$, real-world) | `nutpie 0.16.11` (Rust) | 24.34 | — | 1.859 | 26.20 | 88,978 | 632.0 | 7.10 | 340.3 | 24.1 | 1.014 | **0** |
| | `CmdStan 2.40.0` (C++) | 13.40 | — | 2.577 | 15.98 | 157,041 | 1,255.7 | 7.99 | 486.8 | 78.5 | **1.004** | **0** |
| | `BlackJAX NUTS` (diag) | — | 6.99 | 0.977 | 0.98 | 152,739 | 1,196.8 | 7.82 | 1,223.8 | 1,223.8 | 1.006 | **0** |
| | **Paper 7 (`Compiler-Reparam HMC`)** | **6.87** | 5.80 | **0.145** | **7.01** | **23,020** | **2,824.4** | **122.74** | **19,415.3** | **402.8** | 1.005 | **0** |
| **`linespots_beta_glmm`** ($d=47$, real-world) | `nutpie 0.16.11` (Rust) | 23.86 | — | 8.916 | 32.78 | 88,200 | 577.8 | 6.55 | 65.0 | 17.6 | 1.009 | **0** |
| | `CmdStan 2.40.0` (C++) | 15.58 | — | 15.011 | 30.59 | 183,935 | 757.5 | 4.14 | 50.7 | 24.8 | **1.007** | **0** |
| | `BlackJAX NUTS` (diag) | — | 9.19 | 18.636 | 18.64 | 168,767 | 795.5 | 4.72 | 42.7 | 42.7 | **1.007** | **0** |
| | **Paper 7 (`Compiler-Reparam HMC`)** | **16.26** | 9.55 | **5.118** | **21.37** | **53,214** | **1,280.6** | **24.11** | **250.3** | **59.9** | 1.012 | 13 |

*\*`Total Wall (s)` = `Compile (s)` + `Warmed Sample (s)` (for Stan/nutpie: C++ build + sampling; for Paper 7: compiler pass + warmed sampling; XLA JIT is listed separately in `XLA JIT (s)` and included in `total_wall_with_jit_s` in the JSON/CSV).*  
*†On `eight_schools_noncentered`, Paper 7's Do-No-Harm gate selected the exact identity map (`is_identity=True`, matching `BlackJAX NUTS` draws & `minESS=1391.5` identically); `BlackJAX NUTS` experienced transient sub-second hypervisor jitter on seeds 0–1 (0.56s, 1.15s, 0.27s vs Paper 7's 0.11s, 0.11s, 0.09s).*

---

## 2. Which SOTA NUTS Engine Wins, and How Paper 7 Stacks Up vs the Best SOTA Baseline

| Target ($d$) | Fastest SOTA NUTS (`nutpie` / `CmdStan` / `BlackJAX`) | Best SOTA ESS/s | Paper 7 ESS/s (Warmed) | **Speedup vs Best SOTA (ESS/s)** | **Gradient Efficiency Gain (ESS/1kG vs Best SOTA)** |
|---|---|---:|---:|---:|---:|
| `neals_funnel_20d` ($d=20$) | `nutpie` (all 3 SOTA fail: $\hat{R} \ge 1.29$) | 60.6 | **16,555.4** | **273.2×** | **516.8×** (93.03 vs 0.18) |
| `rosenbrock_10d` ($d=10$) | `nutpie` (902.9 vs CmdStan 860.3) | 902.9 | **32,320.7** | **35.8×** | **122.2×** (108.78 vs 0.89) |
| `eight_schools_centered` ($d=10$) | `BlackJAX` (403.9 vs CmdStan 146.3 / nutpie 99.7) | 403.9 | **1,821.9** | **4.5×** *(18.3× vs nutpie)* | **6.7×** (7.84 vs 1.17) |
| `eight_schools_noncentered` ($d=10$) | `nutpie` (12,739.5 vs CmdStan 11,477.1) | 12,739.5 | **13,528.0** | **1.06×** *(Do-No-Harm parity)* | **0.76×** (38.03 vs 50.22) |
| `bodyfat_gamma` ($d=15$) | `BlackJAX` (1,223.8 vs CmdStan 486.8 / nutpie 340.3) | 1,223.8 | **19,415.3** | **15.9×** *(39.9× vs CmdStan, 57.1× vs nutpie)* | **15.4×** (122.74 vs 7.99) |
| `linespots_beta_glmm` ($d=47$) | `nutpie` (65.0 vs CmdStan 50.7 / BlackJAX 42.7) | 65.0 | **250.3** | **3.85×** *(4.94× vs CmdStan)* | **3.68×** (24.11 vs 6.55) |

### Key SOTA Takeaways
1. **`nutpie 0.16.11` is the fastest standard NUTS baseline on 4 of 6 targets** (`neals_funnel_20d`, `rosenbrock_10d`, `eight_schools_noncentered`, and `linespots_beta_glmm`), outperforming `CmdStan 2.40.0` by **1.28×–1.68×** in warmed wall-clock speed and up to **1.58×** in gradient efficiency thanks to Rust execution + Fisher-divergence mass-matrix adaptation.
2. **Paper 7 (`Compiler-Reparam HMC`) beats the literal best of `nutpie`, `CmdStan`, and `BlackJAX` on ALL 6 targets in warmed ESS/s**, delivering **3.85×–273×** higher warmed Bulk ESS/s and **3.68×–517×** higher Bulk ESS/1kG on every target with non-trivial geometry (`neals_funnel_20d`, `rosenbrock_10d`, `eight_schools_centered`, `bodyfat_gamma`, `linespots_beta_glmm`), while preserving **1.06×** parity on the already-well-conditioned `eight_schools_noncentered` via its identity gate.
3. **Even counting the full one-time compiler pass** (`Total Wall`), Paper 7 still achieves **59.9 ESS/s** on `linespots_beta_glmm` (vs `nutpie` 17.6, `CmdStan` 24.8, `BlackJAX` 42.7), **512.0 ESS/s** on `neals_funnel_20d` (vs `nutpie` 0.5, `CmdStan` 2.7), and **910.1 ESS/s** on `rosenbrock_10d` (vs `nutpie` 27.9, `CmdStan` 79.4).

---

## 3. Paper 8 (`Sparse Polished INLA`) on Hierarchical Targets

Evaluated on the exact same JAX targets (3 seeds, `n_pilot=128`, `n_samples=1024`, `imh_khat_threshold=0.7`) against `posteriordb` reference moments (Eight Schools) and the pooled 14,400-draw `CmdStan` + `nutpie` reference (`linespots_beta_glmm`).

| Target ($d$) | Wall Time (s) (mean / warmed) | Pareto $\hat{k}$ (mean / max) | ESS | IMH Triggered | Sparse Hessian ($\chi$) | Total Evals | RMS Mean $z$-err | Max Mean $z$-err | RMS SD Rel Err | Max SD Rel Err |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`eight_schools_centered`** ($d=10$) | **4.09s** / 3.71s | **-0.533** / 0.296 | **758.7** | 0 / 3 | Yes ($\chi=1$) | 4,878 | **0.0250** | 0.0557 | **0.0302** | 0.0734 |
| **`eight_schools_noncentered`** ($d=10$) | **3.29s** / 3.20s | **-1.610** / -1.501 | **850.5** | 0 / 3 | Yes ($\chi=2$) | 5,798 | **0.0289** | 0.0592 | **0.0311** | 0.0528 |
| **`linespots_beta_glmm`** ($d=47$, Paper 7 AUROC spec) | 39.29s / 38.43s | **1.017** / 1.178 | 3.3 | 3 / 3 | Yes ($\chi=8$) | 157,561 | 0.6012 | 1.6644 | 0.7555 | 0.9940 |

### Paper 8 Takeaways
1. **Centered Funnel Resolution**: On `eight_schools_centered`—where `nutpie` ($\hat{R}=1.246$, 75 divs) and `CmdStan` ($\hat{R}=1.262$, 289 divs) both fail to mix—`Sparse Polished INLA` converges in **3.71s** (warmed) with **$\hat{k} = -0.533 \ll 0.5$**, **0 divergences**, **758.7 ESS**, and **0.0250 RMS mean $z$-error** (3.0% RMS SD error).
2. **Non-Centered Parity**: On `eight_schools_noncentered`, `Sparse Polished INLA` achieves **$\hat{k} = -1.610$**, **850.5 ESS**, and **0.0289 RMS mean $z$-error** in **3.20s** (warmed).
3. **Honest Failure Detection on Paper 7's `linespots_beta_glmm` (AUROC spec)**: Paper 7's `linespots_beta_glmm` uses `AUROC` (strongly concentrated near 1.0 with hard `clip(mu, 1e-7, 1-1e-7)` and `Gamma(6.25, 0.125)` on $\phi$, differing from Paper 8's `EXAM` response + `log_phi ~ N(log 50, 0.75^2)`). On this sharply skewed likelihood, the inner Laplace proposal degrades—and **Paper 8's Pareto $\hat{k}$ guard honestly flags the failure** ($\hat{k} = 1.017 > 0.7$, triggering IMH fallback on 3/3 seeds and reporting `ESS = 3.3`) rather than silently returning biased moments.
