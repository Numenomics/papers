# Cascade v0.6.1 Engineering Note: Symmetric-Tree AVX2+FMA Kernels, Zero-Allocation Hot Paths, and Build Provenance

This companion note preserves the systems engineering, microbenchmark profiling, and repository provenance details moved out of the main Cascade statistical methodology manuscript.

## 1. Hot-Path Bottlenecks Identified in `v0.6.0`

Single-core profiling of `numenomics@65c0e91` (`v0.6.0`) on a pinned AMD Ryzen 9 5900X core (@ 4.54 GHz) revealed five Rust-side overhead sources independent of Stan Math gradient evaluation:

1. **Zero emitted FMA instructions in inner vector loops.** Strict left-to-right IEEE-754 floating-point summation prevented `rustc` from auto-vectorizing inner products and matrix-vector loops; static disassembly of `v06_profile_bench` showed `0` `vfmadd231pd` instructions.
2. **Per-evaluation heap allocations in `SchurCollapsedTarget`.** Temporary `Vec` allocations occurred inside every reduced evaluation.
3. **Mutex contention in `WhiteBoxFunnelTarget`.** Scratch buffers were guarded by a mutex across evaluation calls.
4. **Redundant primal recomputation in `LocalTape::reverse_grad`.** Reverse-mode scalar tapes recomputed primal values unnecessarily.
5. **Sequential `stanc` subprocess invocation.** Calling `stanc --debug-mir` and `stanc --info` sequentially inflated model-loading latency.

## 2. `v0.6.1` Optimizations (`numenomics@2f33bd3`)

Cascade `v0.6.1` (`2f33bd3`; note that the crate `Cargo.toml` package version remained `0.5.3` while runtime diagnostics emitted `0.6.0`) addresses these bottlenecks with:

- **Runtime-dispatched AVX2+FMA kernels (`numenomics-core::simd`)** with portable four-way scalar fallbacks for `aarch64` and `wasm32`. For vector dot products (`dot`), lengths `n < 4` use a scalar loop; on AVX2+FMA hosts, `n >= 16` accumulates four parallel 256-bit YMM lanes merged in a fixed symmetric reduction tree `((acc0 + acc1) + (acc2 + acc3))`, folds remaining four-element blocks, reduces horizontal lanes `(0+2) + (1+3)` via `hsum256_pd`, and adds scalar tails.
- **Boxed `DenseMetricCache` and fused diagonal leapfrog kick-drift passes.**
- **Lock-free `thread_local!` scratch buffers** (`WhiteBoxScratch`, `SchurScratch`) warmed up ahead of hot loops.
- **Plate-grouped funnel SIMD kernels** (`funnel_plate_forward`, `funnel_plate_vjp`) for contiguous root-only plate children sharing identical parent expressions.
- **Primal-reusing reverse-mode scalar tapes** and concurrent `stanc` startup.

Static disassembly of `v06_profile_bench` increased emitted `vfmadd231pd` instructions from `0` to `4,793`, with `perf stat` reporting IPC `2.96` and branch miss rate `0.54%`.

### Numerical Caveats for Symmetric-Tree Reductions

1. **Signed zero and nonfinite inputs.** Fixed symmetric accumulation guarantees IEEE-754 numeric sign-antisymmetry `dot(-a, b) == -dot(a, b)` for finite nonzero intermediates under round-to-nearest-even, *not* bit-for-bit equality across every input: for $a = (1, -1)$ and $b = (1, 1)$, both sums evaluate to $+0.0$, whose negation $-0.0$ differs in sign bit (handled explicitly in `simd.rs` unit tests), and `NaN` or overflowing inputs behave non-equally.
2. **Not exact floating-point symplectic reversibility.** Eliminating arbitrary SIMD reassociation prevents platform-dependent accumulation drift in inner products, but does *not* guarantee exact floating-point trajectory reversibility of HMC or WALNUTS because rounding still occurs in state additions and external gradient evaluations.

## 3. Single-Core Pinned Microbenchmark and Synthetic End-to-End Timings

All measurements below come from `v06_profile_bench` on a pinned AMD Ryzen 9 5900X core (@ 4.54 GHz), comparing `v0.6.0` (`65c0e91`) against `v0.6.1` (`2f33bd3`) (see `../results/simd_bench_v061.csv` and `../results/fig_simd_speedups.pdf`).

| Benchmark (`v06_profile_bench`) | Dim ($D$) | `v0.6.0` | `v0.6.1` | Speedup |
|---|---:|---:|---:|---:|
| White-box funnel wrapper overhead (diff.) | 244 | 10,186 ns | 312.8 ns | 32.56× |
| `SchurCollapsedTarget` sym-diag eval | 244 | 14,196 ns | 1,315 ns | 10.80× |
| End-to-end `hier_funnel_whitebox` ($4 \times 250$, serial) | 244 | 734.9 ms | 138.6 ms | 5.30× |
| `linalg::solve_upper_t` | 199 | 14,053 ns | 2,747.7 ns | 5.11× |
| `linalg::dot` (symmetric AVX2+FMA tree) | 199 | 39.04 ns | 14.20 ns | 2.75× |
| `linalg::matvec` | 199 | 7,036.6 ns | 2,739.7 ns | 2.57× |
| `LowRankDiagMetric` DPLR ($k=36$) `fit` | 199 | 25.67 ms | 11.06 ms | 2.32× |
| `LowRankDiagMetric` Dense `inv_mass` | 199 | 6,921 ns | 3,032 ns | 2.28× |
| `LowRankDiagMetric` Dense `kinetic_energy` | 199 | 3,900 ns | 1,753 ns | 2.22× |
| `LowRankDiagMetric` DPLR ($k=36$) `inv_mass` | 199 | 2,280 ns | 1,080 ns | 2.11× |
| `linalg::cholesky_in_place` | 244 | 519.41 µs | 289.58 µs | 1.79× |
| End-to-end `sas_ar1_blackbox` Dense ($4 \times 250$, serial) | 100 | 916.4 ms | 643.3 ms | 1.42× |

These pinned single-host timings isolate Rust-side overhead reduction on synthetic serial workloads and do not replace an uncontended multi-peer evaluation of the `v0.6.1` binary.

## 4. Repository, Comparator, and Benchmark Provenance

- **Engine snapshots:** Multi-peer `apin` benchmarks evaluated `numenomics@65c0e91` (`v0.6.0`, release checkout `t3-53812167`, `applied_v06` `plan_id = 026b8728304a120e`), the earlier classical `friends` M3 snapshot (`sota_bakeoff_friends_classic_m3`) evaluated `numenomics@157f436`, and the SIMD/hardening follow-up landed on `numenomics@2f33bd3` (`v0.6.1`).
- **Verification snapshots:** Lean 4 proofs reside in `pudding` (base commit `233d8b1` plus the 54 follow-up public theorems across `AdaptiveWalnutsV06`, `MultiParentFunnelAndBasinV06`, `StructuralPassAndContractV06`, and `SchurCollapseV06`; `pudding/comparator/baseline.json` tracks 14 statement-only comparator specifications totaling 262 statements against `ebad2c086464` and `d2dbe939b7f3`).
- **Rust MIR mutation controls:** `numenomics-kernels/proofs/verify.sh` checks 16 `cargo-anneal` units under Linux `bwrap` ExecSeal Tier 1 and verifies rejection of 17 seeded mutants (`m1..m17`, including `m13..m17` targeting the `v06_schedule` and `v06_checkers` units; `m2` and `m4` test specification/precondition mutations). Miri runs seven discrete-kernel tests in `tests/kernels_miri.rs` (excluding `numenomics-core::simd` AVX2 code).
- **Development notes:** Prior development spot-checks inspected `holdout_skew_anisotropic_64d` (recorded in `PLAN.md`), and the M3 Schur ablation on `friends_meas_error_missing` and `pdb_eight_schools_centered` was recorded prior to the expanded reference pool used in the main `applied_v06` bakeoff.
