# Paper 11: Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo

Implementation, unit tests, GPU benchmark suite, statistical analysis, and Typst manuscript.

## Structure

- `code/python/bench_colab_gpu.py`: Canonical self-contained NVIDIA T4 GPU benchmark suite and JAX kernel implementation covering 6 models (real UCI Forest Covertype at $N=200{,}000$, large-$N$ Logistic Regression, non-Gaussian Curved Student-$t$, smooth unclipped Hierarchical Poisson GLMM, non-convex 2-layer Bayesian MLP, and smooth unclipped `posteriordb` 8-Schools NCP), depth/lookahead scaling, batch-weighted matched-window prefix-survival stress testing, conditional baseline batch-cost transfer validation, and lossless chain-indexed draw/flag export (`results/draws/*.npz`).
- `code/python/speculative_hmc.py`: Public library re-exporting the exact canonical kernels, proper target densities, and scale-invariant uncapped Vehtari et al. (2021) multi-chain diagnostics from `bench_colab_gpu.py` (single source of truth, zero kernel duplication).
- `code/python/test_speculative_hmc.py`: `pytest` verification suite testing the exact timed kernels and target densities: leapfrog involution and unit Jacobian, unclipped 8-Schools NCP and Poisson GLMM tails against SciPy plus exact `jax.grad` and `jax.hessian` checks against centered finite differences at zero initializations, GEMM-batched `log_prob_batch` parity, exact `0.00e+00` float64 coupling under matched arithmetic (including terminal partial-batch truncation), dense-draft batched matvec float64 rounding tolerance ($\le 10^{-14}$ with exact flag agreement), an empirical non-Gaussian banana moment check from dispersed starts (complementing the mathematical detailed-balance proof in Lemma 1), Peskun dominance over Delayed-Acceptance HMC, Proposition 1 analytic counterexample and frozen recovery, Theorem 2 batch-weighted multi-chain prefix-survival identity, and scale-invariant uncapped diagnostics (positive and antithetic AR(1), tied ranks, $10^{-10}$ rescaling, and stuck-chain $\hat{R}=\infty$).
- `code/python/extract_results.py`: Parses the Colab GPU log into `results/gpu_bench_results.json` and tidy CSV tables (`results/*.csv`), complementing the lossless compressed float32 draw and flag archives in `results/draws/*.npz`.
- `code/R/analyze.R`: Produces 4 publication vector figures (`results/figures/*.svg`, `*.pdf`) and 5 Typst tables (`results/tables/*.typ`).
- `manuscript/main.typ` & `manuscript/references.bib`: Typst manuscript with complete proofs and verified references.

## Reproducibility

From `papers/11-speculative-parallel-hmc/`:

```bash
# 1. Run exactness & theory unit tests locally against the exact timed kernels
make test

# 2. Run real NVIDIA T4 GPU benchmarks on Google Colab
# Note: bench_colab_gpu.py writes `gpu_bench_draws.tar` on the ephemeral Colab VM
# alongside printing the delimited JSON log to stdout. To retrieve a fresh draw archive
# paired with the new manifest before the VM releases, run inside an interactive/attached
# Colab session (or pass `--keep` / copy `/content/gpu_bench_draws.tar` via `colab pull`),
# unpack it into `results/draws/`, and verify SHA-256 hashes against `results/gpu_bench_results.json`:
make bench
python3 code/python/extract_results.py
# tar -xf gpu_bench_draws.tar -C results/draws/

# 3. Generate R figures, Typst tables, and compile PDF
make all
```
