# Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC

This directory contains the code, benchmark outputs, R analysis scripts, and Typst manuscript for Paper 2 (*Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC*), fusing Harlequin `#105` (Spatial Tracing-JIT), `#84` (Krylov-Magnus Exponential HMC), and `#20` (Mixed-Precision `bf16`-Force / `fp64`-State HMC).

## Directory Layout

- `code/python/spatial_jit_km_hmc.py`: Standalone `fp64`-enabled JAX implementation (`FrozenJITKMPlan`, `make_bf16_grad_u_oracle`, `fast_bf16_integrate`, `eval_fast_path_and_guard`, `build_lanczos_positive_operator`, `krylov_magnus_integrate`, `spatial_jit_km_hmc_step`, `plan_jit_km`, `execute_jit_km`).
- `code/python/run_bench.py`: Benchmark runner comparing Spatial-JIT KM-MP against Standard `fp64` HMC, a 2-Level Reversible Leapfrog baseline, and Pure `bf16`-Force HMC, plus the exact-start stationarity stress test, 3-seed hyperparameter sensitivity sweep, and extreme-stiffness oscillator controls.
- `code/python/diagnostics.py`: Validated rank-normalized split R-hat, bulk-ESS, tail-ESS, and strict JSON serialization.
- `code/python/test_spatial_jit_km.py`: Regression tests for stuck-chain ESS detection, one-step Krylov-Magnus cutoff/reversal accuracy, and finite-precision guard boundaries.
- `code/R/analyze.R`: Generates vector figures (`results/figures/*.svg`, `*.pdf`) and Typst tables (`results/tables/*.typ`).
- `manuscript/main.typ`: Typst manuscript source (compiles to `manuscript/main.pdf`).
- `manuscript/references.bib`: Verified BibTeX bibliography.
- `results/`: Raw CSV/JSON benchmark outputs, vector figures, and auto-generated Typst tables.

## Local Reproduction

Run all commands from the repository root (`papers/02-spatial-jit-km/`):

```bash
# 1. Run the JAX benchmark suite (uses the Harlequin uv environment)
make bench

# 2. Generate figures and Typst tables with R
make analyze

# 3. Compile the Typst manuscript to PDF
make pdf

# Or run analysis + PDF build together:
make all
```

### Software Requirements

- Python 3.11+ with `jax` (`jax_enable_x64=True`), `numpy`, `scipy` (managed via `harlequin/` `uv` environment).
- R 4.2+ with `ggplot2`, `dplyr`, `tidyr`, `readr`, `jsonlite`, `scales`.
- `typst` CLI (0.12+).

## Google Colab Reproduction

To run the kernel and benchmarks in a Google Colab notebook (CPU, GPU, or TPU runtime):

```python
# 1. Clone the repository and install JAX with fp64 enabled
!git clone <repo-url> numenomics
%cd numenomics/papers/02-spatial-jit-km
!pip install -q jax numpy scipy

# 2. Run the benchmark suite (writes results/bench_results.csv and results/bench_summary.json)
!PYTHONPATH=../../harlequin:../shared/python:code/python python code/python/run_bench.py
```

On a GPU or TPU runtime with native `bfloat16` Tensor Core / MXU support, enable `jax_enable_x64=True` before importing `spatial_jit_km_hmc.py` so canonical states and Metropolis-Hastings endpoints stay in `fp64`.
