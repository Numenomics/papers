# Paper 5: CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling

Reproducibility package for **CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling** (Harlequin #109): Tier 0 finite-time exact i.i.d. Bayesian sampling on unbounded $\mathbb{R}^d$ via backward linear bound propagation over JAX computation graphs (`jaxpr`), closed-form tilted Gaussian box integration, disjoint exterior tail slabs, and certified deterministic evidence enclosures $[\log L_{\text{tot}}, \log U_{\text{tot}}]$.

## Repository layout

- `code/python/crown_os_star.py`: Core fp64 JAX implementation of forward IBP, backward sign-switched CROWN over `jaxpr`, McCormick bilinear relaxations, tail-stable `log_std_normal_interval_prob`, Robert extreme-tail truncated normal sampling, exact exterior tail slabs, monotonic partition refinement, orthogonal pre-whitening $Q$, and certified evidence enclosures.
- `code/python/run_bench.py`: Benchmark suite covering 2D to 12D Bayesian logistic regression, a non-log-concave and nonlinear model zoo (4D 2-mode GMM, 4D Student-$t$ robust regression, 7D tanh and ReLU BNNs), pre-whitening rotation $Q$ ablation ($\rho = 0.85$), and evidence enclosure convergence vs. box count $K$.
- `code/R/analyze.R`: Statistical aggregation, vector figure generation (`.svg` and `.pdf` in `results/figures/`), and Typst table emission (`results/tables/`).
- `manuscript/main.typ`: Typst manuscript source compiling to `manuscript/main.pdf`.
- `results/`: Generated CSV/JSON benchmark outputs, figures, and Typst table fragments.

## Local reproduction

### 1. Run Python benchmarks

From the workspace root (using the `harlequin` `uv` environment with `jax` in `float64`):

```bash
make -C papers/05-crown-os-star bench
```

This writes `results/bench_results.csv`, `results/convergence_results.csv`, and `results/bench_summary.json`, verifying zero soundness violations across every checked proposal.

### 2. Generate figures, Typst tables, and compile PDF

```bash
make -C papers/05-crown-os-star all
```

Requires R (`ggplot2`, `dplyr`, `tidyr`, `readr`, `jsonlite`, `scales`) and `typst`.

## Google Colab quickstart

```python
!pip install -q jax jaxlib scipy numpy
# Upload or clone crown_os_star.py and run_bench.py, then:
!JAX_ENABLE_X64=1 python run_bench.py
```

On a Colab GPU runtime, JAX accelerates batched `vmap` proposal evaluation and backward CROWN passes automatically.
