# Paper 6: FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes (Sheaf Model Selection)

Implementation, benchmarks, statistical analysis, and Typst manuscript for Harlequin Project #110.

## Structure

- `code/python/model_fep_graph.py`: fp64 JAX implementation of conditional Student-t dimension-lifting bridges, sparse 2-edge-connected perturbation graph construction, 3-tier edge estimator router (Direct IS/PSIS, Meng-Wong BAR, Replicated Tempered SMC), weighted Graph Laplacian GLS reconciliation with Sherman-Morrison leave-one-edge-out blame localization, and strict two-phase (`plan_key` / `exec_key`) holonomy refinement.
- `code/python/run_bench.py`: 16-model exact analytical benchmark (10D shared Rosenbrock latent block + nested/non-nested Bayesian regression) and synthetic silent mode-drop fault-localization stress test.
- `code/R/analyze.R`: Generates publication vector figures (`results/figures/*.pdf`, `*.svg`) and Typst tables (`results/tables/*.typ`).
- `manuscript/main.typ`: Typst manuscript using the shared Numenomics academic template.
- `results/`: Raw CSV/JSON benchmark outputs, figures, and generated Typst tables.

## Local Reproducibility

From the `papers/06-fep-model-graph/` directory:

```bash
# 1. Run Python/JAX benchmarks (uses harlequin uv environment)
make bench

# 2. Generate R figures and Typst tables, then compile PDF
make all
```

To compile only the PDF after `results/` is populated:

```bash
make pdf
```

## Google Colab Reproduction

To run the JAX module and benchmark in Google Colab:

```python
!pip install -q jax jaxlib scipy numpy
```

Upload `code/python/model_fep_graph.py`, `code/python/run_bench.py`, and `../shared/python/bench_bridge.py`, then run:

```bash
python code/python/run_bench.py
```
