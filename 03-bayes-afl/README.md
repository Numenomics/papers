# Paper 3: Bayes-AFL — Coverage-Guided Adversarial Fuzzing for Bayesian Inference

Reproducible code, benchmarks, R analysis, and Typst manuscript for **Bayes-AFL** (Harlequin `#108` + `#102` BayesSort).

## Directory Structure

- `code/python/bayes_afl.py`: Constructive pushforward diffeomorphism AST (Tier A), exact analytical gradients, exact latent-space Mode-TVD, Red Hygiene & Oracle Solvability Gate, vectorized inference solvers (Local HMC, Pathfinder IS, Tempered SMC, BayesSort Gen-1/Gen-2), coverage-guided fuzzer, Delta-Shrinking (`ddmin`), and Tier B hierarchical model templates.
- `code/python/run_bench.py`: Reproducible CPU benchmark runner (<60s wall time) producing `results/bench_results.csv`, `results/fuzz_trace.csv`, and `results/bench_summary.json`.
- `code/R/analyze.R`: Generates 3 vector figures (`results/figures/*.svg`, `*.pdf`) and 3 Typst tables (`results/tables/*.typ`).
- `manuscript/main.typ`: Publication-grade Typst manuscript compiling to `manuscript/main.pdf`.
- `manuscript/references.bib`: Verified BibTeX bibliography.

## Reproducing Locally

From the workspace root:

```bash
# 1. Run real Python fuzzing benchmarks (<60s on CPU)
make -C papers/03-bayes-afl bench

# 2. Generate R figures, Typst tables, and compile manuscript/main.pdf
make -C papers/03-bayes-afl all
```

Or step-by-step:

```bash
cd harlequin
uv run python ../papers/03-bayes-afl/code/python/run_bench.py
cd ../papers/03-bayes-afl
Rscript code/R/analyze.R
typst compile --root .. manuscript/main.typ manuscript/main.pdf
```

## Reproducing in Google Colab

1. Clone the repository and install Python dependencies (`numpy`, `scipy`, `jax`):
   ```bash
   pip install -q numpy scipy jax jaxlib
   ```
2. Run the benchmark script directly:
   ```bash
   python papers/03-bayes-afl/code/python/run_bench.py
   ```
3. Inspect `papers/03-bayes-afl/results/bench_summary.json`, `fuzz_trace.csv`, and `bench_results.csv`. To regenerate the figures and PDF in Colab, install R (`ggplot2`, `dplyr`, `tidyr`, `jsonlite`, `scales`, `readr`) and `typst`, then run `make -C papers/03-bayes-afl all`.
