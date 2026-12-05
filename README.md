# Numenomics Research Papers

Private working repository for manuscripts, reproducible benchmarks, literature reviews, and R statistical analysis originating from the `harlequin` and `apin` Bayesian inference workbenches.

## Portfolio

| Directory | Harlequin IDs | Working Title | Target Venues |
| :--- | :--- | :--- | :--- |
| `01-jet-sheaf-atlas/` | `#77` + `#79` | Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases | NeurIPS / ICML / JMLR |
| `02-spatial-jit-km/` | `#105` + `#84` + `#20` | Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC | NeurIPS / ICML / SIAM SISC |
| `03-bayes-afl/` | `#108` (+ `#102`) | Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference | NeurIPS / ICML / Bayesian Analysis |
| `04-levy-curl-transport/` | `#98` + `#86` (+ `#56`, `#80`) | Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges | ICML / ICLR / NeurIPS |
| `05-crown-os-star/` | `#109` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | NeurIPS / ICML / JMLR |
| `06-fep-model-graph/` | `#110` (+ `#104`) | FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes | NeurIPS / ICML / Bayesian Analysis |

## Architecture

Each paper lives in its own top-level subdirectory split cleanly into:

- `manuscript/` — Typst source (`main.typ`) and verified BibTeX (`references.bib`). Typeset via `shared/typst/paper.typ`.
- `code/R/` — R scripts for statistical diagnostics, summary tables (emitting Typst fragments), and publication-grade vector figures (`ggplot2`).
- `code/python/` — JAX/Python algorithm implementations and benchmark runners borrowing targets, gates, and metrics from `harlequin/shared/` and `apin/models/`.
- `literature/` — Structured literature reviews and verified citations.
- `results/` — Immutable benchmark outputs (`.csv` / `.json`) and generated figures/tables consumed by `manuscript/main.typ`.

Separating heavy MCMC/JAX benchmarks from R analysis and Typst typesetting keeps manuscript compilation under a second while preserving full end-to-end reproducibility.

## Quickstart

```bash
# Compile all 4 manuscripts to PDF
make pdf

# Run R analysis (figures + Typst tables) for all papers
make analyze

# Build a single paper
make -C 01-jet-sheaf-atlas pdf

# Run a benchmark script on a quiet Google Colab runtime
./shared/colab/run_colab_bench.sh 01-jet-sheaf-atlas/code/python/run_bench.py 01-jet-sheaf-atlas/results/
```
