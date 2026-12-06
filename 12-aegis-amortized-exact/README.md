# Paper 12: Aegis-ABI: Certified, Prior-Disentangled, Self-Healing Amortized Bayesian Inference

This directory contains the reproducible codebase, GPU benchmark suite, R statistical analysis pipeline, vector figures, Typst tables, and publication manuscript for **Aegis-ABI**.

## Directory Structure

- `code/python/aegis_abi/`: Modular Python implementation of all four Aegis-ABI layers (`diagnostics.py`, `hodge.py`, `calibrator.py`, `priors.py`) and unit tests (`code/python/tests/test_aegis_abi.py`).
- `code/python/bench_gpu_exp1.py`: NVIDIA T4 GPU benchmark for Experiment 1 (imports/embeds `diagnostics.py`, `calibrator.py`, and `hodge.py`; runs the 5-task unified gauntlet: ID amortized inference, 12-setting / 11-distinct-prior zero-retrain sensitivity and PSIS-LOO on tractable and intractable simulators, Global SBC Illusion and local certification, 250-dataset self-healing misspecification gauntlet, and $K=5$ cycle-consistent model comparison).
- `code/python/bench_gpu_exp2.py`: NVIDIA T4 GPU benchmark for Experiment 2 (imports/embeds `diagnostics.py`; runs Program-Conditioned PFN zero-shot generalization across 4 likelihood families, 5 repeats per edit, and held-out dimension $p=7$).
- `code/python/parse_gpu_results.py`: Extracts structured JSON and tidy CSV datasets from GPU benchmark logs into `results/`.
- `code/R/analyze.R`: Generates 5 vector SVG/PDF figures (`results/figures/`) and 7 Typst tables (`results/tables/`) using the shared plotting and table utilities.
- `manuscript/main.typ`, `manuscript/references.bib`, `manuscript/main.pdf`: Typst manuscript, verified BibTeX bibliography, and compiled PDF.

## Tested Environment

- **GPU Benchmarks (Colab NVIDIA T4):** JAX `0.11.1`, BlackJAX `1.7.1`, Optax, NumPy, SciPy (auto-installed via `_ensure_packages()` when absent on a fresh Colab VM).
- **Local Unit Tests & Parsing:** Python `3.13.16` (tested with `numpy 2.5.5`, `scipy 1.18.1`, `pytest 9.2.0`; pass `PYTHON=/path/to/venv/bin/python` to `make test` if `pytest`/`numpy`/`scipy` live in a virtual environment).
- **Statistical Analysis & Figures:** R `4.6.1` with `ggplot2`, `dplyr`, `tidyr`, `readr`, `jsonlite`, `scales`, `gridExtra`, and `grid`.
- **Manuscript Build:** Typst `0.15.1`.

## Reproducing

```bash
# Run unit tests (override PYTHON if using a virtual environment)
make test PYTHON=/path/to/python

# Run GPU experiments on Colab T4 and parse outputs
make bench

# Regenerate R figures, Typst tables, and PDF manuscript
make all

# Compile HTML5 version
make html
```
