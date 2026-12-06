# Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges

Source repository for the manuscript **"Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges"**.

## Directory Structure

- `manuscript/main.typ` — Typst manuscript source (compiles to PDF and HTML5).
- `manuscript/references.bib` — Verified BibTeX bibliography.
- `code/python/models.py` — Simulation regimes, JAX log-densities, and real-world data loaders (`epil.csv`, `boston.csv`).
- `code/python/mbar_bridge.py` — MBAR free-energy solver, Zhang-Stephens PSIS, HC2/Bartlett-HAC/Cluster Path-Sandwich calibration engine, and Theorem 2 anchor schedule.
- `code/python/samplers.py` — BlackJAX NUTS samplers for Standard Bayes, Single-Pass MBAR Bridge, Lyddon-Holmes-Walker (2019), Holmes-Walker (2017), Syring-Martin (2019) GPC, and 5-Fold Nested CV.
- `code/python/run_bench.py` — Full publication benchmark harness (Experiments 1 through 4).
- `code/python/tests/test_mbar_bridge.py` — Unit and mathematical property test suite.
- `code/R/analyze.R` — Publication figure generation (4 vector SVGs + PDFs) and Typst tables.
- `results/` — Raw CSV benchmark outputs, generated Typst tables (`results/tables/`), and vector figures (`results/figures/`).

## Reproducing Results

```bash
# Run unit tests
make test

# Run full benchmark suite (JAX/BlackJAX)
make bench

# Regenerate R figures, Typst tables, and PDF manuscript
make all

# Compile HTML5 version
make html
```
