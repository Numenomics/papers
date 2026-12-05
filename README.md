# Numenomics Research Papers

Private working repository for manuscripts, reproducible benchmarks, literature reviews, and R statistical analysis originating from the `harlequin` and `apin` Bayesian inference workbenches.

**Compiled PDFs (auto-built in CI, zero binaries in git):** https://numenomics-papers.m0hawk.workers.dev

## Portfolio

| Directory | Harlequin IDs | Working Title | Target Venues | Read |
| :--- | :--- | :--- | :--- | :--- |
| `01-jet-sheaf-atlas/` | `#77` + `#79` | Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/01-jet-sheaf-atlas.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/01-jet-sheaf-atlas.pdf) |
| `02-spatial-jit-km/` | `#105` + `#84` + `#20` | Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC | NeurIPS / ICML / SIAM SISC | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/02-spatial-jit-km.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/02-spatial-jit-km.pdf) |
| `03-bayes-afl/` | `#108` (+ `#102`) | Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference | NeurIPS / ICML / Bayesian Analysis | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/03-bayes-afl.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/03-bayes-afl.pdf) |
| `04-levy-curl-transport/` | `#98` + `#86` (+ `#56`, `#80`) | Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges | ICML / ICLR / NeurIPS | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/04-levy-curl-transport.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/04-levy-curl-transport.pdf) |
| `05-crown-os-star/` | `#109` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/05-crown-os-star.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/05-crown-os-star.pdf) |
| `06-fep-model-graph/` | `#110` (+ `#104`) | FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes | NeurIPS / ICML / Bayesian Analysis | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/06-fep-model-graph.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/06-fep-model-graph.pdf) |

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
