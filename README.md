# Numenomics Research Papers

Private working repository for manuscripts, reproducible benchmarks, literature reviews, R statistical analysis, and technical blog cuts originating from the `harlequin`, `apin`, and `numenomics` Bayesian inference workbenches.

**Compiled PDFs & HTML5 Reader (auto-built in CI, zero binaries in git):** https://numenomics-papers.m0hawk.workers.dev

**Interactive sampler atlas (the papers' samplers running live on 2D posteriors, beside NUTS):** https://numenomics-mcmc-viz.m0hawk.workers.dev ([source](https://github.com/Numenomics/harlequin/tree/main/atlas))

## Tiered Portfolio

### Tier 1 — Flagship Top-Venue Papers

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 05 | `05-crown-os-star/` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/05-crown-os-star.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/05-crown-os-star.pdf) |
| 09 | `09-stein-sos-moments/` | Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/09-stein-sos-moments.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/09-stein-sos-moments.pdf) |
| 12 | `12-aegis-amortized-exact/` | Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison *(Layer-4 split; full 4-layer draft archived at `manuscript/aegis_full_v1_archive.typ`)* | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/12-aegis-amortized-exact.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/12-aegis-amortized-exact.pdf) |
| 14 | `14-psis-hurwitz-concentration/` | Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling | Annals of Statistics / JMLR / Bayesian Analysis | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/14-psis-hurwitz-concentration.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/14-psis-hurwitz-concentration.pdf) |

### Tier 2 — Specialized-Journal & Workshop Papers

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01-jet-sheaf-atlas/` | Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling *(v1 sheaf draft archived at `manuscript/v1_sheaf_archive.typ`)* | Statistics & Computing / JCGS / SIAM SISC | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/01-jet-sheaf-atlas.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/01-jet-sheaf-atlas.pdf) |
| 02 | `02-spatial-jit-km/` | Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov–Magnus HMC *(v1 3-tier draft archived at `manuscript/v1_spatial_jit_archive.typ`)* | SIAM SISC / Statistics & Computing | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/02-spatial-jit-km.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/02-spatial-jit-km.pdf) |
| 06 | `06-fep-model-graph/` | FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference | Bayesian Analysis / JCGS | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/06-fep-model-graph.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/06-fep-model-graph.pdf) |
| 07 | `07-compiler-reparam-hmc/` | White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo | Statistics & Computing / Workshop | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/07-compiler-reparam-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/07-compiler-reparam-hmc.pdf) |
| 08 | `08-polished-blackbox-inla/` | Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization | Bayesian Analysis / JCGS | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/08-polished-blackbox-inla.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/08-polished-blackbox-inla.pdf) |
| 10 | `10-coalescence-unbiased-hmc/` | Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo | Statistics & Computing / BayesComp | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/10-coalescence-unbiased-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/10-coalescence-unbiased-hmc.pdf) |
| 13 | `13-single-pass-genbayes/` | Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges | Computational Statistics / Workshop | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/13-single-pass-genbayes.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/13-single-pass-genbayes.pdf) |

### Tier 3 — Cut Technical Notes & Blog Drafts

Demoted from full-paper track after controlled ablations; each directory preserves the untouched original manuscript at `manuscript/full_paper_v1.typ`, compiles a lean technical note at `manuscript/main.typ`, and includes a ready-to-publish Markdown draft at `blog/post.md`.

| # | Directory | Working Title | Blog Draft | Read |
| :-: | :--- | :--- | :--- | :--- |
| 03 | `03-bayes-afl/` | Fuzzing Bayesian Samplers with Invertible Pushforward ASTs | [`blog/post.md`](03-bayes-afl/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/03-bayes-afl.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/03-bayes-afl.pdf) |
| 04 | `04-levy-curl-transport/` | Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges | [`blog/post.md`](04-levy-curl-transport/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/04-levy-curl-transport.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/04-levy-curl-transport.pdf) |
| 11 | `11-speculative-parallel-hmc/` | Speculative Parallel-in-Time HMC on a T4 GPU | [`blog/post.md`](11-speculative-parallel-hmc/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/11-speculative-parallel-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/11-speculative-parallel-hmc.pdf) |

## Architecture

Each paper lives in its own top-level subdirectory split cleanly into:

- `manuscript/` — Typst source (`main.typ`), verified BibTeX (`references.bib`), and preserved v1 archives where refocused or cut. Typeset via `shared/typst/paper.typ`.
- `blog/` — Ready-to-publish Markdown drafts (`post.md`) for Tier-3 technical notes.
- `code/R/` — R scripts for statistical diagnostics, summary tables (emitting Typst fragments), and publication-grade vector figures (`ggplot2`).
- `code/python/` — JAX/Python algorithm implementations and benchmark runners borrowing targets, gates, and metrics from `harlequin/shared/` and `apin/models/`.
- `literature/` — Structured literature reviews and verified citations.
- `results/` — Immutable benchmark outputs (`.csv` / `.json`) and generated figures/tables consumed by `manuscript/main.typ`.

## Quickstart

```bash
# Compile all 14 manuscripts to PDF + HTML5 site
python3 scripts/build_site.py

# Compile all 14 manuscripts to PDF only
make pdf

# Build a single paper
make -C 05-crown-os-star pdf

# Run a benchmark script on a quiet Google Colab runtime
./shared/colab/run_colab_bench.sh 05-crown-os-star/code/python/run_bench.py 05-crown-os-star/results/colab.log --gpu T4
```
