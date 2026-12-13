# Numenomics research papers

[Read the published builds](https://numenomics-papers.m0hawk.workers.dev) or [explore the interactive samplers](https://numenomics-mcmc-viz.m0hawk.workers.dev). These are working manuscripts and technical notes. Venue names indicate possible submission destinations.

## Cascade working drafts

[**Cascade for budgeted posterior inference**](15-cascade/manuscript/main.typ) describes the ensemble route, the conditions under which a pilot may choose a proposal, and the limits of the archived evidence. The [reproduction guide](15-cascade/README.md) rebuilds the results table and PDF.

[**Coupled final moves for a fitted posterior proposal**](15-cascade/manuscript/coupled.typ) studies how to coordinate the final proposals in Cascade vNext. The note derives a variance bound before acceptance, gives a counterexample after acceptance and reports a matched comparison on the public APIN development panel.

[**A Two-Phase Posterior Engine with Split-Reference Evaluation**](16-sota-posterior-engine/manuscript/main.typ) specifies the degenerate-parameter L1 to L4 composition (discovery, transport, bridge, readout), the `apin` split-reference referee, and the paired bake-off table driven by [`bakeoff_pending.json`](16-sota-posterior-engine/manuscript/bakeoff_pending.json). Both manuscripts are included in the public HTML5 + PDF build (`scripts/build_site.py`).

## Manuscript index

### Theory and certification

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 05 | `05-crown-os-star/` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/05-crown-os-star.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/05-crown-os-star.pdf) |
| 09 | `09-stein-sos-moments/` | Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/09-stein-sos-moments.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/09-stein-sos-moments.pdf) |
| 12 | `12-aegis-amortized-exact/` | Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison *(Layer-4 split; full 4-layer v1 draft preserved in git history)* | NeurIPS / ICML / JMLR | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/12-aegis-amortized-exact.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/12-aegis-amortized-exact.pdf) |
| 14 | `14-psis-hurwitz-concentration/` | Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling | Annals of Statistics / JMLR / Bayesian Analysis | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/14-psis-hurwitz-concentration.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/14-psis-hurwitz-concentration.pdf) |
| 15 | `15-cascade/` | Cascade for Budgeted Posterior Inference (+ coupled final-moves note) | Working Draft | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/15-cascade.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/15-cascade.pdf) |
| 16 | `16-sota-posterior-engine/` | A Two-Phase Posterior Engine with Split-Reference Evaluation (Flagship) | Working Preprint | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/16-sota-posterior-engine.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/16-sota-posterior-engine.pdf) |

### Methods and applications

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01-jet-sheaf-atlas/` | Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling *(v1 sheaf draft preserved in git history)* | Statistics & Computing / JCGS / SIAM SISC | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/01-jet-sheaf-atlas.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/01-jet-sheaf-atlas.pdf) |
| 02 | `02-spatial-jit-km/` | Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC *(v1 3-tier draft preserved in git history)* | SIAM SISC / Statistics & Computing | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/02-spatial-jit-km.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/02-spatial-jit-km.pdf) |
| 06 | `06-fep-model-graph/` | FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference | Bayesian Analysis / JCGS | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/06-fep-model-graph.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/06-fep-model-graph.pdf) |
| 07 | `07-compiler-reparam-hmc/` | White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo | Statistics & Computing / Workshop | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/07-compiler-reparam-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/07-compiler-reparam-hmc.pdf) |
| 08 | `08-polished-blackbox-inla/` | Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization | Bayesian Analysis / JCGS | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/08-polished-blackbox-inla.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/08-polished-blackbox-inla.pdf) |
| 10 | `10-coalescence-unbiased-hmc/` | Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo | Statistics & Computing / BayesComp | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/10-coalescence-unbiased-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/10-coalescence-unbiased-hmc.pdf) |
| 13 | `13-single-pass-genbayes/` | Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges | Computational Statistics / Workshop | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/13-single-pass-genbayes.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/13-single-pass-genbayes.pdf) |

### Technical notes and blog drafts

Each directory preserves the original manuscript, a shorter technical note and a blog draft.

| # | Directory | Working Title | Blog Draft | Read |
| :-: | :--- | :--- | :--- | :--- |
| 03 | `03-bayes-afl/` | Fuzzing Bayesian Samplers with Invertible Pushforward ASTs | [`blog/post.md`](03-bayes-afl/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/03-bayes-afl.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/03-bayes-afl.pdf) |
| 04 | `04-levy-curl-transport/` | Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges | [`blog/post.md`](04-levy-curl-transport/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/04-levy-curl-transport.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/04-levy-curl-transport.pdf) |
| 11 | `11-speculative-parallel-hmc/` | Speculative Parallel-in-Time HMC on a T4 GPU | [`blog/post.md`](11-speculative-parallel-hmc/blog/post.md) | [HTML](https://numenomics-papers.m0hawk.workers.dev/html/11-speculative-parallel-hmc.html) · [PDF](https://numenomics-papers.m0hawk.workers.dev/pdfs/11-speculative-parallel-hmc.pdf) |

## Architecture

16 manuscript directories (`01` to `16`) are compiled in the public build and share the following layout.

- `manuscript/`: Typst source (`main.typ`), BibTeX (`references.bib`), and preserved v1 archives where refocused or cut. Typeset via `shared/typst/paper.typ`.
- `blog/`: Markdown drafts (`post.md`) for technical notes.
- `code/R/`: R scripts for statistical diagnostics, summary tables (emitting Typst fragments), and publication-grade vector figures (`ggplot2`).
- `code/python/`: JAX/Python algorithm implementations and benchmark runners borrowing targets, gates, and metrics from `harlequin/shared/` and `apin/models/`.
- `literature/`: Structured literature reviews and verified citations.
- `results/`: Immutable benchmark outputs (`.csv` / `.json`) and generated figures/tables consumed by `manuscript/main.typ`.

## Quickstart

```bash
# Compile all 16 manuscripts to PDF + HTML5 site
python3 scripts/build_site.py

# Compile all manuscripts to PDF only
make pdf

# Build a single paper
make -C 05-crown-os-star pdf

# Run a benchmark script on a quiet Google Colab runtime
./shared/colab/run_colab_bench.sh 05-crown-os-star/code/python/run_bench.py 05-crown-os-star/results/colab.log --gpu T4
```
