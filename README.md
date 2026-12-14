# Numenomics research papers

[Read the published builds](https://papers.numenomics.com) or [explore the interactive samplers](https://atlas.numenomics.com). These are working manuscripts and technical notes; venue names indicate candidate submission targets.

## Budgeted and two-phase inference drafts

[**Cascade for Budgeted Posterior Inference**](15-cascade/manuscript/main.typ) analyzes pilot-selected proposals and tempering schedules, gives conditions under which pilot selection preserves unbiased normalizing-constant estimation, and evaluates completion and diagnostic behavior across a 24-model benchmark suite. The [local guide](15-cascade/README.md) rebuilds the summary tables and PDF from archived data in `15-cascade/results/`.

[**Coupled final moves for a fitted posterior proposal**](15-cascade/manuscript/coupled.typ) analyzes coordinated final independence-Metropolis proposals using a centered random orthogonal frame, proving a pre-acceptance linear-average variance bound, giving a post-acceptance counterexample, and reporting a paired six-target comparison.

[**A Two-Phase Posterior Engine with Split-Reference Evaluation**](16-sota-posterior-engine/manuscript/main.typ) specifies conditional routing across multi-basin discovery, active-driver conditional transport, multi-chart residual bridging, and stationary readout, together with split-reference cross-product risk estimation and a three-lane CPU/GPU empirical comparison ([`16-sota-posterior-engine/README.md`](16-sota-posterior-engine/README.md)). Because `15-cascade/manuscript/main.typ` includes `coupled.typ`, `scripts/build_site.py` publishes all three drafts under `15-cascade` and `16-sota-posterior-engine`.

## Manuscript index

### Theory and certification

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 05 | `05-crown-os-star/` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | NeurIPS / ICML / JMLR | [HTML](https://papers.numenomics.com/html/05-crown-os-star.html) · [PDF](https://papers.numenomics.com/pdfs/05-crown-os-star.pdf) |
| 09 | `09-stein-sos-moments/` | Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies | NeurIPS / ICML / JMLR | [HTML](https://papers.numenomics.com/html/09-stein-sos-moments.html) · [PDF](https://papers.numenomics.com/pdfs/09-stein-sos-moments.pdf) |
| 12 | `12-aegis-amortized-exact/` | Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison | NeurIPS / ICML / JMLR | [HTML](https://papers.numenomics.com/html/12-aegis-amortized-exact.html) · [PDF](https://papers.numenomics.com/pdfs/12-aegis-amortized-exact.pdf) |
| 14 | `14-psis-hurwitz-concentration/` | Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling | Annals of Statistics / JMLR / Bayesian Analysis | [HTML](https://papers.numenomics.com/html/14-psis-hurwitz-concentration.html) · [PDF](https://papers.numenomics.com/pdfs/14-psis-hurwitz-concentration.pdf) |
| 15 | `15-cascade/` | Cascade for Budgeted Posterior Inference (includes coupled final-moves note) | Working Draft | [HTML](https://papers.numenomics.com/html/15-cascade.html) · [PDF](https://papers.numenomics.com/pdfs/15-cascade.pdf) |
| 16 | `16-sota-posterior-engine/` | A Two-Phase Posterior Engine with Split-Reference Evaluation | Working Preprint | [HTML](https://papers.numenomics.com/html/16-sota-posterior-engine.html) · [PDF](https://papers.numenomics.com/pdfs/16-sota-posterior-engine.pdf) |
| 17 | `17-epistemic-pfn/` | Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks | NeurIPS / ICML / JMLR | [HTML](https://papers.numenomics.com/html/17-epistemic-pfn.html) · [PDF](https://papers.numenomics.com/pdfs/17-epistemic-pfn.pdf) |

### Methods and applications

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01-jet-sheaf-atlas/` | Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling | Statistics & Computing / JCGS / SIAM SISC | [HTML](https://papers.numenomics.com/html/01-jet-sheaf-atlas.html) · [PDF](https://papers.numenomics.com/pdfs/01-jet-sheaf-atlas.pdf) |
| 02 | `02-spatial-jit-km/` | Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC | SIAM SISC / Statistics & Computing | [HTML](https://papers.numenomics.com/html/02-spatial-jit-km.html) · [PDF](https://papers.numenomics.com/pdfs/02-spatial-jit-km.pdf) |
| 06 | `06-fep-model-graph/` | FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference | Bayesian Analysis / JCGS | [HTML](https://papers.numenomics.com/html/06-fep-model-graph.html) · [PDF](https://papers.numenomics.com/pdfs/06-fep-model-graph.pdf) |
| 07 | `07-compiler-reparam-hmc/` | White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo | Statistics & Computing / Workshop | [HTML](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/07-compiler-reparam-hmc.pdf) |
| 08 | `08-polished-blackbox-inla/` | Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization | Bayesian Analysis / JCGS | [HTML](https://papers.numenomics.com/html/08-polished-blackbox-inla.html) · [PDF](https://papers.numenomics.com/pdfs/08-polished-blackbox-inla.pdf) |
| 10 | `10-coalescence-unbiased-hmc/` | Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo | Statistics & Computing / BayesComp | [HTML](https://papers.numenomics.com/html/10-coalescence-unbiased-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/10-coalescence-unbiased-hmc.pdf) |
| 13 | `13-single-pass-genbayes/` | Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges | Computational Statistics / Workshop | [HTML](https://papers.numenomics.com/html/13-single-pass-genbayes.html) · [PDF](https://papers.numenomics.com/pdfs/13-single-pass-genbayes.pdf) |

### Technical notes and blog drafts

Each directory contains a technical note (`manuscript/main.typ`) and a companion blog draft (`blog/post.md`).

| # | Directory | Working Title | Blog Draft | Read |
| :-: | :--- | :--- | :--- | :--- |
| 03 | `03-bayes-afl/` | Fuzzing Bayesian Samplers with Invertible Pushforward ASTs | [`blog/post.md`](03-bayes-afl/blog/post.md) | [HTML](https://papers.numenomics.com/html/03-bayes-afl.html) · [PDF](https://papers.numenomics.com/pdfs/03-bayes-afl.pdf) |
| 04 | `04-levy-curl-transport/` | Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges | [`blog/post.md`](04-levy-curl-transport/blog/post.md) | [HTML](https://papers.numenomics.com/html/04-levy-curl-transport.html) · [PDF](https://papers.numenomics.com/pdfs/04-levy-curl-transport.pdf) |
| 11 | `11-speculative-parallel-hmc/` | Speculative Parallel-in-Time HMC on a T4 GPU | [`blog/post.md`](11-speculative-parallel-hmc/blog/post.md) | [HTML](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/11-speculative-parallel-hmc.pdf) |

## Repository layout

All 17 manuscript directories (`01` to `17`) compile in `scripts/build_site.py` and use a shared directory structure:

- `manuscript/`: Typst source (`main.typ`) and BibTeX bibliographies (`references.bib`), typeset with [`shared/typst/paper.typ`](shared/typst/paper.typ). Earlier refocused drafts remain in git history (or `manuscript/archive_v1_*.typ` where retained).
- `blog/`: Markdown blog drafts (`post.md`) for technical notes (`03`, `04`, `11`).
- `code/R/`: R scripts that compute summary diagnostics, emit Typst table fragments, and plot SVG figures (`ggplot2`).
- `code/python/`: Python and JAX reference implementations and benchmark scripts.
- `literature/`: Supplemental BibTeX files.
- `results/`: Archived benchmark outputs (`.csv`, `.json`) and generated figures and tables included by `manuscript/main.typ`.

Companion open-source repositories provide the [Rust reference engine](https://github.com/Numenomics/numenomics), [mechanized Lean 4 and Anneal/Miri proofs](https://github.com/Numenomics/pudding), [interactive 2D visualizations](https://atlas.numenomics.com), and [continuously updated benchmarks](https://apin.numenomics.com).

## Quickstart

```bash
# Compile all 17 manuscripts to PDF + HTML5 site
python3 scripts/build_site.py

# Compile all manuscripts to PDF only
make pdf

# Build a single paper
make -C 05-crown-os-star pdf

# Run a benchmark script on a Google Colab runtime
./shared/colab/run_colab_bench.sh 05-crown-os-star/code/python/run_bench.py 05-crown-os-star/results/colab.log --gpu T4
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
