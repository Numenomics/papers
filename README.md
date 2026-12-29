# Numenomics research papers

[Read the published builds](https://papers.numenomics.com), [explore the interactive samplers](https://atlas.numenomics.com), or review the append-only [`HISTORY.md`](HISTORY.md) log (releases, statement-preserving fixes, archived/superseded drafts, Lean 4 formalization coverage, and open provenance items from [`#4`](https://github.com/Numenomics/papers/issues/4)). Not every directory in this repository is intended for journal submission; manuscripts are organized into four maturity tiers on both this page and the live site.

## Manuscripts (8)

Peer-review candidates with audited mathematics, verified code, and explicit failure boundaries.

| # | Directory | Working Title | Target Venues | Read |
| :-: | :--- | :--- | :--- | :--- |
| 27 | `27-verified-fp64-ppl-kernels/` | Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation | Working Preprint | [HTML](https://papers.numenomics.com/html/27-verified-fp64-ppl-kernels.html) · [PDF](https://papers.numenomics.com/pdfs/27-verified-fp64-ppl-kernels.pdf) |
| 26 | `26-spectral-neck-pencils/` | Spectral Neck Pencils and Neck-Mass Discrimination: Affine-Invariant Black-Box Discovery of Scale Funnels without Prior–Likelihood Confusion | Working Preprint | [HTML](https://papers.numenomics.com/html/26-spectral-neck-pencils.html) · [PDF](https://papers.numenomics.com/pdfs/26-spectral-neck-pencils.pdf) |
| 25 | `25-proof-carrying-ppl/` | Proof-Carrying Compilation for Probabilistic Programming: Exact Measure-Preserving Structural Passes with Minimal-TCB Certificate Replay | Working Preprint | [HTML](https://papers.numenomics.com/html/25-proof-carrying-ppl.html) · [PDF](https://papers.numenomics.com/pdfs/25-proof-carrying-ppl.pdf) |
| 23 | `23-cascade/` | Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo | JCGS / JMLR / Bayesian Analysis | [HTML](https://papers.numenomics.com/html/23-cascade.html) · [PDF](https://papers.numenomics.com/pdfs/23-cascade.pdf) |
| 18 | `18-split-reference-evaluation/` | Split-Reference Risk Estimation, Formal Auditing, and Adversarial Evaluation of Posterior Samplers | JCGS / Statistics & Computing | [HTML](https://papers.numenomics.com/html/18-split-reference-evaluation.html) · [PDF](https://papers.numenomics.com/pdfs/18-split-reference-evaluation.pdf) |
| 14 | `14-psis-hurwitz-concentration/` | Midpoint Bias and Clipping in Pareto-Smoothed Importance Sampling | JMLR / Bayesian Analysis | [HTML](https://papers.numenomics.com/html/14-psis-hurwitz-concentration.html) · [PDF](https://papers.numenomics.com/pdfs/14-psis-hurwitz-concentration.pdf) |
| 06 | `06-fep-model-graph/` | Estimating and Checking Bayes Factors on a Graph | Bayesian Analysis / JCGS | [HTML](https://papers.numenomics.com/html/06-fep-model-graph.html) · [PDF](https://papers.numenomics.com/pdfs/06-fep-model-graph.pdf) |
| 09 | `09-stein-sos-moments/` | Sampling-Free Certified Global Posterior Expectations via Stein-Constrained Moment-SOS Hierarchies | SIAM/ASA JUQ / Statistics & Computing | [HTML](https://papers.numenomics.com/html/09-stein-sos-moments.html) · [PDF](https://papers.numenomics.com/pdfs/09-stein-sos-moments.pdf) |

## In Progress (7)

Promising methods and working preprints awaiting human proof audit, editorial review, or baseline comparisons before submission.

| # | Directory | Working Title | Open Gate | Read |
| :-: | :--- | :--- | :--- | :--- |
| 22 | `22-posterior-batch-selection/` | Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion | Working preprint (*Annals of Statistics* / *JRSS-B*); pending human proof review and local Lean rebuild | [HTML](https://papers.numenomics.com/html/22-posterior-batch-selection.html) · [PDF](https://papers.numenomics.com/pdfs/22-posterior-batch-selection.pdf) |
| 21 | `21-bridge-minimax/` | Minimax Optimality of Bridge Sampling under Adaptive Allocation | Working preprint (*Annals of Statistics* / *Biometrika*); pending human proof review of adaptive Markov bound | [HTML](https://papers.numenomics.com/html/21-bridge-minimax.html) · [PDF](https://papers.numenomics.com/pdfs/21-bridge-minimax.pdf) |
| 20 | `20-quantitative-sbc/` | What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration | Working preprint (*JRSS-B* / *JASA*); pending human proof review | [HTML](https://papers.numenomics.com/html/20-quantitative-sbc.html) · [PDF](https://papers.numenomics.com/pdfs/20-quantitative-sbc.pdf) |
| 19 | `19-product-pinsker/` | Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence | Working preprint (*IEEE TIT* / *Bernoulli*); conditional on Lebedev (`2612.24469v1`), pending human proof review and local Lean rebuild | [HTML](https://papers.numenomics.com/html/19-product-pinsker.html) · [PDF](https://papers.numenomics.com/pdfs/19-product-pinsker.pdf) |
| 17 | `17-epistemic-pfn/` | Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks | Working preprint; pending full editorial audit | [HTML](https://papers.numenomics.com/html/17-epistemic-pfn.html) · [PDF](https://papers.numenomics.com/pdfs/17-epistemic-pfn.pdf) |
| 05 | `05-crown-os-star/` | CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling | End-to-end outward-rounded constants and A\* baseline | [HTML](https://papers.numenomics.com/html/05-crown-os-star.html) · [PDF](https://papers.numenomics.com/pdfs/05-crown-os-star.pdf) |
| 13 | `13-single-pass-genbayes/` | Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges | Asymptotic inverse-covariance repair and SMC/bootstrap calibration baselines | [HTML](https://papers.numenomics.com/html/13-single-pass-genbayes.html) · [PDF](https://papers.numenomics.com/pdfs/13-single-pass-genbayes.pdf) |

## Technical Notes (6)

Focused empirical studies, negative results, and engineering reports not intended as journal submissions.

| # | Directory | Working Title | Type | Read |
| :-: | :--- | :--- | :--- | :--- |
| 24 | `24-numenomics-methodology-report/` | Proof-First, Zero-Trust, Human-Steered: Transferable Practices from Agent-Assisted Scientific Software Research | Technical report / [`blog/tech_report.md`](24-numenomics-methodology-report/blog/tech_report.md) | [HTML](https://papers.numenomics.com/html/24-numenomics-methodology-report.html) · [PDF](https://papers.numenomics.com/pdfs/24-numenomics-methodology-report.pdf) |
| 15 | `15-cascade/` | Cascade for Budgeted Posterior Inference (+ [Coupled Final Moves](15-cascade/manuscript/coupled.typ)) | Engineering report & short note | [HTML](https://papers.numenomics.com/html/15-cascade.html) · [PDF](https://papers.numenomics.com/pdfs/15-cascade.pdf) |
| 07 | `07-compiler-reparam-hmc/` | White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo | Prototype study | [HTML](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/07-compiler-reparam-hmc.pdf) |
| 03 | `03-bayes-afl/` | Fuzzing Bayesian Samplers with Invertible Pushforward ASTs | Tooling note / [`blog/post.md`](03-bayes-afl/blog/post.md) | [HTML](https://papers.numenomics.com/html/03-bayes-afl.html) · [PDF](https://papers.numenomics.com/pdfs/03-bayes-afl.pdf) |
| 04 | `04-levy-curl-transport/` | Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges | Negative-result note / [`blog/post.md`](04-levy-curl-transport/blog/post.md) | [HTML](https://papers.numenomics.com/html/04-levy-curl-transport.html) · [PDF](https://papers.numenomics.com/pdfs/04-levy-curl-transport.pdf) |
| 11 | `11-speculative-parallel-hmc/` | Speculative Parallel-in-Time HMC on a T4 GPU | Systems note / [`blog/post.md`](11-speculative-parallel-hmc/blog/post.md) | [HTML](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/11-speculative-parallel-hmc.pdf) |

## Archive (6)

Superseded, absorbed, or shelved working drafts preserved for provenance and reproducibility.

| # | Directory | Working Title | Disposition | Read |
| :-: | :--- | :--- | :--- | :--- |
| 16 | `16-sota-posterior-engine/` | A Two-Phase Posterior Engine with Split-Reference Evaluation | Held snapshot; evaluation extracted to Paper 18 | [HTML](https://papers.numenomics.com/html/16-sota-posterior-engine.html) · [PDF](https://papers.numenomics.com/pdfs/16-sota-posterior-engine.pdf) |
| 12 | `12-aegis-amortized-exact/` | Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing | Coherent-shift & anchor theory absorbed into Paper 06 | [HTML](https://papers.numenomics.com/html/12-aegis-amortized-exact.html) · [PDF](https://papers.numenomics.com/pdfs/12-aegis-amortized-exact.pdf) |
| 01 | `01-jet-sheaf-atlas/` | Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling | Shelved; inactive pipeline machinery | [HTML](https://papers.numenomics.com/html/01-jet-sheaf-atlas.html) · [PDF](https://papers.numenomics.com/pdfs/01-jet-sheaf-atlas.pdf) |
| 02 | `02-spatial-jit-km/` | Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC | Shelved; single-tier primitives beat cascade | [HTML](https://papers.numenomics.com/html/02-spatial-jit-km.html) · [PDF](https://papers.numenomics.com/pdfs/02-spatial-jit-km.pdf) |
| 08 | `08-polished-blackbox-inla/` | Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization | Shelved; pending R-INLA / TMB / corrected-IL baselines | [HTML](https://papers.numenomics.com/html/08-polished-blackbox-inla.html) · [PDF](https://papers.numenomics.com/pdfs/08-polished-blackbox-inla.pdf) |
| 10 | `10-coalescence-unbiased-hmc/` | Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo | Superseded by censoring analysis in Paper 18 | [HTML](https://papers.numenomics.com/html/10-coalescence-unbiased-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/10-coalescence-unbiased-hmc.pdf) |

## Architecture

Each manuscript directory (`01` to `27`) shares the following layout:

- `versions.json`: The paper's version, tier, status badge, and public changelog.
- `versions/`: Copies of published versions that a later version replaced.
- `manuscript/`: Typst source (`main.typ`), BibTeX (`references.bib`), and preserved v1 archives where refocused or cut. Typeset via `shared/typst/paper.typ`.
- `blog/`: Markdown drafts (`post.md`) for technical notes.
- `code/R/`: R scripts for statistical diagnostics, summary tables (emitting Typst fragments), and publication-grade vector figures (`ggplot2`).
- `code/python/`: JAX/Python algorithm implementations and benchmark runners borrowing targets, gates, and metrics from `harlequin/shared/` and `apin/models/`.
- `literature/`: Structured literature reviews and verified citations.
- `results/`: Immutable benchmark outputs (`.csv` / `.json`) and generated figures/tables consumed by `manuscript/main.typ`.

## Quickstart

```bash
# Compile all 27 manuscripts to PDF + HTML5 tabbed site
python3 scripts/build_site.py

# (assets/ holds the shared Numenomics styles, theme control and brand images)

# Compile all manuscripts to PDF only
make pdf

# Build a single paper
make -C 18-split-reference-evaluation pdf

# Test the version and public text rules
python3 scripts/test_versions.py
```

## Paper versions

The site shows each paper's version, date, and changelog from `<slug>/versions.json`. It never shows `HISTORY.md`, so write `versions.json` for readers: no commits, pull requests, or review notes.

A version is published when it reaches `main`. After that, its content must not change, and its paper must not disappear. The build compiles each current version with a fixed date and compares it with two hashes: `pdf_sha256` for the PDF, and `article_sha256` for the HTML article and its figures. It fails if a manuscript, the shared template, or the Typst release changed a published version. The header, footer, styles, and version history around an article may still change.

| Address | Content |
| :--- | :--- |
| `/html/<slug>.html`, `/pdfs/<slug>.pdf` | Latest version |
| `/versions/<slug>/v2/<slug>-v2.html`, `.pdf` | Version 2, permanently |
| `/versions/<slug>/versions.json` | Changelog and checksums |
| `/changelog.html` | Changes to all papers |

To revise a published paper:

1. Run `python3 scripts/build_site.py --archive <slug>`. This compiles the published version from `origin/main` and copies it to `<slug>/versions/`. You can do this before or after you edit the manuscript.
2. Add the new version at the top of `versions` in `<slug>/versions.json`, set `current`, and leave its two hashes empty. Use `minor` when the claims stay the same and `major` when they change.
3. Add the same version to the "Published Versions" table in `HISTORY.md`, and log the change.
4. Run `python3 scripts/build_site.py --seal` to record the hashes. Run it again after each edit until the version is published.
5. Run `python3 scripts/build_site.py`.

To withdraw or shelve a paper without a new PDF, add a `status` entry with `"artifacts": null` and update `tier` and `status_badge`.

Before you upgrade Typst or change `shared/typst/paper.typ`, archive every paper whose PDF or HTML would change. The site then serves the copies.

The build ends with the checks of `--check`. It fails on private links, local paths, internal review notes, broken internal links, invalid version data, removed papers, and changed PDFs, articles, or figures.

`article_sha256` is the output of `LC_ALL=C; sha256sum article.html figures/* | sha256sum` in a folder under `<slug>/versions/`. Without figures, leave out `figures/*`.
