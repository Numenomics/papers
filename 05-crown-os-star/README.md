# Paper 05 · CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling

An affine upper bound on a log likelihood shifts the mean of a Gaussian proposal inside each box. The Python sampler partitions a finite core and samples the exterior by the first coordinate that leaves it. Given sound bounds and exact arithmetic, rejection produces independent posterior draws with mean proposal count $U_{\mathrm{tot}}/Z$ per draw. A finite batch can accept none.

The [manuscript](manuscript/main.typ) gives the algorithm and proofs. The [code](code/) contains the Python experiments and R analysis. The [results](results/) include the archived measurements, figures and tables. The Markdown notes in `literature/*.md` have been removed. Only BibTeX files remain in [literature](literature/).

## Reading the results

The [JAX sampler](code/python/crown_os_star.py) searches for a partition and samples in float64. Its acceptance rates are empirical. The [NumPy verifier](code/python/certified_ieee754.py) recomputes evidence bounds for selected partitions. It assumes outward interval operations, four-ULP bounds on host transcendental functions and valid model inputs and ceilings. These checks do not certify the random draws.

The [6D regression comparison](results/sota_posteriordb.csv) used 64 boxes after QR standardization and gave 98.6% acceptance and a float64 width of 0.0469 nats. The [outward-rounded check](results/ieee754_cert_results.csv) used 128 boxes and gave 0.0476 nats. It took the QR factors and padded ceiling as inputs. The archived core and comparison runs used a different sampler version from the one included here.

## Reproduction

Run the commands from this directory. With Typst installed, build the PDF from the archived tables and figures with

```bash
make pdf
```

The Python checks need JAX, NumPy and BlackJAX. The 50-digit cross-check also needs mpmath. The reported experiments used JAX 0.12.1. Run the numerical regressions and cross-check with

```bash
python code/python/test_all_regressions.py
python code/python/verify_mpmath_crosscheck.py
```

To rerun the core benchmarks and regenerate the figures, tables and PDF, use

```bash
make bench
make all
```

The benchmark replaces `bench_results.csv`, `convergence_results.csv` and `bench_summary.json` in [results](results/). The [R analysis](code/R/analyze.R) uses ggplot2, dplyr, tidyr, readr, jsonlite and scales. It also reads archived results from the other suites, which the core benchmark leaves untouched.

The [Python drivers](code/python/) cover BlackJAX comparisons, outward checks, hierarchical models, factorial ablations, concentrated targets and the inverse hyperbolic sine transformation.
