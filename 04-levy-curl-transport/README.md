# Why subordinated Lévy steps and curl drifts didn't help SMC bridges

[Manuscript](manuscript/main.typ) · [Blog post](blog/post.md)

In a matched experiment on nine 10D targets, capped stable noise reduced absolute log-evidence error in 24 of 72 pairs. Curl did so in 36 of 72. All four variants shared an adaptive Student-$t$ base and partial resampling. Each ran for 24 steps with 1,024 particles and four seeds per target.

On Rosenbrock the combined bridge averaged 12.5% terminal ESS, yet only 6.7% of starting particles had descendants. Its mean log-evidence error was −2.153 nats. The [per-seed results](results/bench_results.csv) include pre-clone diagnostics and ancestry counts alongside terminal weights.

## Code and results

The [JAX bridge](code/python/levy_curl_transport.py) fits a plan, freezes it and uses fresh randomness for execution with conditional Gaussian path weights. The [diagnostics](code/python/local_metrics.py) include weighted sliced $W_1$, mixture responsibilities, Pareto fits with BlackJAX tail selection and quadrature for BLR and eight schools.

- The [main benchmark](code/python/run_bench.py) compares eight variants on five targets over four seeds (160 runs). The [summary](results/bench_summary.json) aggregates the per-seed results.
- The [stress tests](code/python/run_stress_suite.py) cover four targets and six configurations ([96 runs](results/stress_suite.csv)).
- The [external comparison](code/python/run_sota_posteriordb.py) covers four analytical targets and three posteriordb models with four seeds ([120 runs](results/sota_posteriordb.csv)). The [36 Laplace rows](results/laplace_posteriordb.csv) are a subset. Only BLR and eight schools have applied log-evidence references.

## Reproduce the note

Run `make pdf` from this directory to compile the manuscript with Typst using the archived [figures](results/figures/) and [tables](results/tables/). This requires the shared Typst template and notation macros.

To refresh results, run any of the following targets before `make all`. The [analysis](code/R/analyze.R) uses the archived results for any suite you skip.

```bash
make bench
make stress
make external
make all
```

The benchmark drivers require the shared target definitions and utilities, uv, Python 3.11+, JAX, jaxlib, NumPy, SciPy and BlackJAX. The external comparison also needs the model data. Figure and table generation requires the shared R helpers, ggplot2, dplyr, tidyr, jsonlite, scales, readr, SVG and Cairo PDF support.
