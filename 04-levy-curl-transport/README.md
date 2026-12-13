# Why subordinated Lévy steps and curl drifts didn't help SMC bridges

[Technical note (HTML)](https://papers.numenomics.com/html/04-levy-curl-transport.html) · [PDF](https://papers.numenomics.com/pdfs/04-levy-curl-transport.pdf) · [Blog post](blog/post.md)

In a matched experiment on nine 10D targets, capped stable noise reduced absolute log-evidence error in 24 of 72 pairs. Curl did so in 36 of 72. All four variants shared an adaptive Student-$t$ base and partial resampling. Each ran for 24 steps with 1,024 particles and four seeds per target.

On Rosenbrock the combined bridge averaged 12.5% terminal ESS, yet only 6.7% of starting particles had descendants. Its mean log-evidence error was −2.153 nats. The [per-seed results](results/bench_results.csv) include pre-clone diagnostics and ancestry counts alongside terminal weights.

## Which implementation to use

- The [JAX bridge](code/python/levy_curl_transport.py) produced the paper's results. `plan_hypertransport` fits a `FrozenHyperTransport` plan. `execute_hypertransport` uses fresh randomness and conditional Gaussian path weights. [Local metrics](code/python/local_metrics.py) include weighted sliced $W_1$, mixture responsibilities, Pareto fits with BlackJAX tail selection and quadrature for BLR and eight schools.
- The [Inference Atlas](https://atlas.numenomics.com) replays batches of 16 from `numenomics-algo/src/levy_curl.rs`. This Rust sampler uses a Gaussian base and Metropolis-adjusted annealed importance sampling. The replay lives in Harlequin's `atlas/rust/src/samplers/levy_curl.rs`.
- For heavy-tailed multimodal targets, `numenomics-vnext/src/sota/multichart_tail.rs` implements `MultiChartResidualBridge`. It combines radial mode charts with a broad defensive chart, tempers $\log \pi - \log q$ and alternates even and odd adjacent temperature swaps (DEO). Chart jumps keep the latent coordinates fixed.
- Harlequin's `projects/42_fractional_levy/` fits a Student-$t$ mixture for independence Metropolis. `86_curl_liouville_fm/` trains a Liouville flow. `98_levy_bridge/` uses a Cauchy reference, radial scaling and Student-$t$ Metropolis moves in annealed SMC.
- In Pudding's `lean/Cascade/`, `TemperedSmc.lean` proves systematic resampling and tempered evidence identities under stated assumptions. `MultiChartTailBridge.lean` proves radial smoothness and chart-jump detailed balance. Neither file verifies the JAX implementation end to end.

## Reproduce the note

From the workspace containing sibling checkouts of `papers`, `harlequin` and `apin`, run `make -C papers/04-levy-curl-transport pdf` to compile the [manuscript](manuscript/main.typ) with Typst using the archived figures and tables.

The following commands rerun the five-target, eight-variant benchmark and rebuild the note. The analysis uses the archived stress and external results unless you regenerate them first.

```bash
# 1. Run the JAX 8-variant ablation benchmark (writes results/bench_results.csv and bench_summary.json)
make -C papers/04-levy-curl-transport bench

# 2. Generate vector figures, Typst tables, and compile manuscript/main.pdf
make -C papers/04-levy-curl-transport all
```

To refresh the other suites, run these commands before `make all`.

```bash
make -C papers/04-levy-curl-transport stress
make -C papers/04-levy-curl-transport external
```

[Stress tests](code/python/run_stress_suite.py) cover four targets and six configurations (96 runs). The [external comparison](code/python/run_sota_posteriordb.py) uses four analytical targets and three posteriordb models with four seeds (120 runs). Its 36 Laplace rows also appear in a separate CSV. Only BLR and eight schools have applied log-evidence references.

The benchmarks use Harlequin's `uv` environment with Python 3.11+, JAX, jaxlib, NumPy, SciPy and BlackJAX. The external driver reads `apin/data/`. [Figure and table generation](code/R/analyze.R) uses R with ggplot2, dplyr, tidyr, jsonlite, scales, readr, SVG and Cairo PDF support.
