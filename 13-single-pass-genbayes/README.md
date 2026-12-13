# Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges

[Read the paper](https://papers.numenomics.com/html/13-single-pass-genbayes.html) · [Download the PDF](https://papers.numenomics.com/pdfs/13-single-pass-genbayes.pdf) · [Explore the Inference Atlas](https://atlas.numenomics.com)

One vectorized NUTS call samples several likelihood powers. MBAR pools the draws so we can inspect overlap and compare posterior uncertainty with a sandwich covariance at 50 learning rates. The selected rate matches a mean squared Mahalanobis distance. A single rate can still leave individual coefficients undercovered.

If you only need one rate, the plug-in estimator with the same score covariance gave similar coverage at lower cost. The bridge also lets you inspect the path and compute PSIS-LOO scores without refitting. On the serial regression, joint coverage was 71.7% with Bartlett HAC and 90.0% with moving-block bootstrap calibration. The real-data splits measure agreement between fits.

## Build and test

Run these commands from this directory. The PDF and HTML builds need Typst, the [shared template](../shared/typst/paper.typ) and the saved [figures](results/figures/) and [tables](results/tables/). Both builds work without running the samplers.

```bash
make pdf
make html
```

The [manuscript](manuscript/main.typ) and [bibliography](manuscript/references.bib) contain the methods, proofs, diagnostics and references. The separate literature notes have been removed.

Run `make test` to execute the [Python tests](code/python/tests/test_mbar_bridge.py). The [Makefile](Makefile) uses the uv environment in the sibling checkout at `../../harlequin` for both `make test` and `make bench`. With NumPy, SciPy, JAX, BlackJAX and pytest installed in your own Python environment, you can also run the tests directly.

```bash
python -m pytest code/python/tests -v
```

## Rebuild results

These commands overwrite saved results. The main benchmark took about 26 minutes on a 12-core Ryzen 9 5900X with JAX 0.12.1 and BlackJAX 1.7.1.

```bash
make bench
uv run --project ../../harlequin python code/python/run_tier2_experiments.py
make all
make html
```

- The [model script](code/python/models.py) generates the simulations and loads [Boston Housing](code/python/data/boston.csv) and [Epilepsy](code/python/data/epil.csv). The [samplers](code/python/samplers.py) run the anchor chains and comparison fits.
- The [bridge](code/python/mbar_bridge.py) computes MBAR weights, applies PSIS and selects a learning rate. The default `wishart_debiased` criterion corrects the trace. By default the selector withholds draws on failure or boundary saturation.
- The [main benchmark](code/python/run_bench.py) uses `raw` for Experiments 1–4. It applies PSIS and leaves the trace uncorrected. It requests diagnostic draws even for failed fits. Check `pass_flag`, `calib_status` and `joint_valid` when interpreting the CSV rows. The [run summary](results/bench_summary.json) records settings and convergence counts.
- The [sensitivity studies](code/python/run_tier2_experiments.py) save [results](results/tier2_experiments.json) for the ratio comparisons, sandwich adjustment and small-sample binomial study. The release includes summaries and path profiles but omits individual anchor draws.
- `make analyze` regenerates the figures and tables from the saved CSVs. The [analysis script](code/R/analyze.R) lists the required R packages and uses the [shared R helpers](../shared/R/). `make all` runs this analysis and builds the PDF.
