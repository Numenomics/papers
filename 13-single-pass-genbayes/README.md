# Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges

[Read the paper](https://papers.numenomics.com/html/13-single-pass-genbayes.html) · [Download the PDF](https://papers.numenomics.com/pdfs/13-single-pass-genbayes.pdf) · [Explore the Inference Atlas](https://atlas.numenomics.com)

One vectorized NUTS call samples several likelihood powers. MBAR pools the draws so we can inspect overlap and compare posterior uncertainty with a sandwich covariance at 50 learning rates. The selected rate matches a mean squared Mahalanobis distance. A single rate can still leave individual coefficients undercovered.

If you only need one rate, the plug-in estimator with the same score covariance gave similar coverage at lower cost. The bridge also lets you inspect the path and compute PSIS-LOO scores without refitting. On the serial regression, joint coverage was 71.7% with Bartlett HAC and 90.0% with moving-block bootstrap calibration. The real-data splits measure agreement between fits.

## Reproduce the paper

Run these commands from this directory. The Typst builds use the saved figures and tables and the shared template in the parent repository. The Python targets use the sibling Harlequin project's uv environment.

```bash
make pdf
make html
make test
```

The following commands replace saved results. The main benchmark took about 26 minutes on a 12-core Ryzen 9 5900X with JAX 0.12.1 and BlackJAX 1.7.1. The separate sensitivity studies write JSON. The R packages for rebuilding figures and tables are listed in `code/R/analyze.R`.

```bash
make bench
uv run --project ../../harlequin python code/python/run_tier2_experiments.py
make all
make html
```

- `code/python/models.py` generates the simulations and loads Boston Housing and Epilepsy. `samplers.py` runs the anchor chains and comparison fits.
- `code/python/mbar_bridge.py` implements MBAR, PSIS, the sandwich estimates and root selection. The Python selector defaults to `wishart_debiased`. Its default return policy withholds draws on failure or boundary saturation.
- `code/python/run_bench.py` explicitly uses `raw` for Experiments 1–4. This means the trace has no Wishart correction. The weights still undergo PSIS. The benchmark requests diagnostic draws even for failed fits. Check `pass_flag`, `calib_status` and `joint_valid` before using the CSV rows.
- `results/bench_summary.json` records the run settings and convergence counts. `results/tier2_experiments.json` covers the ratio comparisons, sandwich adjustment and small-sample binomial study. The release includes summaries and path profiles, without the individual anchor draws.
- `manuscript/main.typ` and `manuscript/references.bib` contain the paper and bibliography. `make all` runs R and builds the PDF from the saved CSVs.

## Related implementations

Numenomics implements `run_genbayes` in `crates/numenomics-algo/src/genbayes.rs`. It accepts pooled reference draws, leaves the prior and transformation Jacobian untempered, and defaults to the uncorrected trace. It returns weighted particles or an audit verdict. The Atlas runs one NUTS chain per anchor and displays the pool reweighted to η = 1 separately from the selected rate.

Harlequin project 34 uses Huber loss and MALA. Its T5 criterion concerns empirical coverage. Project 120 uses MBAR for normalizing constants and compares forward and reverse estimates on adjacent rungs. Numenomics vNext uses the first SMC island for MBAR and reconciles increments across islands in a separate graph fit. Neither residual measures interval coverage.

Pudding's `lean/CascadeVNext/Ensemble.lean` proves a marginal identity for a finite independent Metropolis–Hastings move and gives a counterexample to joint stationarity. The proofs of the MBAR bounds and calibration limit are in Appendix A.
