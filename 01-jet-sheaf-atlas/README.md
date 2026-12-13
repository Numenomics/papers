# Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling

[HTML](https://papers.numenomics.com/html/01-jet-sheaf-atlas.html) · [PDF](https://papers.numenomics.com/pdfs/01-jet-sheaf-atlas.pdf)

Jet-IS fits a sinh-arcsinh Student-t proposal along each ray in log radius. A smooth partition of unity divides the target among local charts. The pilot can fit a triangular map through dimension 30. Above dimension 150 the automatic path tries a diagonal-plus-low-rank (DPLR) factor and checks the residual spectrum before using it. Execution uses fresh randomness and a frozen proposal.

The evidence estimator is unbiased in ideal arithmetic under the paper's assumptions. The bounded-weight result requires affine charts and a polynomial envelope. High effective sample size (ESS) can coexist with missed modes or inaccurate log evidence. On centered Eight Schools the seed with the highest ESS had the largest absolute log-evidence error.

## Implementations

The experiments use [the JAX implementation](code/python/jet_sheaf_atlas.py). The directory, method IDs and figures retain the names Jet-Sheaf and Jet-Atlas. The main runs recorded no overlap edges, so they give no estimate of the benefit of overlap synchronization.

Harlequin project 77 fits Gaussian mixtures in log radius. Project 79 constructs local atlases. The [Inference Atlas](https://atlas.numenomics.com) shows two related samplers. Its Jet-IS adapter calls the Numenomics Rust engine, which evaluates a jet at an affine chart center and draws a positive radius from a truncated Student-t with 3 degrees of freedom. Its sheaf example fits a separate two-dimensional mixture. The timings here apply to the JAX code.

Pudding's `Cascade/Affine.lean` proves the DPLR Woodbury inverse identity. Numenomics implements the general inverse in `transform.rs`. The paper's DPLR code uses orthonormal Ritz vectors. The Lean results cover the linear algebra only.

## Reproduce the results

Run these commands from `papers/01-jet-sheaf-atlas/`. Typst uses the parent directory for shared imports. The saved figures and tables suffice for both builds.

```bash
make pdf
typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html
```

With a sibling Harlequin checkout and uv, `make bench` reruns the six analytical targets and replaces the main results. `make all` runs [the R analysis](code/R/analyze.R) on the available CSVs and builds the PDF. R needs ggplot2, dplyr, tidyr, readr, scales and jsonlite.

| Experiment | Python runner in `code/python/` | Archived rows in `results/` |
| --- | --- | --- |
| Six analytical targets, seven methods, five seeds | `run_bench.py` | [210](results/bench_results.csv) |
| BlackJAX and posteriorDB | `run_sota_posteriordb.py` | [84](results/sota_posteriordb.csv) |
| Dense and DPLR factors | `run_highd_bench.py` | [216](results/highd_dplr_bench.csv) |
| Map and shell ablations | `run_ablations.py` | [63](results/ablations_a_b1.csv) |
| Rényi refinement | `run_ablations.py --only-b2` | [39](results/ablations_b2.csv) |
| Compiled NUTS on the three paper targets | Separate Colab run | [18](results/colab_sota_nuts.csv) |

For example, run `cd ../../harlequin && uv run python ../papers/01-jet-sheaf-atlas/code/python/run_bench.py` and return with `cd ../papers/01-jet-sheaf-atlas`. Substitute the other runners as needed. The full ablation runner writes `ablations.csv` with all three experiments. The manuscript embeds the ablation and Colab tables directly.

At 500D the ratios of mean dense to mean DPLR wall time were 2.54 for the spiked Gaussian, 3.28 for the spiked Student-t and 3.12 for the mixture. These warmed runs include factor construction, planning and execution with supplied centers. They exclude discovery and automatic dispatch. The CSVs omit fitted bases, winning initializers and rejected starts.

## Try a target in Colab

Install `jax`, `scipy` and `numpy`, upload `jet_sheaf_atlas.py`, and define a scalar JAX log density `log_prob` on vectors of length `dim`. The module enables float64.

```python
import jax
from jet_sheaf_atlas import run_auto_atlas

plan_key, exec_key = jax.random.split(jax.random.PRNGKey(0))
draws, log_weights, log_z, diagnostics = run_auto_atlas(
    log_prob, dim, plan_key, exec_key
)
```

For direct control of the dense path, split the planning key into `k0` and `k1`. Pass the outputs of `discover_charts(log_prob, dim, k0)` as `mus, Ls` to `plan_atlas(log_prob, mus, Ls, k1)`. Reserve an independent `k2` for `execute_frozen_atlas(log_prob, atlas, k2)`.
