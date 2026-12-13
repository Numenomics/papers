# Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling

## Build the paper

Run these commands from the directory containing the Makefile. Both builds use the saved figures and tables in `results/`. Typst needs the parent directory as its root to resolve the shared template and notation.

```bash
make pdf
typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html
```

`make pdf` writes `manuscript/main.pdf`. The second command writes `manuscript/main.html`.

## Run Jet-IS

Install JAX, NumPy and SciPy in your Python environment. From `code/python/`, try a two-dimensional standard normal target. The sampler uses one random key to fit the proposal and another to draw the estimation sample.

```python
import jax
import jax.numpy as jnp
from jet_sheaf_atlas import run_auto_atlas

def log_prob(x):
    return -0.5 * jnp.dot(x, x) - jnp.log(2 * jnp.pi)

plan_key, exec_key = jax.random.split(jax.random.PRNGKey(0))
draws, log_weights, log_z, diagnostics = run_auto_atlas(
    log_prob, 2, plan_key, exec_key
)
print(log_z, diagnostics)
```

The exact log evidence is zero. To use another target, supply a scalar JAX log density and set the dimension to the length of its input vector.

## Rebuild figures and tables

From the paper directory, `make analyze` runs `code/R/analyze.R` on the saved CSVs. It requires the shared R helpers and the packages ggplot2, dplyr, tidyr, readr, scales and jsonlite. Run `make all` to regenerate the analysis and build the PDF.

The benchmark runners require additional target and metric utilities. In a configured benchmark environment, `make bench` reruns the six analytical targets and overwrites the main results.

| Experiment | Python runner in `code/python/` | Archived rows in `results/` |
| --- | --- | --- |
| Six analytical targets, seven methods, five seeds | `run_bench.py` | [210](results/bench_results.csv) |
| BlackJAX and posteriorDB | `run_sota_posteriordb.py` | [84](results/sota_posteriordb.csv) |
| Dense and DPLR factors | `run_highd_bench.py` | [216](results/highd_dplr_bench.csv) |
| Map and shell ablations | `run_ablations.py` | [63](results/ablations_a_b1.csv) |
| Rényi refinement | `run_ablations.py --only-b2` | [39](results/ablations_b2.csv) |
| Compiled NUTS on the three paper targets | Separate Colab run | [18](results/colab_sota_nuts.csv) |

The full ablation runner writes all three experiments to `results/ablations.csv`. The ablation and compiled NUTS tables appear directly in `manuscript/main.typ`. Rebuilding the analysis leaves those tables unchanged.
