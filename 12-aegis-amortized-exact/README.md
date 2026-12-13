# Paper 12 · Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison

[Read the paper](https://papers.numenomics.com/html/12-aegis-amortized-exact.html) · [Download the PDF](https://papers.numenomics.com/pdfs/12-aegis-amortized-exact.pdf)

If three models agree on their pairwise evidence ratios, the log ratios sum to zero around the triangle. Paper 12 studies what happens when neural estimates violate this identity. Hodge projection gives consistent model probabilities. The residual measures disagreement among comparisons. A coherent error can change the winning model without changing that residual.

Each study uses the same simulated datasets for all five training seeds.

- With five models, cycle regularization improved scale/location shift AUROC from 0.914 to 0.957 but reduced AUROC on the unseen sixth model from 0.988 to 0.972. At a coherent shift of 5 nats, fixed reference edges raised AUROC from 0.500 to 0.895. The calibrated cutoff flagged 21.0% of those shifts.
- With twelve models, the 25-edge graph took 15.42 seconds to train on average, compared with 35.81 seconds for 66 edges. It localized 99.9% of injected single-edge faults. The experiment tests one synthetic corruption at a time.

## Build from the archived results

Run these commands from this directory in the papers checkout. Typst uses the shared templates under the parent directory and needs HTML export support. Both builds use the two SVG figures and three Typst tables already in `results/`.

```bash
make pdf
make html
```

The outputs are `manuscript/main.pdf` and `manuscript/main.html`. The [manuscript](manuscript/main.typ) cites the [bibliography](manuscript/references.bib).

## Test the graph algorithms and reproduce the experiments

Use Python with NumPy, SciPy, JAX, Optax, Matplotlib and pytest. The [archived results](results/layer4_flagship_results.json) record JAX 0.12.1 on `cpu:0`. Wall times depend on the machine. The benchmark warms up JAX before timing the twelve-model training loops.

```bash
make test PYTHON=python3
python3 code/python/bench_layer4_flagship.py
python3 code/python/plot_layer4_flagship.py
make pdf html
```

The benchmark overwrites the JSON and all three `results/tables/tab_l4_*.typ` files. To redraw just the figures from the archive, run only the plotting command. The [graph implementation](code/python/aegis_abi/hodge.py) and [unit tests](code/python/tests/test_aegis_abi.py) cover projection and fault localization. Run `make test PYTHON=python3` alone to check the code without retraining or replacing archived results.
