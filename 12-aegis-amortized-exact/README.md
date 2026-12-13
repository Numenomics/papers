# Paper 12 · Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison

[Read the paper](https://papers.numenomics.com/html/12-aegis-amortized-exact.html) · [Download the PDF](https://papers.numenomics.com/pdfs/12-aegis-amortized-exact.pdf)

If three models agree on their pairwise evidence ratios, the log ratios sum to zero around the triangle. Paper 12 studies what happens when neural estimates violate this identity. Hodge projection gives consistent model probabilities. The residual measures disagreement among comparisons. A coherent error can change the winning model without changing that residual.

The paper covers Layer 4 of Aegis-ABI. Five training seeds share fixed simulations in each study.

- With five models, cycle regularization improved scale/location shift AUROC from 0.914 to 0.957 but reduced AUROC on the unseen sixth model from 0.988 to 0.972. At a coherent shift of 5 nats, fixed reference edges raised AUROC from 0.500 to 0.895. The calibrated cutoff flagged 21.0% of those shifts.
- With twelve models, the 25-edge graph took 15.42 seconds to train on average, compared with 35.81 seconds for 66 edges. It localized 99.9% of injected single-edge faults. The experiment tests one synthetic corruption at a time.

## Build from the archived results

Run these commands here with Typst installed. Both builds use the two SVG figures and three Typst tables already in `results/`.

```bash
make pdf
make html
```

The outputs are `manuscript/main.pdf` and `manuscript/main.html`. The paper source is `manuscript/main.typ` and its bibliography is `manuscript/references.bib`.

## Reproduce the experiments

Use Python with NumPy, SciPy, JAX, Optax, Matplotlib and pytest. The [archived results](results/layer4_flagship_results.json) record JAX 0.12.1 on `cpu:0`. Wall times depend on the machine. The benchmark warms up JAX before timing the twelve-model training loops.

```bash
make test PYTHON=python3
python3 code/python/bench_layer4_flagship.py
python3 code/python/plot_layer4_flagship.py
make pdf html
```

The benchmark overwrites the JSON and all three `results/tables/tab_l4_*.typ` files. To redraw just the figures from the archive, run only the plotting command. The graph algorithms live in `code/python/aegis_abi/hodge.py`. The earlier four-layer experiments, BayesFlow comparison and R analysis remain separate. The Makefile targets `bench`, `analyze` and the analysis step of `all` run that earlier workflow.

## Implementation conventions

Python uses the log evidence of model i minus that of model j. The Rust function `numenomics_algo::aegis_abi::solve_hodge_model_comparison` expects target minus source. For zero-based Python indices, pass `HodgeEdge::new(j, i, r_ij)`. Check `is_single_edge_identifiable` before interpreting a winning edge. Rust reports unweighted matched-filter scores even when the fit uses precisions. The twelve-model weighted deletion scores come from Python. The Rust `reference_model` fixes the origin of the potentials. The experiment adds a predictive model with its own trained edges.

Pudding’s Lean proofs in `CascadeVNext/Phase3BayesMore.lean` and `CascadeVNext/StateGraphGls.lean` cover Bayes-factor transitivity and graph least squares. The detection rates here come from simulations. The [APIN](https://apin.numenomics.com) amortized and simulator-only arenas evaluate posterior inference. The [Harlequin benchmarks](https://eval.numenomics.com) include separate work on posterior auditors, evidence certificates and TailFlow-SBI.
