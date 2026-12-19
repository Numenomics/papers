# Code for paper 22

Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion.

Run every command from the paper directory `papers/22-posterior-batch-selection/`.
The Makefile there wraps them.

Direction convention: `Q` is the proposal, `P` is the target, and the budget
constrains the reverse KL divergence `D = KL(Q || P) <= eps`.

## Layout

| Path | What it does | Paper |
| --- | --- | --- |
| `checks/deletion/` | Exact rational certificates for one-spare deletion: the bound `(m+1)(m+2)D/2`, the range bound `mD`, the `m = 256` separation from priority sampling, and the projected and proportional selectors on finite rows with ties and clipping. `selector.py` implements the selectors; `hypercheck.py` checks small hypergraph cases. | Theorem 1, Proposition 1 |
| `checks/constants/` | Exact rational inequalities: the `m = 256` comparison of Proposition 1 (priority, VAROPT, product weights), the constants `47/5`, `29/3`, and `12` of Theorem 2, the limit `13/12` for proportional clipping, the binary converse for priority sampling, and the CDF cuts of Theorem 3. | Proposition 1, Theorems 2–4, Proposition 2, Appendix C.1 |
| `checks/run_all.sh` | Runs both checkers and writes transcripts to `results/checks/`. | |
| `python/selection.py` | Exact count-law errors (60-digit `mpmath`) of one-spare selectors on a two-cell family. | Figure 1, Proposition 1 |
| `python/transition.py` | Evaluates the sharp transition `F(r, s)` and the Lebedev-free bound `U(r, s)` and checks `F <= U <= sqrt(e/2) F`. | Figure 2, Theorem 4 |
| `python/logistic_example.py` | 2D Bayesian logistic regression with a Laplace proposal `Q` across sample sizes `N in {50, 200, 1000, 5000}`, using 2D Gauss–Hermite quadrature for exact `D = KL(Q || P)` and Monte Carlo estimates from exact Rao–Blackwellized group densities for `m = 16`, `k in {1, 4}`. | Table 1, Figure 3, Section 4.3 |
| `R/make_figures.R` | Draws the three figures from the CSV files. Uses `../../shared/R/scholz_theme.R`. | Figures 1–3 |

## Running

```bash
bash code/checks/run_all.sh                                       # ~3 s, standard library only
uv run -q --with mpmath python code/python/selection.py
uv run -q --with numpy --with scipy python code/python/transition.py
uv run -q --with numpy --with scipy python code/python/logistic_example.py
Rscript code/R/make_figures.R                                     # needs ggplot2, scales
```

`make verify` runs the checkers, `make analyze` runs the three Python scripts
and the R script, `make pdf` compiles the PDF manuscript, and `make html`
compiles the HTML5 output.

## What the checks establish

The scripts in `checks/` use exact integer and rational arithmetic. Each one
asserts its inequalities and prints `PASS` lines. A failed assertion exits with
a nonzero status. `results/checks/summary.txt` records the exit status of each
run. They certify finite statements: specific rational inequalities and
exhaustive finite audits. They do not prove the analytic arguments of the
appendices.

`python/selection.py` computes exact output-count laws in 60-digit arithmetic
with no sampling. `python/transition.py` evaluates `F(r, s)` and `U(r, s)` in
double precision. `python/logistic_example.py` verifies its closed-form
deletion integrals to machine precision, cross-checks 2D Gauss–Hermite
quadrature at orders 45 and 65, and estimates batch TV over 4,000 independent
batches per sample size with Monte Carlo standard errors reported in
`results/logistic_laplace.csv`.

## Lean

The Lean 4.37.0 modules `Foundations/Posterior/Deletion.lean` and
`Foundations/Posterior/Projection.lean` live in the `pudding/lean` repository
and were not rebuilt for this draft. They formalize the finite-support
one-spare bound, range bound, log-perturbation stability, and `m = 256`
separation of Theorem 1 and Proposition 1.

## Outputs

`results/` holds `selection_exact.csv`, `transition.csv`,
`logistic_summary.csv`, `logistic_laplace.csv`, the three logs
(`selection_log.txt`, `transition_log.txt`, `logistic_log.txt`), the three
figure PDFs (`fig_selection_exact.pdf`, `fig_transition.pdf`,
`fig_logistic_laplace.pdf`), and the checker transcripts in `results/checks/`.
