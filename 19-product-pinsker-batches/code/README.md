# Code for paper 19

Sharp Pinsker bounds for iid products and minimax selection of posterior batches.

Run every command from the paper directory `papers/19-product-pinsker-batches/`.
The Makefile there wraps them.

Direction convention: `Q` is the proposal, `P` the target. The budget is
`m * KL(Q || P) <= c` in Part I and `KL(Q || P) <= eps` in Part II.

## Layout

| Path | What it does | Paper |
| --- | --- | --- |
| `checks/deletion/` | Exact rational certificates for one-spare deletion: the bound `(m+1)(m+2)D/2`, the range bound `mD`, the `m = 256` separation from priority sampling and the projected and proportional selectors. `selector.py` implements the selectors; `hypercheck.py` checks small hypergraph cases. | Theorem 5, Proposition 2 |
| `checks/constants/` | Rational inequalities: the `m = 256` comparison of Proposition 2 (priority, VAROPT, product weights), the constants `47/5`, `29/3` and `12`, the limit `13/12` for proportional clipping, the binary converse for priority sampling and the CDF cuts of the lower bound. | Proposition 2, Theorems 6 and 7, Proposition 4, Appendix I.1 |
| `checks/protect/` | Finite audit of the protection rule: selection masses, the risk identity on 684 pools and 340 count laws, and two adverse inputs. | Theorem 4 (finite cases only) |
| `checks/product_review/` | Exact examples for Part I: the optimal event in a small case, the failure of the unguarded inequality without the branch condition, and the fixed-cell cost slope. With `--cover` it replays the integer interval cover. | Theorem 1, Remark 3, Lemma 6, Lemma 4 |
| `checks/crossing/` | Integer interval proof of the scalar crossing inequality on the middle range of `y`. | Lemma 4, Appendix C.3 |
| `checks/crossing_joint/` | An independent closed-interval proof of the same inequality. | Lemma 4 |
| `checks/run_all.sh` | Runs all checkers and writes transcripts to `results/checks/`. | |
| `python/curves.py` | Floating-point curves for Figures 1, 2 and 4 and consistency checks (see below). | Theorems 1 to 4, 8, Propositions 1 and 3 |
| `python/selection.py` | Exact count-law errors (60-digit `mpmath`) of one-spare selectors on a two-cell family. | Figure 3, Proposition 2 |
| `R/make_figures.R` | Draws the four figures from the CSV files. Uses `../../shared/R/scholz_theme.R`. | Figures 1 to 4 |

## Running

```bash
bash code/checks/run_all.sh                                   # about 40 s, standard library only
uv run -q --with numpy --with scipy python code/python/curves.py
uv run -q --with mpmath python code/python/selection.py
Rscript code/R/make_figures.R                                 # needs ggplot2, scales
```

`make verify` runs the checkers, `make analyze` runs the two Python scripts and
the R script, and `make pdf` compiles the manuscript.

## What the checks establish

The scripts in `checks/` use exact integer and rational arithmetic. Each one
asserts its inequalities and prints `PASS` lines. A failed assertion exits with
a nonzero status. `results/checks/summary.txt` records the exit status of each
run. They certify finite statements: specific rational inequalities, the
interval cover of Lemma 4 for `1/128 <= y <= 16`, and exhaustive finite audits.
They do not prove the analytic arguments of the appendices.

`python/curves.py` works in double precision and is a consistency check, not a
proof. It compares the parametrization of Theorem 1 at `m = 1` with Fedotov,
Harremoës and Topsøe; checks the identities of the parametrization; maximizes
the total variation over binary pairs by direct search and compares with
`T_m(c)`; checks strict decrease in `m`, the `1/m` coefficient of Theorem 2, the
small-budget limit of Proposition 1(iii), the `rho^3` remainder of the expansion of
`B_{m,k}(c)`, and the inequalities `F <= U <= sqrt(e/2) F`. It also searches
random pairs on three and four letters for a counterexample to Theorem 1. The
log is `results/curves_log.txt`.

`python/selection.py` computes exact output-count laws. For label-based
selectors on a family whose two laws agree within each cell, the joint total
variation equals the total variation of the number of high outputs, so no
sampling is involved. The log is `results/selection_log.txt`.

## Lean

The Lean development lives in the `pudding` repository and was not rebuilt for
this draft. The manuscript cites the module and theorem names
(`AppliedOverlap.lean`, `DegreeLimit.lean`, `Deletion.lean`, `Projection.lean`,
`Poisson.lean`). To rebuild, run `lake build` in `pudding/lean`.

## Outputs

`results/` holds `curve_tv_vs_c.csv`, `curve_tv_vs_m.csv`, `transition.csv`,
`selection_exact.csv`, the two logs, the four figure PDFs and the checker
transcripts in `results/checks/`.
