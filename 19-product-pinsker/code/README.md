# Code for paper 19

Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence.

Run every command from the paper directory `papers/19-product-pinsker/`.
The `Makefile` there wraps them.

Direction convention: `Q` is the proposal, `P` the target, and the budget is
`m * KL(Q || P) <= c`.

## Layout

| Path | What it does | Paper |
| --- | --- | --- |
| `checks/crossing/` | Integer interval proof of the scalar crossing inequality on `1/128 <= y <= 16`. | Lemma 4, Appendix C.3 |
| `checks/crossing_joint/` | An independent closed-interval proof of the same branch condition. | Lemma 4, Appendix C.3 |
| `checks/product_review/` | Exact examples: the optimal event in a small case, the failure of the unguarded tilt inequality without the branch condition, and the fixed-cell cost slope. With `--cover` it replays the integer interval cover. | Theorem 1, Remark 2, Lemma 6, Lemma 4 |
| `checks/protect/` | Finite audit of the fixed-budget protection rule: selection masses, the risk identity on 684 pools and 340 count laws, and two adverse inputs. | Theorem 4 (finite cases only) |
| `checks/run_all.sh` | Runs the exact checkers and writes transcripts to `results/checks/`. | |
| `python/curves.py` | Floating-point curves for Figures 1 and 2, consistency checks, and a 3- and 4-letter falsification search. | Theorems 1 to 4, Proposition 1 |
| `R/make_figures.R` | Draws Figures 1 and 2 from the CSV files. Uses `../../shared/R/scholz_theme.R`. | Figures 1 and 2 |

## Running

```bash
bash code/checks/run_all.sh                                   # standard library only
uv run -q --with numpy --with scipy python code/python/curves.py
Rscript code/R/make_figures.R                                 # needs ggplot2, scales
```

`make verify` runs the exact checkers, `make analyze` runs `curves.py` and the R
figure script, `make pdf` compiles the manuscript to PDF, and `make html` checks
HTML5 compilation.

## What the checks establish

The scripts in `checks/` use exact integer and rational arithmetic. Each script
asserts its inequalities and prints `PASS` lines; a failed assertion exits with a
nonzero status. `results/checks/summary.txt` records the exit status of each run.
They certify finite statements: the integer interval cover of Lemma 4 for
`1/128 <= y <= 16`, exact counterexamples showing that the branch condition cannot
be dropped, and exhaustive finite audits of the protection rule. They do not prove
the analytic arguments of Appendices A through F.

`python/curves.py` works in double precision and is a consistency check, not a
proof. It compares the parametrization of Theorem 1 at `m = 1` with Fedotov,
Harremoës and Topsøe (2003); checks the identities of the parametrization;
maximizes total variation over binary pairs by direct search and compares with
`T_m(c)`; checks strict decrease in `m`, the `1/m` coefficient of Theorem 2, the
small-budget limit of Proposition 1 (part 3), and the `rho^3` remainder of the
expansion of `B_{m,k}(c)`. It also searches random pairs on three and four letters
for a counterexample to Theorem 1. The log is `results/curves_log.txt`.

## Lean

The Lean developments live in `pudding/overlap` (Lean 4.24.0: `AppliedOverlap.lean`,
`DegreeLimit.lean`, `Rounding.lean`) and `pudding/lean` (Lean 4.37.0:
`src/Foundations/Posterior/Poisson.lean`). A fresh local rebuild of both
developments is underway separately and was not run for this draft.

## Outputs

`results/` holds `curve_tv_vs_c.csv`, `curve_tv_vs_m.csv`, `curves_log.txt`,
`fig_extremal_curve.pdf`, `fig_batch_size.pdf`, and the checker transcripts in
`results/checks/`.
