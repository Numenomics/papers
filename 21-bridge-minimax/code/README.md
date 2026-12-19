# Code for Paper 21

Run every command from the paper directory (`papers/21-bridge-minimax`). The scripts write to `results/`.
`make analyze` runs all of them in order, and `make pdf` compiles the manuscript.

Python 3 with NumPy and SciPy, and R with ggplot2 and scales. No random seeds matter except in the Gaussian Monte Carlo check (seed 20261218). Run times are from one workstation, single threaded.

| Script | What it checks | Output | Time |
|---|---|---|---|
| `bridge.py` | Shared formulas: information rates P and Q, floor and exact-overlap designs, the score efficiency D^2/N. | (library) | |
| `verify_constants.py` | Every closed-form constant in the paper, with assertions: K_F = 20, equal spending 36, z* = 0.257961, w = 0.412345, alpha = 0.292737, K_E = 11.01244, 12.83 probes per draw, calibrated equal spending 11.15248; the Cauchy–Schwarz envelope (minimum of D^2/N equals P(z*)) on 20 overlap/price pairs and 4000 random designs; the moment table of Lemma 1 on random discrete pairs; the two-state chain information identity r/(2-r) and its minimality (Lemma 6); the factor (2-gamma)/gamma; the per-action divergence bound used in Theorem 2; the multistate overlap identity of Remark 1 on 480 random designs. | `results/constants.json` | 2 s |
| `coin_vs_coordinate.py` | Exact rational backward induction over all adaptive strategies with 12 calls that see coordinates, in the two-half construction, against the coin experiment (Figure 1). Reproduces the bundle values (e.g. 0.167639 at L = 150000). | `results/coin_vs_coordinate.{csv,json}` | 6 s |
| `minimax_curve.py` | Finite-n lower bounds (two-point and 32-point Bayes risks on the exact-overlap path, with any adaptive allocation for n <= 256 and the balanced design up to n = 65536) and exact tail probabilities of balanced BAR (Figure 2). | `results/minimax_curve.{csv,json}` | about 2 min |
| `unequal_cost.py` | Constants against the price ratio (Figure 3); exact tail probabilities in the two-cell instances with independent draws or a stationary two-state chain at B = 1000 and 4000 (Figure 4); Monte Carlo check of N(z)/D(z)^2 on Gaussian instances (Table 1). | `results/cost_constants.csv`, `results/tail_probabilities.csv`, `results/gaussian_check.csv`, `results/unequal_cost.json` | about 1.5 min |
| `R/make_figures.R` | Figures 1–4 from the CSV files, using `../../shared/R/scholz_theme.R`. | `results/fig_*.pdf` | 5 s |

## Recorded outputs

The numbers quoted in the manuscript come from these files as of 19 December 2026:

- `results/constants.json`: all assertions passed; the moment table holds to 4e-16; the chain information identity to 3e-8 (finite differences); the overlap identity to 1.4e-13. The largest per-action divergence over I, d <= 1/2 divided by I d^2 is 1.130.
- `results/coin_vs_coordinate.json`: adaptive coin error 0.1676566; coordinate error 0 at L = 15, 0.1676393 at L = 150000 and 0.1676549 at L = 1500000; L times the advantage stays between 2.50 and 2.72.
- `results/minimax_curve.csv`: the advantage of adaptive allocation in the two-point bound falls from 0.0019 (n = 32) to 0.0002 (n = 256) at I = 1/2 and from 0.0105 to 0.0035 at I = 0.2. Balanced BAR on the hard family reaches 0.3177 (I = 1/2) and 0.3179 (I = 0.2) at n = 65536; 2 Phi(-1) = 0.3173.
- `results/tail_probabilities.csv`: matches the research bundle's table to five digits at h = 1.96 (for example 0.05121 and 0.12760 for equal counts and equal spending under the floor, 0.05052 for the exact-overlap design, 0.49386 for a chain analyzed with the independent tolerance).
- `results/gaussian_check.csv`: budget times mean squared error agrees with N(z)/D(z)^2 within 5% (at most about 2.5 Monte Carlo standard errors).

## What the code does not check

The computations confirm constants, closed forms and finite instances. They do not and cannot confirm the minimax limits, the uniformity over policies, or the reduction from coordinates to coins for the smooth construction used in the proofs.
