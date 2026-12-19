# Code for Paper 20

Each script writes a plain-text report to `results/`. The reports in `results/` are the outputs the manuscript quotes. `make all` from the paper directory reruns everything except the M15 rerun described at the end.

| Target | Command | Output | Time |
|---|---|---|---|
| `make check` | `python3 -B -W error code/check_exact.py` | `results/check_exact.txt` | 2 s |
| | `cd code/lp_contest && python3 -B -W error check.py` | `results/lp_contest_check.txt` | under 1 s |
| `make replay` | `python3 -B -W error code/replay.py` | `results/replay.txt`, `results/replay_summary.csv` | about 5 s |
| `make curves` | `python3 -B -W error code/curves.py` (NumPy, SciPy) | `results/curves.txt`, `results/fig_table_points.csv`, `results/fig_rate_curves.csv` | 4 s |
| `make analyze` | `Rscript code/R/make_figures.R` | `results/fig_region.pdf`, `results/fig_rates.pdf`, `results/fig_replay.pdf` | seconds |
| `make witnesses` | `solve.py` in a temporary copy | `results/lp_contest_solve.txt` | under 1 s |
| `make pdf` | typst | `manuscript/main.pdf` | seconds |

Python 3.12 or later is needed (`zip(..., strict=True)`). We used Python 3.14. The checks run with `-W error` and without `-O`, so every assertion is active and any warning fails the run.

## `check_exact.py`

Exact rational checks of the finite statements in the paper. It uses the standard library only and was written independently of the research bundle's checker. Sections:

1. Bag identities on random rational models with three or four states and bags of two to four items, by full enumeration (1,266 cases): the truth-index law (Proposition 1), $\mathbb E U_S = \mathbb E(W_0 - \bar W_{1:S})_+$, $\mathbb E L_S \le \delta \le \mathbb E U_S$, the ordering $0 \le L_S \le U_S \le 1$ on every bag, the interval $\delta \le g \le 2\delta - \delta^2$ and $g = 2\,\mathrm{AUC} - 1$ (Theorem 1, Proposition 2).
2. Hidden tables: $D_A$ and $D_B$ by brute force against the closed forms of Theorem 2 for $H \in \{6, 8, 12\}$, and, by enumeration of all balanced maps for $H \le 8$, the collision hazard $j(s-1)/(H-j)$ of the forward-image oracle and the uniformity of a new image given no collision.
3. The certificate of Theorem 3: power moments of the weights at the five nodes, nonnegativity for all degrees, and the limit constant $0.09817\ldots$ with Taylor bounds for the exponentials.
4. The loss identity of Proposition 3, the rank form of the single-truth score, the lower score $L_\eta$ and its bound $-\eta(1+\eta)/12$, $|S_\times| \le 1/3$, and the paired-branch identity (Theorem 4) on a finite invariant Markov chain, with the antithetic counterexample.
5. The known-normalizer score (Remark 1), the closed form of $L_\eta$ for all step vectors with $N < 30$, the sums $N^{-1}\sum a_i(1-a_i)$ and $N^{-1}\sum(1/2 - a_i)^2$, the certificate at degree 6, and the Le Cam value $1/8$ (Corollary 1).

Last output line: `all exact checks passed`.

## `lp_contest/`

The finite contest of Section 5 and Appendix E. `tables.py` defines the cases and the exact law of the number of high labels seen. `check.py` verifies `certificate.json` in exact rational arithmetic: every primal constraint, the dual lower bound, the law against direct enumeration over the type of the truth, and the auxiliary numbers quoted in the text (the brackets $[0.00528196158, 0.00528197195]$ and $[0.00402159580, 0.00402160567]$, the signed reduction factor, the iid bag excess, the certificate constant and the collision probabilities). `solve.py` finds the numerical witnesses with SciPy's `linprog`. It writes `certificate.json` into the working directory, so `make witnesses` runs it in a temporary copy and compares the result with the stored file. Our run reproduced it byte for byte.

## `replay.py`

Retrospective replay of the archived Cascade panel (Section 7.2). It reads `methods/04/trials.csv.gz` from the tensor-cuts exploration archive. The path is the first argument, else `$CASCADE_ARCHIVE`, else the local archive copy. The script checks the SHA-256 of the archive (`8a66e673…dc8c3c`) and its totals (30,720 runs, 222,629,920 target calls, 3,134 short returns, 1 empty output) before it computes anything. It runs no sampler and evaluates no density. It recomputes:

- the lower score $L_{1/6}$ from the stored single-truth score;
- upper and lower confidence limits for every population, cap and score by bisection on the betting e-process of Lemma 1, under the 96-test Bonferroni split;
- the decisions, the held-out losses, the screen counts and the amortization numbers (break-even 5,422 and 4,357 datasets, savings 58.1% and 69.1%, calibration cost per population).

The archive's own summary gives break-even values of 5,423 and 4,358 because it used rounded means. The manuscript reports our values. The per-cap table is in `results/replay_summary.csv`, which the figure script reads.

## `curves.py`

Numbers behind the figures. It writes exact $(D, g)$ for the hidden tables at $d \in \{0.2, 0.35, 0.5, 0.65, 0.8\}$ and $s \in \{4, 16, 64\}$ with $H = s^3$, and, for $r \in \{3/2, 2\}$, $C = 2$ and $S = 2^3, \ldots, 2^{12}$, three series: the von Bahr–Esseen upper bound, the exact excess of $U$ on the hard family (maximized over a grid of $y$), and the certificate lower bound. It asserts that each instance lies in the moment class and that lower bound ≤ excess ≤ upper bound.

## `R/make_figures.R`

Draws the three figures with the shared theme `../../shared/R/scholz_theme.R`. Run it from the paper directory.

## The M15 rerun (`results/archive_m15/`)

Section 7.1 reports the evaluable-density study of the exploration archive (`methods/15`). We reran its `audit.py` from a scratch copy of the archive. `results/archive_m15/results_rerun.txt` is that output. It is byte-identical to the archived `results.txt`. The script belongs to the archive, so it is not copied here and `make` does not rerun it.
