# Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Skew-Symmetric Curl Gauges

Code, benchmark outputs, R analysis scripts, and Typst manuscript for Lévy-Curl Transport.

## Repository layout

- `code/python/levy_curl_transport.py`: JAX implementation of `FrozenHyperTransport`, Chambers-Mallows-Stuck $(\alpha/2)$-stable subordination, whitened low-rank skew-symmetric curl gauges, unbiased partial WFR birth-death cloning, single-`lax.scan` exact Girsanov-Jarzynski bridge rollouts on unclipped target log-densities, and strict two-phase `plan_hypertransport` / `execute_hypertransport`.
- `code/python/local_metrics.py`: Weighted 1-Sliced Wasserstein Distance (sliced $W_1$), validated ArviZ-style PSIS Pareto $\hat{k}$ with fit status, exact posterior-responsibility mode-mass TVD, weighted BlackJAX Adaptive Tempered SMC wrapper, and 1D numerical quadrature $\log Z$ references for `eight_schools_noncentered` and `blr`.
- `code/python/run_bench.py`: 5-target, 8-variant ablation and matched adaptive control benchmark (`student_t_10d`, `student_t_mix_10d` with $\nu = 1.5$, `gmm_4mode_10d`, `rosenbrock_10d`, `neals_funnel_10d`).
- `code/python/run_sota_posteriordb.py`: Single-seed external pilot comparing Adaptive Lévy-Curl Transport against weighted BlackJAX Adaptive Tempered SMC and BlackJAX Window-Adapted NUTS on four 10D analytical targets and three `posteriordb` models.
- `code/R/analyze.R`: Generates vector figures (`.svg` and `.pdf`) in `results/figures/` and Typst tables in `results/tables/`.
- `manuscript/main.typ` and `manuscript/references.bib`: Typst manuscript source and verified BibTeX bibliography.

## Reproducing locally

From the repository root:

```bash
# 1. Run the JAX 8-variant ablation benchmark (writes results/bench_results.csv and bench_summary.json)
make -C papers/04-levy-curl-transport bench

# 2. Generate vector figures, Typst tables, and compile manuscript/main.pdf
make -C papers/04-levy-curl-transport all
```

Requirements:
- Python 3.11+ with JAX (`jax`, `jaxlib`, `numpy`, `scipy`, `blackjax`).
- R with `ggplot2`, `dplyr`, `tidyr`, `jsonlite`, `scales`, and `readr`.
- Typst CLI (`typst`).
