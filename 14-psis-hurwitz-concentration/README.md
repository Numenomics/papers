# Sharp Finite-Sample Concentration, Hurwitz-Zeta Phase Transitions, and Second-Order Debiasing of Pareto-Smoothed Importance Sampling

Exact finite-sample mathematical theory and debiased algorithms for Pareto-Smoothed Importance Sampling (PSIS).

## Structure

- `code/python/psis_theory.py`: Analytic continuation of the Hurwitz zeta function $\zeta(s, a)$, exact Hurwitz-zeta zero offset $\delta^*(k)$ and finite-$M$ zero-bias offset $\delta_M^*(k)$, fast Chebyshev approximation, exact non-asymptotic bias/variance/concentration formulas, Algorithm 1 (`HZ-PSIS`), and Algorithm 2 (second-order bias-corrected diagnostics $\hat{k}_{\text{2nd}}$ and $\hat{k}_{\text{safe}}$).
- `code/python/run_experiments.py`: Parallelized numerical verification suite across Exact Pareto, Shifted Gaussian, Student-$t$, self-normalized IS, Rubin's Eight Schools PSIS-LOO, Bayesian Logistic Regression, and a 22-dimensional Radon-style hierarchical Student-$t_4$ model.
- `code/python/test_psis_theory.py`: Unit test suite (`pytest`).
- `code/R/analyze.R`: Vector SVG/PDF figures and auto-generated Typst tables.
- `manuscript/main.typ`: Typst manuscript (`manuscript/main.pdf` and `manuscript/main.html`).

## Reproducing

```bash
make test     # Run pytest unit tests
make bench    # Run scaled-up Python experiment suite -> results/*.csv, *.json
make all      # Run R figures/tables and compile Typst PDF
make html     # Compile HTML5 manuscript
```
