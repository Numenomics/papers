# Paper 8: Exact-Polished Black-Box Generalized INLA

**Title:** Exact-Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization

This directory contains the literature synthesis, verified bibliography, implementation scaffold, benchmark harness, R analysis pipeline, and Typst manuscript for Paper 8.

## Core Thesis

Integrated Nested Laplace Approximations (INLA) and adaptive Gauss–Hermite quadrature (AGHQ) achieve orders-of-magnitude speedups over general-purpose MCMC on hierarchical latent Gaussian models, yet suffer from two structural barriers: (i) they require users to explicitly separate hyperparameters $\theta$ from conditionally Gaussian latent fields $x$ in specialized modeling DSLs, and (ii) they retain a persistent, uncalibrated approximation bias whenever $p(x \mid \theta, y)$ departs from Gaussianity or $\theta$ quadrature is coarse.

This paper introduces **Exact-Polished Black-Box Generalized INLA**, a purely black-box inference algorithm operating solely on an unnormalized log-density $\log p(z)$ and its automatic derivatives:

1. **Automatic Latent-Block Discovery & Schur-Complement Marginalization:** Automatically partitions $z = (\theta, x)$ by detecting coordinates with strong curvature-coupling (where the conditional latent Hessian $H_{xx}(\theta)$ varies rapidly across $\theta$) versus conditionally near-Gaussian nuisance blocks $x$, contracting out $x$ via exact Schur complements when quadratic and conditional Laplace $g(\theta) = \log p(\theta, x^*(\theta)) - \tfrac{1}{2}\log\det H_{xx}(\theta)$ in general.
2. **Adaptive Heavy-Tailed Hyperparameter Quadrature:** Constructs a tractable, normalized defensive Student-$t$ mixture proposal $q(\theta, x) = q(\theta)\, q(x \mid \theta)$ centered on the marginal mode of $g(\theta)$ via two-stage active/adaptive quadrature (warped scrambled Sobol / MIS), preventing mode-collapse on hierarchical funnels.
3. **Asymptotically Exact Polishing & Certification:** Eliminates the persistent Laplace bias via Pareto-smoothed importance sampling (PSIS) with $\hat{k}$ finite-variance diagnostics, Stein zero-variance control variates, and optional delayed-acceptance / marginalized MCMC polishing when $\hat{k} \ge 0.7$.

## Directory Layout

- `literature/literature_notes.md`: Literature positioning, taxonomy of prior art, structural gaps, and quantitative baselines/targets to beat.
- `manuscript/references.bib`: 40 verified peer-reviewed BibTeX references.
- `manuscript/main.typ`: Typst manuscript (to be populated).
- `code/python/`: Self-contained JAX/NumPy implementation and multi-seed benchmark runner (`run_bench.py`).
- `code/R/`: R analysis script (`analyze.R`) for vector figures and Typst tables.
- `results/figures/` & `results/tables/`: Generated figures and summary tables.
- `reviews/`: Internal and adversarial review logs.

## Reproducibility

From `papers/08-polished-blackbox-inla/`:

```bash
# 1. Run the Python benchmark suite
make bench

# 2. Generate R figures and Typst tables, then compile manuscript/main.pdf
make all
```
