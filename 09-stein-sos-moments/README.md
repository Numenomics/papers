# Paper 09 · Stein-constrained Lasserre moment-SOS hierarchies

[Read the paper](https://papers.numenomics.com/html/09-stein-sos-moments.html) · [Download the PDF](https://papers.numenomics.com/pdfs/09-stein-sos-moments.pdf)

How much posterior mass lies in each mode? In the deep double well, four NUTS chains stayed in the positive mode with a split R-hat of 1.000. The order-10 moment relaxation gave a wide interval for the mean, $[-0.7241,0.7313]$. Splitting the domain at zero and using the common even part of the potential to compare basin masses narrowed it to $[0.25697,0.25711]$.

## What the bounds cover

On $[-1,1]^d$, integration by parts with $(1-x_i^2)x^\beta$ eliminates the two faces perpendicular to coordinate $i$. The resulting Stein equations constrain moments without requiring the normalizing constant. The Python verifier reconstructs each Gram matrix as an exact product $BB^\top$ and charges the full coefficient residual against the bound. Thermodynamic integration bounds $\log Z$. A change of variables covers Student-$t$ examples whose transformed densities have product Jacobi weights and a smooth bounded remainder.

The six main experiments record 113 deterministic rows. Of these, 80 use rational arithmetic for the polynomial inputs as represented, including binary64 coefficients. The other 33 depend on an unproved two-ULP accuracy assumption for NumPy elementary functions. After removing six repeats and two rows without Stein equations, 105 rows remain. Reference values check the implementation. Agreement alone cannot certify a bound.

## Build, replay and test

Run these commands from the Paper 09 directory in the papers checkout. Typst uses the shared styles and the checked-in figures and tables. The separate literature notes have been removed. The [manuscript](manuscript/main.typ) cites the [bibliography](manuscript/references.bib) directly.

```bash
make pdf
typst compile --root .. --features html manuscript/main.typ manuscript/main.html
```

With Python and NumPy, replay the [archived certificates](results/data/certificates_exp1.npz) against the [Experiment 1 results](results/data/exp1_convergence.csv). This checks 100 outward-rounded endpoints and 50 maximum residual norms without a solver. Only Experiment 1 includes archived multipliers and Gram factors.

```bash
python code/python/replay_exp1.py
```

The regression suite also needs SciPy, Clarabel and R with ggplot2, dplyr, tidyr and scales. Run it from the same directory so R can load the shared plotting and table functions.

```bash
python code/python/test_stein_sos.py
```

## Regenerate the benchmarks

The six main experiments use NumPy, SciPy, Clarabel, JAX and BlackJAX. Run the benchmark directly in an environment with these packages. The optional `make bench` shortcut uses uv and a sibling Harlequin checkout. After the run, `make all` uses R to regenerate the figures and first six tables, then builds the PDF.

```bash
python code/python/run_bench.py
make all
```

The supplementary runs use NumPy, SciPy and Clarabel. They write separate CSVs for basin partitioning, grid and quadrature comparisons, fractional optimization and factorization. The R script leaves supplementary tables 7–9 unchanged. The Taylor quadrature comparison uses heuristic floating-point padding.

```bash
python code/python/run_tier1_upgrades.py
python code/python/run_exp_grid_and_quad.py
python code/python/run_exp_cheb_charnes_cooper.py
python code/python/run_exp_rust_backport.py
```

## Related software

Appendix B describes the separate one-dimensional certificate on the real line. The [Rust implementation](https://github.com/Numenomics/numenomics) and [Lean 4 proofs and Kani checks](https://github.com/Numenomics/pudding) are optional resources. The machine proofs do not cover the multidimensional Python hierarchy or NumPy’s elementary functions.
