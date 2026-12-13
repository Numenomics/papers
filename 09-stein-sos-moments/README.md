# Paper 09 · Stein-constrained Lasserre moment-SOS hierarchies

[Read the paper](https://papers.numenomics.com/html/09-stein-sos-moments.html) · [Download the PDF](https://papers.numenomics.com/pdfs/09-stein-sos-moments.pdf)

How much posterior mass lies in each mode? In the deep double well, four NUTS chains stayed in the positive mode with a split R-hat of 1.000. The order-10 moment relaxation gave a wide interval for the mean, $[-0.7241,0.7313]$. Splitting the domain at zero and using the common even part of the potential to compare basin masses narrowed it to $[0.25697,0.25711]$.

## What the bounds cover

On $[-1,1]^d$, integration by parts with $(1-x_i^2)x^\beta$ eliminates the two faces perpendicular to coordinate $i$. The resulting Stein equations constrain moments without requiring the normalizing constant. The Python verifier reconstructs each Gram matrix as an exact product $BB^\top$ and charges the full coefficient residual against the bound. Thermodynamic integration bounds $\log Z$. A change of variables covers Student-$t$ examples whose transformed densities have product Jacobi weights and a smooth bounded remainder.

The six main experiments record 113 deterministic rows. Of these, 80 use rational arithmetic for the polynomial inputs as represented, including binary64 coefficients. The other 33 depend on an unproved two-ULP accuracy assumption for NumPy elementary functions. After removing six repeats and two rows without Stein equations, 105 rows remain. Reference values check the implementation. Agreement alone cannot certify a bound.

## Replay and reproduction

From this directory, run the following command with Python and NumPy to check both endpoints and the maximum residual norm for each of the 50 Experiment 1 rows. It reads `results/data/certificates_exp1.npz` and the CSV without invoking Clarabel. Only Experiment 1 includes archived factors and multipliers.

```bash
python code/python/replay_exp1.py
```

With Typst installed, `make pdf` builds the manuscript from the checked-in figures and tables. To reproduce the main experiments and regenerate the first six tables, use the sibling Harlequin checkout, uv, R with ggplot2, dplyr, tidyr and scales, and Typst.

```bash
make bench
make all
```

The supplementary runs are separate. From this directory, use an environment with NumPy, SciPy and Clarabel. The regression tests also invoke R.

```bash
python code/python/test_stein_sos.py
python code/python/run_tier1_upgrades.py
python code/python/run_exp_grid_and_quad.py
python code/python/run_exp_cheb_charnes_cooper.py
python code/python/run_exp_rust_backport.py
```

These four runners write the basin, grid and quadrature, fractional SDP, and factorization CSVs. The R script leaves the checked-in supplementary tables 7–9 unchanged. The Taylor quadrature comparison uses heuristic floating-point padding.

## Rust and formal verification

The Rust implementation covers a separate one-dimensional problem on the real line. In Numenomics, `crates/numenomics-algo/src/stein_sos.rs` proposes polynomial and triangular Gram factors. In `crates/numenomics-core/src/cert.rs`, `SteinSosVerifier/v2` checks the target and reconstructs both polynomial identities using signed `Dyadic` values with base-$2^{32}$ limbs. Each nonzero residual coefficient of degree $k>0$ must meet the tolerance and have a supplied bound on $\mathbb E|X|^k$. The verifier assumes those bounds are valid, rounds the resulting margins outward and returns its own endpoints only after checking the claimed interval.

In Pudding, `lean/Cascade/SteinSosCert.lean` proves the mathematical certificate under the hypotheses in `Milestone4Spec.lean`. The proofs in `CertFloatingPoint.lean` cover the abstract outward-rounding and limb truncation specifications in `Milestone5Spec.lean`. The Kani harnesses in `rust-verify/kani/src/cert_kani.rs` check mirrored interval operations and truncation from four limbs to three. Their scope excludes the full Rust execution, the multidimensional Python hierarchy and NumPy's elementary kernels.

[Harlequin](https://atlas.numenomics.com) project 55 fits polynomial potentials on a grid and checks extra points. Project 39 trains a generator from scores. The [APIN audit arena](https://apin.numenomics.com) measures how well diagnostics detect faulty draws. Each answers a different question from replaying a moment certificate.
