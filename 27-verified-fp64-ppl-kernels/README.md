# Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation

This directory contains the Typst manuscript and bibliography for Paper 27.

## Scope

The paper develops a unified synthesis-and-verification methodology for IEEE-754 binary64 numerical kernels, smooth constrained parameter bijectors, coupled forward-over-reverse Hessian-vector products (HVPs), and geometric integrator arithmetic in probabilistic programming:

- **Stabilized log-density, link, SIMD, and reverse-mode primitives (Theorems 1–2):** Sharp asymptotic tail bounds for `log_softplus` beyond $|x| > 37$, overflow-free reciprocal-scaled Cauchy and square-root-ratio Student-$t$ `log1p`, negative-tail `cauchit_inv`, cancellation-free `log_sigmoid`, Mächler-branched log-space Kumaraswamy inverse CDF and log-PDF tails, IR-layer subnormal-preserving `softplus`/`sigmoid`, exact $\pm\infty$/NaN-parity portable/AVX2+FMA `log_add_exp`, `log1p`-shifted `log_sum_exp`, and overflow-safe reverse-mode division adjoints.
- **Curvature-bounded and tail-stable bijectors (Theorems 3–4):** Mean-centered `OrderedSoftplus` with unimodular centering matrix, exact Fréchet log-Jacobian $-\sum_{j=1}^n \mathrm{softplus}(-u_j)$, and uniform curvature cap $1/4$ (contrasted with `OrderedExp`); DAG-derived dependent triangular bijectors (instantiated on GARCH(1,1) stationarity); and tail-stable Cholesky-correlation, log-space stick-breaking simplex, symmetric nearer-bound interval, and orthonormal Helmert zero-sum transforms.
- **Tail-stabilized exact second-order AD and integrator arithmetic (Proposition 5 & Theorem 6):** Coupled forward-over-reverse HVP with constrained-transform pullback, signed normal log-CDF/CCDF second derivatives with three-term Mills' ratio asymptotics for $|x| > 30$, exact softmax Hessian weights, conditional-branch tangent frames, overflow-safe `Div` HVP partials, branch-free finite-value domain guards `assert_finite(v) = assert_pos_finite(|v| + 1)` preserving atomic `tanh` precision at $10^{-308}$, narrowly scoped `AssertPosFinite` HVP tangent handling with left-associated $(g \cdot d_2) \cdot \dot{a}$ accumulation, position-only leapfrog reversibility and Lebesgue volume preservation (with initial-state gating counterexample), and exact 23-bit binary32 midpoint uniform representability.

Core real-algebraic, derivative, range, symbolic tail-bound, curvature, triangularity, bijector-identity, and geometric-integrator theorems are machine-checked in Lean 4 under standard axioms alone (within a 4,490-declaration attribute-aware proof base—4,375 core on Lean 4.37.0 plus 115 overlap on Lean 4.24.0; 4,483 line-leading; zero `sorry` across `lean/src` and `overlap`—excluding statement-only challenge stubs in `lean/challenges`—and zero custom axioms; 167 declarations directly backing this paper), while the reverse-mode division adjoint (Theorem 2(6)), argmax-excluded `log_sum_exp` (Lean mechanizes a general shift lemma in the SBI module), `log_add_exp` partial derivatives (Theorem 2(7)), explicit decimal bound evaluations (`4.3e-17`, `2.4e-18`), global $C^\infty$ regularity in Theorem 3(1) (Lean proves the Fréchet derivative), equality with $\ln|\det J|$ in Theorem 4(b) (Lean proves the underlying weight and sum identities), and Proposition 5's HVP derivations are established analytically in the manuscript. Mechanized and analytic results are paired with an exhaustive 23-value IEEE-754 edge-value differential test matrix (with documented lowering exclusions and smooth-point HVP restrictions), 60-digit `mpmath` reference tables, 24 MIR verification units (29 seeded mutants) and 19 kernel Miri tests in `numenomics-kernels`, per-coordinate ULP resolution arbitration, and a 32-model (1,152-run) cross-library MCMC benchmark suite evaluated with true split-reference Bias-ESS/s (100.0% reliability on white-box, 96.1% black-box, 98.1% direct-native with 2 flagged runs, and zero silent failures across all three).

## Building

From this directory:

```bash
make pdf
```

To also build the HTML5 output:

```bash
make html
```
