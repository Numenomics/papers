# Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation

This directory contains the Typst manuscript and bibliography for Paper 27.

## Scope

The paper develops a unified synthesis-and-verification methodology for IEEE-754 binary64 numerical kernels, smooth constrained parameter bijectors, coupled forward-over-reverse Hessian-vector products (HVPs), and geometric integrator arithmetic in probabilistic programming:

- **Stabilized log-density, link, SIMD, and reverse-mode primitives (Theorems 1–2):** Sharp asymptotic tail bounds for `log_softplus` beyond $|x| > 37$, overflow-free reciprocal-scaled Cauchy and square-root-ratio Student-$t$ `log1p`, negative-tail `cauchit_inv`, cancellation-free `log_sigmoid`, Mächler-branched log-space Kumaraswamy inverse CDF and log-PDF tails, subnormal-preserving vectorized `softplus`/`sigmoid`, exact $\pm\infty$/NaN-parity portable/AVX2+FMA `log_add_exp`, `log1p`-shifted `log_sum_exp`, and overflow-safe reverse-mode division adjoints.
- **Curvature-bounded and tail-stable bijectors (Theorems 3–4):** Mean-centered `OrderedSoftplus` with unimodular centering matrix, exact Fréchet log-Jacobian $-\sum_{j=1}^n \mathrm{softplus}(-u_j)$, and uniform curvature cap $1/4$ (contrasted with `OrderedExp`); DAG-derived dependent triangular bijectors (instantiated on GARCH(1,1) stationarity); and tail-stable Cholesky-correlation, log-space stick-breaking simplex, symmetric nearer-bound interval, and orthonormal Helmert zero-sum transforms.
- **Tail-stabilized exact second-order AD and integrator arithmetic (Proposition 5 & Theorem 6):** Coupled forward-over-reverse HVP with constrained-transform pullback, signed normal log-CDF/CCDF second derivatives with three-term Mills' ratio asymptotics for $|x| > 30$, exact softmax Hessian weights, conditional-branch tangent frames, overflow-safe `Div` HVP partials, branch-free finite-value domain guards `assert_finite(v) = assert_pos_finite(|v| + 1)` preserving atomic `tanh` precision at $10^{-308}$, narrowly scoped `AssertPosFinite` HVP tangent handling with left-associated $(g \cdot d_2) \cdot \dot{a}$ accumulation, position-only leapfrog reversibility and Lebesgue volume preservation (with initial-state gating counterexample), and exact 23-bit binary32 midpoint uniform representability.

All algebraic, derivative, range, curvature, triangularity, and asymptotic identities are machine-checked in Lean 4 under standard axioms alone (within a 4,490-declaration attribute-aware proof base—4,375 core on Lean 4.37.0 plus 115 overlap on Lean 4.24.0; 4,483 line-leading; zero `sorry` and zero custom axioms; 167 declarations directly backing this paper), paired with an exhaustive 23-value IEEE-754 edge-value differential test matrix (with documented lowering exclusions and smooth-point HVP restrictions), 24 MIR verification units (29 seeded mutants) and 19 kernel Miri tests in `numenomics-kernels`, per-coordinate ULP resolution arbitration, and a 32-model (1,152-run) cross-library MCMC benchmark suite evaluated with true split-reference Bias-ESS/s.

## Building

From this directory:

```bash
make pdf
```

To also build the HTML5 output:

```bash
make html
```
