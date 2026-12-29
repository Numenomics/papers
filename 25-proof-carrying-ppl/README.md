# Proof-Carrying Compilation for Probabilistic Programming: Exact Measure-Preserving Structural Passes with Minimal-TCB Certificate Replay

Standalone method manuscript developing proof-carrying compilation for probabilistic programming languages:

- **Pass 0 static type and broadcast discipline** enforcing order-preserving subsequence dimension broadcasting and exhaustive `Bool` typing across type-checking, lowering, and reference evaluation.
- **Exact unnormalized-measure soundness** ($\nu.\mathrm{bind}\,K = \mu$) preserving both posterior expectations and exact marginal evidence under sequential Markov-kernel composition (Theorem 1).
- **Eight certified constrained-frame structural passes** mechanized in Lean 4 (within a 4,490-theorem/lemma Lean 4 corpus---4,375 core on Lean 4.37.0 + 115 overlap on Lean 4.24.0, including 7 same-line `@[simp]` declarations; 4,483 line-leading---with 0 `sorry` across the core and overlap libraries, excluding statement-only challenge stubs, and 0 custom axioms; 299 axiom-audited compiler declarations): expression-level floating-point stabilization, exact HMM forward marginalization with FFBS reconstruction and single-sweep deletion LOO, centered 1D and multivariate Cholesky/augmented-QR quadratic elimination, scale-singularity-free 1D and multivariate non-centered quadratic elimination, multi-observation masked affine-Gaussian elimination with $0 \cdot \mathrm{NaN}$-safe pre-read branching, and automatic hierarchical Gaussian non-centering under arbitrary measurable likelihoods (Theorems 2–8).
- **Support exhaustiveness and exact normalization provenance** with four necessary counterexamples (Theorems 9–10).
- **Minimal-TCB replay verification, sound lowering, and two-layer differential verification** with canonical SHA-256 certificate chaining, a decoupled $O(\text{nodes})$ overflow-checked Farkas linear-arithmetic proof checker, branch-isolated short-circuiting and lane-sliced lowering with branch-free domain/overflow witness guards, Layer 1 grammar-directed AST/DAG fuzzing (with primal-to-gradient central finite-difference checks and structural linearity guards) + Layer 2 23-value IEEE-754 edge-value matrix (finite/non-finite primal parity, compiled-gradient HVP finite differences, and IR-level scalar derivative comparisons with explicit exclusions), and a three-tier assumption ledger (`Proved` / `Tested` / `Assumed`).

## Building

```bash
make pdf
```

Requires Typst 0.15+.
