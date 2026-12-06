# Paper 8 Loop-2 soundness verification

**Verdict — Minor Revision.** The sparse reconstruction reached float64 precision on all three test models. The 202-dimensional reference calculation reproduced the saved log evidence, and seed 2 exercised the intended fresh-IID fallback. Three reporting changes would align the paper with the implementation.

1. Qualify “exact sparsity pattern” in the abstract and method. The union of two thresholded numerical Hessians can miss an edge that vanishes near both probes or becomes active elsewhere. Recovery is exact wherever the frozen graph contains every nonzero edge. Describe χ as the number of colors used by the greedy algorithm. The algorithm supplies no minimality certificate.
2. Describe the reference as numerical quadrature. The outer rule in `build_poisson_glmm_d202` gives equal weights to an endpoint-inclusive grid. Calling it midpoint quadrature on the stated bounds misidentifies the nodes. Report the largest observed log-evidence change as approximately 1.10 × 10⁻⁷ nats. The literal upper bound of 1.1 × 10⁻⁷ is slightly too small. The check covers log evidence and means. It discards the coarse and intermediate SDs.
3. Label the polished mean as “Stein CV / IMH” for the 202-dimensional benchmark. The JSON and run CSV label seed 2 “Stein CV,” and the main table carries that label into the average. That seed contributes an IMH mean with standardized error 0.10336. Seeds 0 and 1 contribute Stein estimates with errors 0.04266 and 0.03061. The reported average of 0.059 is correct.

## Hessian recovery and proposal law

For each edge the recovery plan selects a row with exactly one neighbor of the source color. The HVP in that row isolates the edge value, which the scatter copies to both symmetric positions. Proper coloring isolates the diagonal in its own color. Against dense `jax.hessian`, the maximum absolute difference divided by the maximum absolute dense entry (denominator floored at one) was 1.30 × 10⁻¹⁶ for Linespots (6 colors) and 1.90 × 10⁻¹⁶ for Poisson (2 colors). The AR(1) maximum absolute difference was zero (3 colors).

Each active Newton row starts from the frozen warm start, solves with the lower Cholesky factor and its transpose, and tracks its own step length and acceptance. The final curvature is evaluated at the returned point. Drawing a conditional displacement with the inverse transposed factor and scoring it with the same precision and determinant preserves the conditional proposal density even if curvature recovery or mode finding is approximate. Factorization still costs cubic time in the inner dimension.

The raw numerator is the original joint target. The denominator uses the frozen outer mixture and the normalized conditional proposal. The manuscript's exact-marginal qualification matters for clipped Sobol draws. IMH explicitly selects the IID outer sampler, draws fresh conditional noise, and uses the candidate-to-current raw weight ratio. This gives an invariant kernel. The finite chain starts from a resampled diagnostic draw.

## Poisson benchmark and results

The priors are proper and each observed Poisson probability is bounded by one. The guards on log scale and latent values restrict support further, and a neighborhood of the origin has positive mass. Thus the implemented normalizer is finite and positive. Rebuilding the target gave log evidence −252.0824272135787. Relative to the wide 129 × 129 grid with 160 Hermite nodes, the 65 × 65 and 97 × 97 grids shifted log evidence by 9.726 × 10⁻⁸ and 1.102 × 10⁻⁷ nats. The larger standardized mean shift was 8.409 × 10⁻⁷.

The JSON, run and summary CSVs, three Typst tables, and manuscript agree on the 1 + 201 partition, two colors, and one fallback in three seeds. In seed order the Pareto estimates were 0.659, 0.621, and 0.850. Seed 2 accepted 34.90% of fresh proposals. The recorded polished runs averaged 35,476 evaluations and 12.0 seconds, compared with 106,527 and 8.3 seconds for NUTS. These are checks of the saved timings. I reran the quadrature and tests only.

The requested test module passed all 9 tests in 25.22 seconds using the specified Harlequin interpreter. A separate run of the sparse Hessian test produced the errors above.
