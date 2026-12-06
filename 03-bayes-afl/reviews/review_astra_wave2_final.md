# Paper 3 Wave 2 final verification

**Minor Revision.** All five blockers are resolved at the level of methods and results. Two wording changes remain. I checked the code, manuscript, tables, and archived run records without rerunning the samplers.

1. Adaptive SMC uses returned particle weights for stage diagnostics and final scoring. The frozen panel has four strict passes. The 1,024-particle correlated-block confirmation reaches β = 1 with error 0.1731 and worst stage k̂ = 0.372, which meets the strict-pass criteria.
2. The benchmark distinguishes logical NUTS steps, synchronized SMC target calls, and nominal Pathfinder forward queries. Figure 5B stacks means. In the results paragraph on evaluation budgets (manuscript line 356), replace “undercount NUTS compute by nearly 2x” with “omit 42% to 47% of logical NUTS steps.” The wrappers do not measure executed NUTS compute.
3. The unsupported 0/41 comparison is gone. The archived records confirm 6/15 pooled silent failures on hierarchical latent-class targets, including 1/3 for diagonal BlackJAX NUTS.
4. Both tables identify raw-IS Pathfinder, and both scoring paths raise an alarm for fewer than eight finite draws. Use “five tested configurations” for collective claims that still say “five production samplers,” including in the abstract. One configuration uses custom raw-importance weighting.
5. Definition 2 restricts equicorrelation to the positive-definite domain and separates control and transformed coordinates. The abstract limits the composition guarantee to linear-growth warps. Proposition 3 identifies the product condition as sufficient.
