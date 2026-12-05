# Round 5 verification

**Accept.** Both Round 4 blockers are resolved. No major or blocking issue remains in this review.

- At `M = 2**34`, the mass routine cancels the peak terms before adding the normalized log integral. Eager and JIT execution both returned `-1.074862327`, within `1e-9` of the analytic log mass on `[M, M+1]`.
- When the target returns the captured scalar `c = jnp.array(2.0)` directly, the CROWN backward pass adds its signed value to the intercept even when the trace has zero equations. The public evidence routine returned bounds of `[1.040083666, 2.000000000]` (rounded). The unrounded bounds enclose the exact log evidence of 2.

All nine tests in `test_round3_regressions.py` passed on CPU with float64 using the specified Harlequin interpreter, including all seven earlier regressions.
