# Paper 5 Wave 2 confirmation

**Minor Revision.** Both numerical fixes pass with the requested Harlequin interpreter on CPU. Two manuscript edits remain.

- The translated Cauchy regression passed. With 32 segments, zero tilt, location 1 and scale `1e-14`, the public routines returned log-mass bounds [−2.664351836041, −2.664268642585]. The analytic log mass at the binary64 box endpoints is −2.664324102483. Segment construction and integration both use the left endpoint as the anchor.
- With NumPy’s `tanh` disabled, `ia_tanh` returned the expected four-ULP outward bounds around scalar `math.tanh` for a scalar input and a 4,097-element array spanning [−20, 20], including clipping at ±1. The manuscript now states the scalar libm assumption.
- The 100D discussion at line 417 now qualifies the acceptance rate. In `manuscript/main.typ`, change “81.2% exact acceptance” in the figure caption at line 387 and the results bullet at line 398 to “81.2% empirical float64 acceptance” as well.
