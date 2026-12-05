# Round 4 verification

**Minor Revision. No major or blocking issue remains.**

Theorems 1 and 3 now require a finite, strictly positive target density almost everywhere on ℝᵈ. This excludes the half-normal counterexample. Both phases count invalid target evaluations from the initial draw through the last step. I tested NaN, +∞, and −∞ separately. Both planning and execution raised `FloatingPointError` in all three cases.

I replayed all four Rosenbrock seeds for Gaussian Bridge, Lévy Only, and Lévy + Curl. The terminal estimates, pre-clone and incremental maxima, and failed-fit counts reproduce the CSV. The three disputed terminal estimates are 8.5499, 9.0290, and 9.6559. The four-seed means of 6.86 and 7.73 match the table and prose. Gaussian Bridge seed 1 reproduces the incremental maximum of 16.048.

Two small corrections remain in the fitter description and implementation. Name BlackJAX as the reference for tail selection. On Lévy Only seed 2, the archive and BlackJAX give an incremental maximum of 47.204 with 17 failed fits. ArviZ floors the log cutoff and takes strict exceedances, giving 110.898 with 13 failed fits on the same weights. [ArviZ 0.22 implementation](https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/stats.py#L911-L928)

Center the log weights before testing for a constant vector and use exact equality there. Subtracting 10⁷ from every log weight in a test vector changed the local estimate from 1.5075 to `0.0, ok_constant`. BlackJAX gave 1.5075 under both offsets.
