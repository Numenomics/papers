# Round 4 verification

**Minor Revision.** All three Round 3 blockers are resolved. No major or blocking issue remains.

- On each of the five reference targets, KM and NUTS start warmup from the same four Gaussian positions per seed, with standard deviation 0.5. Replaying all 15 KM fits reproduced the archived minimum bulk ESS, minimum tail ESS, maximum R-hat, and failure flags.
- The regression with one frozen coordinate in one chain returns one stuck chain, zero minimum bulk and tail ESS, infinite maximum R-hat, and `has_failure=True`. The healthy fixture also passes after rescaling by 10⁻¹⁶. All 33 archived runs have zero stuck chains and clear failure flags. The three matched-start centered Eight Schools KM runs give a mean minimum bulk ESS of 33.3. The manuscript identifies the custom split-chain estimator and its cap at the draw count.
- Both NUTS variants compile the sampling scan before timing it. KM reuses the 40-step kernel compiled during oscillator warmup. Both timers wait for the draws. All 11 rows of the reference table reproduce from the CSV.

One rounding correction remains at manuscript line 398. The mean oscillator sampling times give 1.988321651 s ÷ 0.056733327 s = 35.0468. Report **35.0×** to one decimal place in place of 35.1×.
