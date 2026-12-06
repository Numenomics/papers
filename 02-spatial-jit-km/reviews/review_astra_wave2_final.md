# Paper 2 final Wave-2 verification

**Minor Revision.** All seven Wave-2 blockers are resolved. I checked the manuscript, sampler, benchmark driver, R analysis and four tables against the archived results and prior review. This was a source and results check without a fresh benchmark run.

Table 6 attributes sharp-gate occupancy to initialization and reports smooth-gate crossings alongside the weak mixing diagnostics. Tables 4–6 mark KM divergences as unmeasured. Table 2 agrees with the prior quartic replay. The manuscript states the assumptions behind the cube-root heuristic, reports archived CPU rates, and gives the matched seed-0 timings and cache policy for Table 5. The fixed and dynamic fused executors now charge the same modeled cost per segment.

One wording correction remains in the Table 4 discussion (manuscript line 435). MultiSeg leads diagonal NUTS in raw minimum ESS on three of the four moderate targets. On centered Eight Schools it reaches 86.2 versus 91.9. The same paragraph labels 40.31–56.78 s as Stage-2 compilation time, but Table 4 reports total elapsed time. Both corrections require only a prose edit.
