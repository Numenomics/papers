# Paper 6, Round 4 verification

**Accept.** Both Round 3 blockers are resolved. No major or blocking issue remains.

The blinded control passes every edge through `_run_edge_with_plan` with its frozen tier and production random key. Only the selected edge receives shifted source draws. The replay retained all three bidirectional SMC edges and reproduced the manuscript and JSON counts: 10 of 12 trials raised an alarm, and the audit uniquely identified the corrupted edge in 8 of those 10 trials (8 of 12 overall). Table 2 reports the separate injected-shift experiment.

All three BAR regression tests passed. With the Round 3 offset of +10⁸, the fixed-point and bracketed solves both met the 10⁻¹⁰ residual tolerance. The tests checked the shifted root, weights, and overlap, rejected an out-of-tolerance fallback, and forced BAR failure in frozen execution and attachment. Both paths raised before reconciliation. Pilot routing escalated to SMC. I also forced a failed solve in the coupled independent bridge and confirmed that it raised before using the estimate.

I reran all three matched-topology replays. Each used 59,392 fresh density evaluations on the frozen 31-edge plan, excluding historical pilot calls. The per-seed CSV, JSON summary, Table 5, and manuscript agree.
