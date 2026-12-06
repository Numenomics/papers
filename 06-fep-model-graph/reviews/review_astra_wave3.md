# Paper 6 chasm-edge verification

**Verdict — Minor Revision**

The abstract and results attribute persistent directional lag to both chasm edges, and the results say equal-weight pooling cancels it. The benchmark saves only the maximum directional discrepancy per replicate. All three HMC maxima (13.24, 10.21, 11.80) and all three RMH maxima (15.92, 11.04, 23.68) exceed 3. Report that at least one edge raised an alarm in each replicate. To retain the stronger claims, show signed forward and reverse errors against the reference for each edge alongside the pooled error.

Both bidirectional estimators use the pool splitter at both endpoints. It divides the available draws into disjoint segments and takes every second draw within each. The regression test distinguishes the two execution chains and confirms that each supplies two of the four pools. All 11 tests in the requested module passed with the Harlequin interpreter.

The 12 CSV records agree with their JSON counterparts. Table 8 and the manuscript reproduce the headline comparisons at the stated precision. Mean pairwise RMSE falls from 188.0163 to 0.1055 nats (1,783-fold), with mean HMC Q/df of 1.03. Independent Warp-III has lower RMSE (0.0144 nats), while its mean posterior TVD is 1.14 times the HMC value.
