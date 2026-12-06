# OSF mega-scale benchmark review

**Verdict — Minor Revision**

The caption of the OSF table in `manuscript/main.typ` presents maximum R-hat ≤ 1.0069 and pooled minimum Bulk-ESS ≥ 290.9 as the study gate. These are the observed extrema. The paper defines the gate as R-hat < 1.02 and pooled minimum Bulk-ESS ≥ 100. All five methods pass. Revise the caption to distinguish the criteria from the measurements.

The CSV and JSON agree across all five methods for the full 1,152,000-row, 60-column Tesla T4 run. The table reproduces the reported values at its displayed precision. Serial Surrogate sets both convergence extrema. Linear-Lookahead and Binary-Tree achieve 3.38× and 2.05× the serial speed, respectively, using mean warm single-chain times. The NUTS-to-Linear warm time ratio is 91.59269 / 0.81229 = 112.76. Their minimum Bulk-ESS rates are 4.06 and 94.41 per second, displayed as 4.1 and 94.4.

The four-chain cold totals include compilation. NUTS takes 401.53 s, Linear 43.70 s and Tree 49.84 s, giving cold speedups of 9.19× and 8.06×. The JSON specifies float32 GPU kernels and float64 diagnostics. The manuscript discloses 132 Linear and 168 Tree flag differences against Serial Surrogate across 7,000 transitions each. Both exact-gradient baselines report zero divergences. The surrogate rows mark that diagnostic as unavailable.
