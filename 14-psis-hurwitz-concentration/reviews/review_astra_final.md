# Paper 14, Round 4 referee sign-off

| Verdict | Major count | Minor count |
|---|---:|---:|
| Minor Revision | 0 | 1 |

Both Round 3 major findings are resolved. The only remaining correction concerns the numerical domain reported by the two frontier solvers.

| Round 3 item | Status | Verification |
|---|---|---|
| Major 1. Concentration bound | Resolved | At the reported small-shape counterexample, the bound is 0.684709287152. An independent calculation gives the gamma lower bound 0.020355056110. All 120 archived bounds agree within \(1.11\times10^{-11}\) relative error. No empirical point estimate exceeds its recomputed bound. |
| Major 2. Variance decomposition | Resolved | At \(S=200000, M=199998, k=0.002\), the evaluator returns a body variance of \(1.250006300010712\times10^{-27}\). Independent integration of the conditional variance against the beta density gives \(1.250006300010710\times10^{-27}\). Both components are nonnegative, and their floating-point sum equals the returned total, \(2.0080241101048385\times10^{-16}\). |
| Minor 1. Clipped bias share | Resolved | All 12 archived rows at \(k=0.30\) and \(0.50\) give `th_cap_bias_sq_limit = 0.0`. The evaluator distinguishes clipping-loss variance from total clipped variance. The abstract restricts uncapped bias dominance to \(1/2<k<1\), and the discussion gives the boundary SD as \(\Theta(\sqrt{\log(S/M)/S})\). |
| Minor 2. Degenerate Hall case | Resolved | Theorem 4 treats exact translations sample by sample. For an additional \(o(1)\) quantile remainder, the common-uniform coupling and bounded score derivatives give an \(o_p(M^{-1/2})\) perturbation of the average score when \(\sqrt M/(S/M)^k\) stays bounded. This preserves the centered limit for the regular root. |
| Minor 3. Fisher ordering | Resolved | The abstract, Figure 4 subtitle, and discussion qualify the ordering by operating point. The archived curves reproduce both reversals cited in Round 3. Fisher versus composite gives 71.77% versus 70.61% false-safe rates on near-boundary Pareto at 5% false alarms, and 95.0% versus 89.6% on Gaussian at 0.1%. |
| Minor 4. Frontier solvers | Open | At \(S=100,\epsilon=10^{-20}\), the log-shape solvers give \(2.90283715894\times10^{-18}\) for bias and \(1.11720565220\times10^{-19}\) for RMSE. The fixed lower endpoint still causes the incorrect no-root report described below. |
| Minor 5. RMSE gains | Resolved | Across the six archived scalar-evidence comparisons at \(S=50000\) and \(k\in\{0.80,0.90\}\), the PSIS-to-offset RMSE ratios span 1.185452 to 1.528746. The analytic ratios span 1.145188 to 1.535961. These reproduce the published ranges of 1.19×–1.53× and 1.15×–1.54×. |
| Minor 6. Partial-run JSON | Resolved | I exercised the `--only exp3` entry point with the experiment worker stubbed and output captured in memory. All 11 summary fields from skipped experiments retained their values and JSON types, including 24 ROC records, all four Eight Schools summary fields, and all 12 null Radon cutoffs. |

**Remaining correction.** Both frontier solvers stop at \(k=10^{-100}\), yet their docstrings claim support for “arbitrarily small eps.” At \(S=100,\epsilon=10^{-110}\), each raises `No root in (0, 1)`. Extending the bracket on the same residuals gives representable roots of \(2.90283715894\times10^{-108}\) and \(1.11720565220\times10^{-109}\), respectively. Keeping the floor is acceptable if both docstrings state the supported search interval and both exceptions identify an out-of-range root.

**Regression check.** All 17 tests passed with `PYTHONDONTWRITEBYTECODE=1 ../../harlequin/.venv/bin/python -m pytest -p no:cacheprovider -q code/python`. All 58 archived oracle total variances agree with the evaluator to relative error below \(9.4\times10^{-11}\).
