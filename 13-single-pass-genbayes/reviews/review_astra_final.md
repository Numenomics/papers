# Paper 13, Round 4 verification by Referee 2

| Verdict | Major count | Minor count |
|---|---:|---:|
| Minor Revision | 0 | 3 |

Both Round 3 majors are closed. Two Round 3 minors need corrections. The cross-check against the released CSVs identified one further minor regression in the timing prose.

## Verification checklist

- **Major 1, closed.** The 24-observation Gaussian example with `a=2.7035866955822536` and `default_rng(1)` returns `unconverged_root`, `pass_flag=False`, and `samples_psand=None`. The boundary override also suppresses draws for this failed interior root. A NaN in one of three anchors returns `mbar_failed` with and without LOO, before overlap eigendecomposition.
- **Major 2, closed.** Theorem 1(b) now assumes that the normalized sum of outer products of cluster-score means vanishes. For the alternating singleton example that sum equals one, so the hypothesis excludes the counterexample. The local uniform bound on the cluster meat controls evaluation at the fitted mean. The PSIS remark uses truncation to establish fixed-data moment convergence and removes the unsupported root-$N$ rate.
- **Minor 1, closed.** The manuscript limits the implemented selector's affine invariance to coordinate systems that pass numerical screening. The identity example returns `(1, True)`. The Round 3 shear returns `(nan, False)`.
- **Minor 2, partly resolved.** The specified four length-500 antithetic chains give bulk ESS 6,602.05999 at both scales. The direct-refit mean MCSE uses the original draws. The divergence accumulator counts shared draws once and includes all 50 Experiment 1 and 30 Experiment 2 direct refits. The total is zero post-warmup divergences. One reference-ESS discrepancy remains below.
- **Minor 3, closed.** The three Poisson accumulators cover training and test designs. The recorded maxima are 7.9068 for truths and primary draws, 5.66227 for direct refits, and 7.71541 for inner CV. Each is below 20. The manuscript qualifies the generating coefficient as an approximate population target for the extended loss.
- **Minor 4, partly resolved.** The Experiment 4 minimum gap is 0.06593177. The selected LOO regime means range from 0.29860607 to 0.40995276. The R0 mean widths round to 0.331 and 0.327. These agree with the revised prose. Two passages still extend the empirical PSIS claim beyond the evaluated grid.

## Three minor corrections

1. **Match the reference ESS at the end of the lag sequence.** For `x = np.random.default_rng(123).normal(size=(4, 12)) + np.arange(4)[:, None]`, the paper gives **22.45382** and the ArviZ v0.22.0 calculation gives **17.62308**. The paper stops at `t < N - 5` and adds a trailing even lag only after a rejected pair. ArviZ uses `t < N - 3` and also applies its terminal-lag rule when the loop exhausts the available lags. For odd lengths, ArviZ splits into the first and last halves, omitting the middle draw. The paper drops the final draw. Align both cases and retain the scale-independent degeneracy check. The existing 6,602.06 fixture reaches the common ESS ceiling of $2000\log_{10}(2000)$ and passes despite these differences. [Paper implementation](../code/python/samplers.py#L109) · [ArviZ v0.22.0 diagnostics source](https://python.arviz.org/en/v0.22.0/_modules/arviz/stats/diagnostics.html)
2. **Limit empirical certification to evaluated temperatures.** The introduction still says the diagnostics “certify weight stability across the entire path” (line 37). The methods imply that Theorem 2's spacing can certify empirical behavior between grid points (line 120). Use the same distinction already present in Theorem 2(c). The benchmark checks the 50 grid points and the selected rate. The continuum bound concerns exact population mixture weights. [Manuscript](../manuscript/main.typ)
3. **Refresh the Experiment 3 timing prose.** Pairing CV and bridge times by split gives the values below. Table 3 already agrees with the CSV. Update the Table 4 caption, both results paragraphs, and the conclusion's upper speedup of 8.2×. The Epilepsy split mean for the same-meat plug-in also rounds to 142 ms (the text says 166 ms). [Split measurements](../results/exp3_real_splits.csv) · [Full-data measurements](../results/exp3_epil_full.csv)

   | Comparison | Released bridge / CV time | Mean paired CV speedup | Current prose |
   |---|---:|---:|---|
   | Boston, 40 splits | 397 / 3,188 ms | 8.13× | 404 / 3,269 ms, 8.21× |
   | Epilepsy CR1, 40 splits | 259 / 2,043 ms | 7.84× | 302 / 2,216 ms, 7.39× |
   | Epilepsy CR1, full fit | 325 / 2,707 ms | — | 449 / 3,360 ms |

**Reproducibility.** All 19 tests passed in 14.83 seconds with `PYTHONDONTWRITEBYTECODE=1` and `pytest -p no:cacheprovider`. From the ten released CSVs, I regenerated all six tables (116 data rows) and the analysis JSON in memory. All matched. I independently counted 1,022 residual-bearing rows, 912 calibration calls, and 871 anchor draw sets. The HTML compiled to standard output matched the released HTML byte for byte. The timing comparisons use the released measurements.
