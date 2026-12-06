# Paper 12 · Round 4 final verification

**Verdict — Major Revision**  
**Major count — 2**  
**Minor count — 0**

All seven Round 3 minors are closed. Two parts of the major findings remain open. Both can be addressed without rerunning the GPU experiments.

## Major checklist

1. **Theorem 2(3) — open on systematic resampling.** The statement and proof now specify a deterministic tempering schedule and fixed invariant mutation kernels. They cite Chopin (2002) and Del Moral (2004), cite Beskos et al. (2016) for adaptive tuning, and treat Task 3’s six repairs as empirical results. The remaining issue is the phrase “standard multinomial/systematic resampling” in `manuscript/main.typ` line 140. Systematic resampling can fail to preserve consistency for particular input orderings, even with fixed kernels and a fixed schedule. Restrict the theorem to multinomial resampling under the cited SMC assumptions, or state sufficient conditions for the systematic resampler. Task 3 can keep its implementation and empirical claim. [Gerber, Chopin and Whiteley, *Annals of Statistics* (2019)](https://doi.org/10.1214/18-AOS1746)

2. **Refusal propagation — open in the benchmark summaries.** The simulator router excludes zero-mass rows before computing moments, refuses positive-weight NaN or infinite samples, and clears all five certified outputs on refusal. Zero-total-mass LOO returns absent ELPD and SE without a warning. The HMC helper skips the runner when initialization fails. Task 1 and Experiment 2 use fresh fallback draws and retain `failed_zero_mass` at the individual-record stage. I replayed the caller code with injected failures and found two ways to lose the result before export.

   - In Task 2A, one zero-mass first observation returns `elpd_loo=None`. The across-prior correlation at `bench_gpu_exp1.py` line 1488 raises `TypeError` on that value, even if HMC can repair the posterior. When initialization itself fails, line 1064 records NaN for polished W₁ and the per-prior row drops `failed_zero_mass`. Preserve the refusal status and absent estimate, and compute LOO summaries over complete reference/estimate pairs with the count reported.
   - With all five repeats of an Experiment 2 edit refused, the edit row correctly contains `refused_count=5` and `aegis_mean_rmse=None`. The progress print at `bench_gpu_exp2.py` line 984 formats that value with `.4f` and aborts before JSON export. Task 1’s all-refused summary fails the same way at `bench_gpu_exp1.py` line 920. Handle absent estimates in progress output and downstream aggregates, and exercise export with an all-refused group.

   **Task 2B reporting is resolved.** Table 2 and Figure 2 identify per-prior W₁ and MDN-LOO as ungated diagnostics. I recovered W₁ of 0.158952 on 54 accepted cases and 0.154410 on all 60. The 12 five-case LOO averages give Pearson *r* = 0.458078 and MAE = 2.031920 nats. The revised caller clears `log_z_ratio` on refusal. The historical CSV and JSON retain legacy numeric ratios on all seven refused rows, including the stress case. The manuscript identifies the stress value as a pre-update diagnostic.

## Minor checklist

| Round 3 item | Verification |
|---|---|
| 1. Clock boundaries | Task 1 identifies device readiness, host conversion, host resampling and fallback preparation outside the Tier 2 E2E clock. It gives 3,290.49 ms cached and 55.74 ms E2E for the first escalation. Experiment 2 labels 2.66–3.13 s as first-call wall time per edit with the padded forward pass warm. |
| 2. Table 7 | “Broad-Ref. RealNVP + Exact-Lik. PSIS” labels the 0.0150 result. The 0.0142 row adds Tier 2 HMC. The discussion identifies the fitted Task 1 flow and the single Task 5 fit per condition with distinct random keys. |
| 3. Figures and NUTS attribution | The rendered figures read “Bulk ~44%” and “12 Prior Settings (11 Distinct Laws).” The records confirm occupancy spread above 0.25 in 29 of 39 NUTS failures. The text leaves the other ten causes undetermined. |
| 4. MMD | The text specifies leave-one-out kernel sums with standardization and bandwidth fitted on the full reference split. The numerical test matches a manual held-out-row calculation. |
| 5. Laplace | The abstract and comparisons use “float64 Laplace.” The detailed account identifies all four runs that missed the convergence flag. |
| 6. Chopin pagination | The bibliography gives 539–552, matching the [publisher’s record](https://doi.org/10.1093/biomet/89.3.539). |
| 7. Recipe details | Nine equal finite log weights return `insufficient_finite` before the constant-weight exception. The PC-PFN formula includes the initial 10⁻⁴I ridge and the second ridge after inference-time broadening. |

## Verification record

From the paper root, `PYTHONDONTWRITEBYTECODE=1 ../../harlequin/.venv/bin/python -m pytest -p no:cacheprovider -q code/python/tests` passed **16/16** tests. All four embedded module copies matched their package sources byte for byte. An in-memory replay from the archived GPU logs reproduced both JSON files and all 13 CSVs byte for byte. A fresh Typst compile reproduced the HTML byte for byte and the PDF rendering at 36 dpi. The caller failures above come from in-memory branch replays. The 30 archived Experiment 2 repeats all passed Tier 1.
