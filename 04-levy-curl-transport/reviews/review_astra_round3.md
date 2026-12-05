# Round 3 soundness review of Lévy-Curl Transport

**Recommendation — Major Revision.** Two findings block acceptance. The finite-step theorem includes targets for which its path-weight identity fails. The Pareto fitter also turns three severe Rosenbrock tail warnings into values near zero. The primary evidence RMSEs survive both findings.

## 1. Restrict the finite-step guarantee to full-support targets

Theorem 1 permits a target that vanishes on a set of positive measure. At any positive intermediate temperature, the geometric bridge then vanishes on the same set. The reverse Gaussian still assigns that set positive mass. The proof telescopes on paths that stay inside the support, then integrates the reverse kernel over all of space. Theorem 3 inherits the missing mass. See `manuscript/main.typ` lines 184–209 and 270–300.

For example, take two Brownian steps of length ½, a standard normal base, a normalized positive half-normal target, unit metric, zero added velocity, and no taming or cloning. At terminal state $y>0$, the reverse kernel for the intermediate state is $N(y/2,1)$. Even if every path that leaves the support retains weight zero, the expected estimate is `∫₀∞ 2φ(y)Φ(y/2) dy = ½ + arctan(½)/π ≈ 0.648`, while the true evidence is 1. In the actual scan, a path that leaves and re-enters adds positive infinity to its previous negative-infinity log weight. A 64-particle execution on this target raised a floating-point error.

Require a finite, strictly positive target density almost everywhere in Theorems 1 and 3. Carry that restriction into the abstract, algorithm, and conclusion. All reported models have positive density in their unconstrained coordinates. Require finite target log values in both phases and check the evaluation flags directly. The planner currently discards them, and execution checks only the final log evidence. With a target returning NaN at one initial draw, I obtained finite log evidence of −0.03028 with `n_nonfinite_lp = 1`. The endpoint switch masked the invalid value. See `levy_curl_transport.py` lines 353–379, 547–557, 998–1003, and 1153–1166.

## 2. Correct the Pareto tail estimates on concentrated weights

At `local_metrics.py` lines 98–103, the fitter replaces the lower quartile of the tail excesses with their mean whenever the quartile is at most 10⁻¹⁵. This changes the parameter grid in precisely the runs where one particle dominates. I replayed the archived keys and evaluated the same terminal weights with the reference calculation and BlackJAX's `psis_weights`. Both gave the values in the last column. [ArviZ reference implementation](https://raw.githubusercontent.com/arviz-devs/arviz/v0.22.0/arviz/stats/stats.py)

| Rosenbrock variant | Seed | Archived k̂ | Reference k̂ |
|---|---:|---:|---:|
| Lévy Only | 2 | 0.1105 | 8.5499 |
| Lévy + Curl | 1 | 0.0998 | 9.0290 |
| Lévy + Curl | 2 | 0.1310 | 9.6559 |

The two four-seed means in the ablation table change from 4.75 to **6.86** and from 3.11 to **7.73**. Step diagnostics also change. For Gaussian Bridge on Rosenbrock, seed 1, the maximum incremental k̂ rises from 3.4048 to 16.048. Use the reference tail selection and fit, and retain an explicit failure status for undefined fits. Regenerate the affected terminal, pre-clone, and incremental summaries and figures. The adaptive Rosenbrock and funnel terminal values and the BLR warning of 4.664 reproduced.

## Round 2 disposition

| Round 2 item | Round 3 check |
|---|---|
| Must 1, raw potential | Finite target values pass through both phases. A −2,000,000 shift on the frozen adaptive Rosenbrock plan changed log evidence by that amount within 2.4 × 10⁻¹⁰. Execution counts sum to zero nonfinite log densities and 14,884 score safeguards. The support and error-handling defect above remains. |
| Must 2, weak expansion | Resolved for fixed positive scale and the stated smooth untamed control. The C² schedule and bounded spatial derivatives through order four exclude both previous counterexamples. The proof centers the Gaussian quadratic term and bounds the even remainders. |
| Must 3–4, distances and SMC | Resolved for the pilot. Both drivers integrate weighted one-dimensional W₁ along matched projections. The baseline uses independent exact draws against the common reference. All seven SMC rows record completion and use final weights for the applicable scores. |
| Must 5–6, cloning and controls | Initial labels follow resampling, and the archive includes pre-clone ESS and stepwise tail summaries. The reliable-regime shading is gone. Tail fitting remains open. The adaptive Gaussian/subordinated × curl off/on comparison is genuine. Attribute the improvements on GMM and Rosenbrock to the tested configurations. The fixed-variant comparison at line 388 cannot isolate jumps or pruning. |
| Should 1–2, timing and uncertainty | Timing uses seeds 1–3 throughout the multimodal table. Call 7.72 s and 7.43 s **first-call elapsed times**, since the timer includes inference. The GPU paragraph now describes historical end-to-end times. Paired differences, seed counts, and per-chain occupancy are present. On GMM, seed 0 favors adaptive W₁ and TVD but has its largest absolute evidence error, 0.39750. Specify the metric at line 396. |
| Should 3–4, evidence and planner | The shipped quadratures reproduced −32.004495 and −195.660736 under the stated prior conventions. The EMA updates, schedule snap, spacing renormalization, and cloning threshold agree with the driver. The 1.995 snap applies to the dynamic schedule builder. A directly supplied constant α bypasses it. |
| Should 5–6, theoretical qualifications and mode mass | The common plan, scale measure, curl qualification, and conditional offspring identity are correct. Keep consistency conditional on a particle-system law of large numbers. Independent transitions alone cannot ensure one under the theorem's arbitrary initial coupling and unbiased resampling. Responsibility weighting is correct. At line 342, the population mean responsibility equals the mixture coefficient. The finite-sample TVD has positive expectation in general. |

I checked the 40 aggregates and 20 paired comparisons against the 160 CSV runs, all 21 external JSON records against their CSV, and all 77 empirical table rows at displayed precision. Those checks establish transcription accuracy. In Figure 3, each point measures one run's absolute **log-evidence error**. Bias is an expectation and cannot be read from an individual point.

**Further rerun needed — diagnostic replay only.** Reuse the original keys to recover the affected weight arrays if they were not retained, then rescore k̂ and regenerate the dependent outputs. The support restriction and prose corrections require no benchmark. No new seeds, external baselines, or GPU timings are needed.
