# BayesFlow comparison, Round 2

**Verdict — Minor Revision.** One sentence in the SLCP results assigns a cause that the archived comparison cannot identify. End that paragraph after the subgroup means, or say that residual error was larger among the nine observations selected for escalation. The gate selects harder observations, so the two groups alone cannot establish how much error the finite SMC budget caused. This edit requires no rerun.

The Bernoulli GLM now uses nine lagged columns of the fixed stimulus, intercept variance 2 and filter precision FᵀF. The SLCP simulator and likelihood both add 10⁻⁶ I₂ to the covariance. Neither floors the model standard deviations. These constructions agree with the [upstream GLM](https://github.com/sbi-benchmark/sbibm/blob/main/sbibm/tasks/bernoulli_glm/task.py) and [upstream SLCP](https://github.com/sbi-benchmark/sbibm/blob/main/sbibm/tasks/slcp/task.py).

The archive records maximum split-Rhat 1.0057 and zero divergences for four-chain BlackJAX NUTS on the GLM. SLCP uses 4,096 particles and 20 rejuvenation steps per stage, with a completion assertion at β ≥ 1 − 10⁻⁶. Repeating the reference with a second seed across all 15 observations gave mean reference-to-reference C2ST 0.501 (maximum 0.518). This checks stability across seeds of the same sampler.

All fields in the 12 summary CSV rows match JSON. The 180 observation rows reproduce the C2ST and MMD means and sample SDs. All 12 Table 8 rows agree at displayed precision. The 8,100 ECDF rows reproduce the in-band fractions. Aegis passes Table 8’s global Bonferroni KS + DKW check on SLCP and the GLM, with 2/5 and 9/10 coordinates, respectively, inside Figure 6B’s within-coordinate 95% Monte Carlo band.

The manuscript discloses Aegis’s inference-time likelihood access and the simulator-only BayesFlow baselines. It describes the clipped multiscale MMD on 500 draws and identifies 0.798 as the Gaussian expectation of |Z|. The reported SLCP subgroup C2ST means agree with the archive at displayed precision (0.563 accepted, 0.666 escalated). I checked the implementation and archived summaries without retraining or regenerating posterior draws.
