# Paper 6 final Wave-2 verification

**Minor Revision.** All six Wave-2 blockers are resolved. All 10 Python tests passed. One wording correction remains in the chasm paragraph.

Table 7 agrees with the saved trials. Holonomy detected all 24 NUTS mode drops, including the five that passed split R-hat, and ranked the affected vertex first in 17. The saved SMC occupancy count is zero. Tables 8 and 9 distinguish mean and worst per-run maxima. The manuscript reports all three HMC directional alarms, the 1.52-fold TVD comparison with fallback-only whitening, and the 603-fold and 501-fold RMSE gains for the full configurations. It also identifies the Linespots cross-family quantities as data-dependent normalizers. The planner executes the final increment when the cap binds and records the observed ESS and unavailable pilot variance. The evaluation totals rule out a 350-step ladder in the reported adaptive runs.

In `manuscript/main.typ`, line 352, replace the scale clause with “Adding the fifth predictor to the four-predictor model moves the mode of the marginal log σ density from σ = 83.49 to σ = 1.0345, an 80.7-fold contraction on the σ scale.” The fourth predictor is already present. Direct maximization of the density in σ gives 83.31 and 1.0290.
