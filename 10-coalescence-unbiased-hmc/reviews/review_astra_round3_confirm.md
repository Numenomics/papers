# Paper 10 round-three confirmation

**Accept** for the three items submitted for confirmation. The initialization fix resolves the round-two objection to uncapped execution.

Both estimator paths draw each start with its original key. Each retry uses a fresh split from a stream seeded by `jax.random.fold_in(key, 1)`. Exact mode retries until both starts have finite log density and score. Budgeted mode allows 1,000 attempts per start.

The named regression passed on CPU with the Harlequin interpreter. I repeated it with support restricted to `x > 4` in exact mode. All four functional estimates equaled 1.0, and all four standard pairs met with finite mean estimates. With `x > 5` in budgeted mode, both paths exhausted initialization and returned `tau=-1` and `met=False`. I checked that all three estimate fields, including `est_sq`, contained NaN.

The manuscript reserves Theorem 1’s exactness claim for uncapped runs and describes fully met budgeted batches as having no observed truncation. The 154,034 pilot evaluations comprise 153,628 NUTS leapfrog steps, 402 calibration gradients, and four initial evaluations. Figure 4 and Table 3 are described as a fixed-pool illustration. The multimodal discussion acknowledges positive crossing probability over finite budgets.

One separate round-two reporting item remains open. The two short-chain routines in `run_bench.py` still convert mean gradient counts to integers before returning them.
