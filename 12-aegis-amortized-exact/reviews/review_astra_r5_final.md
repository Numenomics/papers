# Paper 12 · Round 5 final sign-off

**Verdict — Major Revision**  
**Major count — 1**  
**Minor count — 0**

**Theorem 2(3) — closed.** The statement and proof both restrict particle consistency to a deterministic schedule, fixed invariant kernels, and multinomial resampling. Both cite Chopin (2002) and Del Moral (2004), cite Gerber, Chopin and Whiteley (2019) for the ordering conditions on systematic resampling, and describe Task 3’s six repairs as empirical results. The Gerber et al. entry is present in the bibliography.

**Benchmark refusal reporting — open at the final Task 2 progress prints.** Task 1 prints absent W₁ values safely. Task 2A preserves `w1_pol = None` on refusal, records `aegis_refused_count` and `aegis_statuses`, and reports the number of finite LOO pairs in `loo_n_complete`. In an in-memory replay of Experiment 2 with five refused repeats, the edit printed successfully and the summary serialized with `mean_aegis_rmse` equal to `null` and `refused_total_count` equal to 5.

With one complete LOO pair, `_safe_loo_pair_stats` correctly returns an absent correlation. Replaying the actual Task 2A and 2B progress prints at `bench_gpu_exp1.py` lines 1584 and 1590 raised `TypeError` because both apply `.4f` to that value. Line 1584 also raised the same error with absent polished W₁ and a finite correlation. These prints run before JSON export. Apply `_fmt_opt` to both Task 2A W₁ means and both LOO correlations, and exercise the final prints with absent values.

**Tests.** All 17 tests passed with `PYTHONDONTWRITEBYTECODE=1 ../../harlequin/.venv/bin/python -m pytest -p no:cacheprovider -q code/python/tests`. The regression test exercises local copies of the helpers and misses the failing prints.
