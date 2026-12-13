# Paper 16 · A Two-Phase Posterior Engine with Split-Reference Evaluation

[The manuscript](manuscript/main.typ) describes how Numenomics v0.5.1 (`3b115b7`) fits a sampling plan and how Referee v2 scores independent runs. Section 6 reports an earlier Colab comparison archived in `apin` at `3d6b14a`. The CPU records give a worker path and plan IDs but no engine SHA. The T4 contender runs in JAX. The table cannot establish how the v0.5.1 changes affected performance.

## Build and test

Run these commands from this directory with Typst and Python 3.10 or later.

```bash
make pdf
make html
python3 -m unittest test_populate_bakeoff.py
```

The [Makefile](Makefile) writes PDF and HTML to `manuscript/`. Plain `make` builds the PDF. `make test` discovers the [unit tests](test_populate_bakeoff.py), which cover pairing, aliases, unavailable methods, scorecards and the CLI. The `bench` and `analyze` targets are placeholders.

## Reproduce the table

[The populated JSON](manuscript/bakeoff_pending.json) retains its original filename because Typst, the tests and [the population script](populate_bakeoff.py) use it. The script replaces only the requested columns and optionally `--status`. Without `--out` it updates the input file in place. With a sibling checkout of `apin`, compare a fresh copy in Bash.

```bash
runs=../../apin/data/colab_runs
python3 populate_bakeoff.py \
  --cpu1 "$runs"/sota_bakeoff_cpu1_{dev,val,holdout}.json \
  --cpuN "$runs"/sota_bakeoff_cpun_{dev,val}.json \
  --gpuT4 "$runs"/sota_bakeoff_gput4_{dev,val,holdout}.json \
  --out /tmp/paper16-table.json
diff -u manuscript/bakeoff_pending.json /tmp/paper16-table.json
```

Each cell is the median of external Bias-ESS divided by positive Numenomics Bias-ESS on matching cases. A numeric zero counts. Unavailable methods are skipped. The script can fall back to bulk ESS for older scorecards. All three archived T4 inputs supply Bias-ESS. The command excludes the quarantined eight-thread holdout, the superseded T4 holdout and the separate Friends split. Input selection matters because later files overwrite matching case and method keys.

## Sources

- [Numenomics](https://github.com/Numenomics/numenomics/tree/3b115b7/crates/numenomics-vnext/src/sota) implements discovery, conditional transport, windows and the bridge. Start with `plan.rs` for routing.
- [Pudding](https://github.com/Numenomics/pudding/blob/a98b50a/SOTA_FOUNDATIONS.md) indexes the Lean results. See `lean/Cascade/Audit.lean` for the axiom audit and `lean/ComparatorChallenges/` for the five specifications and open problems.
- [apin](https://github.com/Numenomics/apin/tree/3d6b14a) contains `apin_eval/referee_v2.py`, the split registry, `scripts/colab_bench_gpu_t4.py` and [the frozen artifacts](https://github.com/Numenomics/apin/tree/3d6b14a/data/colab_runs).
- [Harlequin](https://github.com/Numenomics/harlequin/tree/ecb21a0) provides the [2D Atlas](https://atlas.numenomics.com/) and [Eval](https://eval.numenomics.com/). Its `v05_sota` release reports ratios with Numenomics in the numerator.
