# Paper 16 · A Two-Phase Posterior Engine with Split-Reference Evaluation

[The manuscript](manuscript/main.typ) describes how Numenomics v0.5.1 selects a sampling kernel during warmup and how independent runs and split references distinguish mean squared error from squared bias. The CPU experiments predate the rank-3 cap above dimension 12. The Tesla T4 experiments use a companion JAX implementation. Neither comparison measures the effect of the v0.5.1 changes.

## Build and test

Run these commands from this directory with Typst and Python 3.10 or later.

```bash
make pdf
make html
python3 -m unittest test_populate_bakeoff.py
```

The [Makefile](Makefile) writes PDF and HTML to `manuscript/`. Plain `make` builds the PDF. `make test` discovers the [unit tests](test_populate_bakeoff.py), which cover pairing, aliases, unavailable methods, scorecards and the CLI. The `bench` and `analyze` targets are placeholders.

## Optional table regeneration

The [table data](manuscript/bakeoff_pending.json) are included. Building and testing require no benchmark runs. To recompute the ratios from archived measurements, use [the population script](populate_bakeoff.py) with a sibling checkout of [apin](https://github.com/Numenomics/apin). The script updates only the requested columns and, if supplied, the status text. Omitting `--out` overwrites the input. This Bash example writes a separate copy.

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

## Optional resources

- [Rust reference implementation](https://github.com/Numenomics/numenomics)
- [Lean 4 proofs](https://github.com/Numenomics/pudding)
- [Interactive 2D visualization](https://atlas.numenomics.com/)
- [Benchmark suite](https://apin.numenomics.com/) and [live results](https://eval.numenomics.com/). The dashboard places Numenomics in the numerator. The paper places it in the denominator.
