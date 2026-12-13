# Paper 03 · Fuzzing Bayesian samplers with invertible pushforward ASTs

[Manuscript](manuscript/main.typ) · [Bibliography](manuscript/references.bib) · [Blog post](blog/post.md)

## Build from the archived results

Run these commands from this directory. Both use the checked-in figures and tables and require Typst. Neither runs the samplers.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
```

The outputs are `manuscript/main.pdf` and `manuscript/main.html`.

To regenerate the five figures and eight tables from the archived results, install R with ggplot2, dplyr, tidyr, jsonlite, scales, readr and gridExtra. Run `make analyze` for [the R analysis](code/R/analyze.R) alone or `make all` to rebuild the PDF as well.

## Rerun the experiments

The [target generator and solvers](code/python/bayes_afl.py) require NumPy, SciPy and the shared metrics module. The campaigns also use JAX and shared benchmark targets. The hierarchical and cross-library scripts import BlackJAX and NumPyro. The real-posterior comparisons require model data and reference moments. These shared modules and datasets are outside this directory. The archived cross-library run used JAX 0.12.1, BlackJAX 1.7.1 and NumPyro 0.22.0.

With those dependencies available, run the scripts from this directory. They overwrite results. Run the core campaign first to generate a new panel, or skip it to reuse the archived panel.

```bash
python code/python/run_bench.py
python code/python/run_hier_fuzz.py
python code/python/run_sota_posteriordb.py
make all
```

## Inspect the results

- The [core campaign](code/python/run_bench.py) records the [search trace](results/fuzz_trace.csv), [solver outcomes](results/bench_results.csv), [8D searches](results/coevolution_redteam.csv), [scaling results](results/dim_scaling.csv), [frozen panel](results/panel_programs.json) and [summary](results/bench_summary.json).
- The [hierarchical campaign](code/python/run_hier_fuzz.py) saves [12 blinded runs](results/hier_fuzz.csv) and [reduction details](results/hier_fuzz.json). The reference scores describe the parents of the four reduced targets.
- The [cross-library suite](code/python/run_sota_posteriordb.py) saves [solver records](results/sota_posteriordb.csv) and [run details](results/sota_posteriordb.json). Compare `ce_0` and `ce_1` to see how diagonal BlackJAX NUTS missed the smaller component despite reporting a split R-hat of 1.006 on `ce_1`.
