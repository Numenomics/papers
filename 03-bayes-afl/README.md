# Paper 03 · Fuzzing Bayesian samplers with invertible pushforward ASTs

[HTML](https://papers.numenomics.com/html/03-bayes-afl.html) · [PDF](https://papers.numenomics.com/pdfs/03-bayes-afl.pdf) · [Blog post](blog/post.md)

Bayes-AFL generates targets with known mixture weights and a direct sampler. To see why that helps, compare `ce_0` and `ce_1` in [the frozen panel](results/panel_programs.json) and [the solver records](results/sota_posteriordb.csv). Diagonal BlackJAX NUTS missed the smaller component on `ce_1` despite reporting a split R-hat of 1.006.

## Build from the archived results

From this directory, `make pdf` compiles [the manuscript](manuscript/main.typ) with Typst using the checked-in figures and tables. The bibliography is in [references.bib](manuscript/references.bib). For HTML, run `typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html`.

`make all` runs [the R analysis](code/R/analyze.R) before compiling the PDF. It rebuilds five vector figures and eight Typst tables with the hierarchical results present. Install ggplot2, dplyr, tidyr, jsonlite, scales, readr and gridExtra. Neither build runs the samplers.

## Rerun the experiments

Place `papers`, `harlequin` and `apin` side by side. The Python scripts import Harlequin's shared metrics and targets. The posteriordb comparisons also read `apin/data` and `apin/models/reference`. Use uv in Harlequin's environment. The archived cross-library run used JAX 0.12.1, BlackJAX 1.7.1 and NumPyro 0.22.0.

Run these commands from the directory containing the three repositories. They overwrite local results. Run `bench` before `sota` to score the newly generated panel. Running `sota` alone uses the existing panel.

```bash
# 1. Run core Python fuzzing, taxonomy, Tier B, 8D co-evolution, and scaling benchmarks
make -C papers/03-bayes-afl bench
make -C papers/03-bayes-afl hier

# 2. Run the cross-library suites and posteriordb comparisons
make -C papers/03-bayes-afl sota

# 3. Generate R figures, Typst tables, and compile manuscript/main.pdf
make -C papers/03-bayes-afl all
```

The equivalent steps use the Python environment in `harlequin`.

```bash
cd harlequin
uv run python ../papers/03-bayes-afl/code/python/run_bench.py
uv run python ../papers/03-bayes-afl/code/python/run_hier_fuzz.py
uv run python ../papers/03-bayes-afl/code/python/run_sota_posteriordb.py
cd ../papers/03-bayes-afl
Rscript code/R/analyze.R
typst compile --root .. manuscript/main.typ manuscript/main.pdf
```

## Where to find each result

- [bayes_afl.py](code/python/bayes_afl.py) defines the eight warps, latent component score, numerical checks, reference solvers, BayesSort generations and greedy reduction. The function `run_pathfinder_is` implements diagonal Laplace IS.
- [run_bench.py](code/python/run_bench.py) writes `bench_results.csv`, `fuzz_trace.csv`, `coevolution_redteam.csv`, `dim_scaling.csv`, `panel_programs.json` and `bench_summary.json` under `results/`. The summary records 77 seconds of wall time for the archived run.
- [run_hier_fuzz.py](code/python/run_hier_fuzz.py) writes `hier_fuzz.csv` and `hier_fuzz.json`. The four reduced candidates came from silent failures. None of the 12 blinded runs failed silently. The saved witness fields describe the parents.
- [run_sota_posteriordb.py](code/python/run_sota_posteriordb.py) writes `sota_posteriordb.csv` and `sota_posteriordb.json`. The 121 runs comprise 50 on the frozen panel, 65 on hand-written targets and six on posteriordb models. The Pathfinder wrapper uses raw importance weights.

Harlequin project 108 has its own eight-iteration score. The Rust runner in `numenomics-algo` uses a different reference solver and reduction predicate. APIN's salted affine transformations and `RefereeV2` belong to a separate evaluation protocol. The [portfolio study](../results/bayes_afl_self_redteam.md) also uses different thresholds.

## Core benchmark in Google Colab

Check out `papers` and `harlequin` side by side and run these cells from their parent directory.

```bash
pip install -q numpy scipy jax jaxlib
```

```bash
python papers/03-bayes-afl/code/python/run_bench.py
```

Inspect `papers/03-bayes-afl/results/bench_summary.json`, `fuzz_trace.csv` and `bench_results.csv`. The other experiments require the full environment described above.
