# Speculative parallel-in-time HMC on a T4 GPU

[HTML](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/11-speculative-parallel-hmc.pdf) · [Blog post](blog/post.md)

This systems note measures the time to run one chain for 350 discarded transitions and 1,400 retained draws. Four chains ran sequentially. Holding a frozen Laplace proposal fixed, a depth-5 tree gave a 1.58× warm speedup on logistic regression. Linear lookahead with eight proposals gave 3.38× on 1,152,000 rows of OSF simulation output. The tree lost its logistic advantage when we included compilation. The runs do not establish time to convergence or throughput with concurrent chains.

## What the measurements cover

- `code/python/bench_colab_gpu.py` implements the timed JAX kernels. Its six targets are logistic regression, UCI Covertype ($N=200{,}000$), curved Student-$t$, a Poisson GLMM, a two-layer Bayesian MLP and non-centered Eight Schools. It also measures batch width, depth, prefix survival and sensitivity to surrogate error.
- `code/python/bench_osf_megascale.py` imports those kernels for a separate five-method run. It omits delayed acceptance and uses timed NUTS as the reference. Only surrogate rows include the shared fit in their four-chain totals. Warm single-chain ratios and ESS/s exclude setup in both experiments.
- `code/python/speculative_hmc.py` re-exports the benchmark functions. `code/python/test_speculative_hmc.py` checks target tails and derivatives, leapfrog reversibility and volume, batched density parity, partial batches, the state-dependent counterexample, delayed acceptance, prefix counts and multi-chain diagnostics including $10^{-10}$ rescaling and stuck chains with $\hat R=\infty$. The banana moment check is empirical. Matched arithmetic gives `0.00e+00` CPU differences. Dense `float64` drafts require identical flags and position error below $10^{-14}$. The T4 `float32` paths diverged.
- `results/` contains JSON summaries, CSVs, vector figures and Typst tables. `code/R/analyze.R` regenerates 4 figures and 5 tables for the six-target suite. The OSF table is separate. For the tuned OSF HMC trajectory length use the method record (5 steps). The protocol field `L_hmc` still says 16. `manuscript/main.typ` and `manuscript/references.bib` contain the note and references.

## Build and test locally

Run these commands from this directory. The PDF uses the saved figures and tables and the shared Typst template in the parent repository. Neither build requires a GPU.

```bash
make pdf  # Write manuscript/main.pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
```

With JAX, NumPy, SciPy and pytest installed, run the CPU tests directly.

```bash
JAX_PLATFORMS=cpu python3 -m pytest code/python/test_speculative_hmc.py -v
```

The `make test` shortcut uses `uv` in a sibling Harlequin checkout. To regenerate the six-target figures and tables from the saved summaries, run `make analyze` with R and the packages ggplot2, dplyr, tidyr, jsonlite, scales and readr. Run `make all` for the analysis and PDF together.

## Run fresh benchmarks on a T4

With the Colab CLI configured, run the six-target suite and extract its summaries. These commands replace the local log, JSON summary and CSV files.

```bash
make bench
python3 code/python/extract_results.py
```

The wrapper saves stdout in `results/colab_t4_run.log`. To keep the raw draws, use an attached runtime or pass `--keep` to the underlying Colab command before starting. Retrieve `/content/gpu_bench_draws.tar` before releasing that runtime. Unpack it into a new `results/draws/` directory and compare each NPZ file's SHA-256 with `draws_archive.files` in the new JSON. This checkout includes the manifest but lacks the original log and NPZ files.

For the OSF run, place `bench_colab_gpu.py` and `bench_osf_megascale.py` together on a T4 runtime with R and run `python3 bench_osf_megascale.py` there. Retrieve `/tmp/osf_megascale_bench.json` and `/tmp/osf_megascale_bench.csv` into `results/` before releasing the runtime. The six-target extractor does not process this output.
