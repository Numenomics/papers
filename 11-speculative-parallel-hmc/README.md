# Paper 11 · Speculative parallel-in-time HMC on a T4 GPU

[HTML](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/11-speculative-parallel-hmc.pdf) · [Blog post](blog/post.md) · [Sampler Atlas](https://atlas.numenomics.com)

This systems note measures the time to run one chain for 350 discarded transitions and 1,400 retained draws. Four chains ran sequentially. Holding a frozen Laplace proposal fixed, a depth-5 tree gave a 1.58× warm speedup on logistic regression. Linear lookahead with eight proposals gave 3.38× on 1,152,000 rows of OSF simulation output. The tree lost its logistic advantage when we included compilation. The runs do not establish time to convergence or throughput with concurrent chains.

## What the measurements cover

- `code/python/bench_colab_gpu.py` implements the timed JAX kernels. Its six targets are logistic regression, UCI Covertype ($N=200{,}000$), curved Student-$t$, a Poisson GLMM, a two-layer Bayesian MLP and non-centered Eight Schools. It also measures batch width, depth, prefix survival and sensitivity to surrogate error.
- `code/python/bench_osf_megascale.py` imports those kernels for a separate five-method run. It omits delayed acceptance and uses timed NUTS as the reference. Only surrogate rows include the shared fit in their four-chain totals. Warm single-chain ratios and ESS/s exclude setup in both experiments.
- `code/python/speculative_hmc.py` re-exports the benchmark functions. `code/python/test_speculative_hmc.py` checks target tails and derivatives, leapfrog reversibility and volume, batched density parity, partial batches, the state-dependent counterexample, delayed acceptance, prefix counts and multi-chain diagnostics including $10^{-10}$ rescaling and stuck chains with $\hat R=\infty$. The banana moment check is empirical. Matched arithmetic gives `0.00e+00` CPU differences. Dense `float64` drafts require identical flags and position error below $10^{-14}$. The T4 `float32` paths diverged.
- `results/` contains JSON summaries, CSVs, vector figures and Typst tables. `code/R/analyze.R` regenerates 4 figures and 5 tables for the six-target suite. The OSF table is separate. For the tuned OSF HMC trajectory length use the method record (5 steps). The protocol field `L_hmc` still says 16. `manuscript/main.typ` and `manuscript/references.bib` contain the note and references.

## Related implementations

In numenomics, `crates/numenomics-gpu/src/speculative_hmc.rs` implements linear lookahead with batched FP64 endpoint checks. `run_speculative_hmc` predicts acceptance throughout. `run_speculative_hmc_coupled` uses the surrogate density to predict rejections too. In `vnext_soa.rs`, `run_row_mhmc_soa_batched` keeps all `RowMhmcSoa` chains active for each GPU gradient call. That is a different window sampler. The published timings cover JAX only.

Harlequin's `atlas/rust/src/samplers/speculative.rs` uses the accept-only engine on CPU or WebAssembly. Projects `15_parareal_mcmc` and `32_speculative_mcmc` use MALA with sliding windows and binary trees respectively. Pudding's `lean/Cascade/DelayedAcceptance.lean` proves serial replay and error equivalence for delayed acceptance given the same indexed step function. APIN's `apin_eval/gpu_targets.py` defines a separate `gpu-T4` suite with logistic, hierarchical and bimodal targets.

## Reproducing the note

From this directory, `make pdf` builds the manuscript from the saved figures and tables. `make all` also regenerates the six-target analysis in R. The test target expects the sibling Harlequin checkout and `uv`.

For a new six-target run, `make bench` captures stdout in `results/colab_t4_run.log`. The wrapper only forwards flags and saves stdout. To retain draws, use an attached runtime or pass `--keep` to the underlying Colab command before it starts. Retrieve the tar from that same session before release. The extractor rebuilds JSON and CSV files only. Create `results/draws/` before unpacking and compare each NPZ's SHA-256 with `draws_archive.files` in the new JSON. This checkout contains the manifest, without the original log or NPZ files.

```bash
# 1. Run exactness & theory unit tests locally against the exact timed kernels
make test

# 2. Run real NVIDIA T4 GPU benchmarks on Google Colab
# Note: bench_colab_gpu.py writes `gpu_bench_draws.tar` on the ephemeral Colab VM
# alongside printing the delimited JSON log to stdout. To retrieve a fresh draw archive
# paired with the new manifest before the VM releases, run inside an interactive/attached
# Colab session (or pass `--keep` / copy `/content/gpu_bench_draws.tar` via `colab pull`),
# unpack it into `results/draws/`, and verify SHA-256 hashes against `results/gpu_bench_results.json`:
make bench
python3 code/python/extract_results.py
# tar -xf gpu_bench_draws.tar -C results/draws/

# 3. Generate R figures, Typst tables, and compile PDF
make all
```

For the OSF run, place both benchmark scripts together on a T4 runtime with R and run `python3 bench_osf_megascale.py` there. Retrieve `/tmp/osf_megascale_bench.json` and `/tmp/osf_megascale_bench.csv` into `results/` before releasing the runtime. The six-target extractor does not process this output.
