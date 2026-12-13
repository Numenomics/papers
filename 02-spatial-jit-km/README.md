# Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC

[Manuscript](manuscript/main.typ) · [Bibliography](manuscript/references.bib) · [JAX sampler](code/python/spatial_jit_km_hmc.py) · [Results](results/)

Paper 02 studies two ways to reduce the cost of Hamiltonian Monte Carlo. One uses a low-precision force while keeping the state and endpoint energies in double precision. The other freezes a local quadratic model at a random anchor and rotates its positive Lanczos modes analytically. The proofs establish stationarity in exact arithmetic. The three-tier Spatial-JIT experiment asks when switching between these methods and ordinary leapfrog pays for the extra checks.

On the NVIDIA L4, the mixed-precision logistic regression run took 5.18 seconds versus 48.10 seconds for fp64 after compilation. On the 12D oscillator, every cascade step selected Krylov-Magnus (KM). The 28.05× result compares **ESS per 1,000 modeled gradient equivalents** with 533-step fp64 HMC at nearly equal trajectory length. The 300D wall exercised all three tiers. None of the KM variants crossed the sharp gate in the 128D funnel.

## Build and test

Run these commands from this directory. The Typst build needs the shared paper template and uses the existing [figures](results/figures/) and [tables](results/tables/).

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
python code/python/test_spatial_jit_km.py
```

The [seven regression tests](code/python/test_spatial_jit_km.py) use JAX with x64 enabled, NumPy and SciPy. The fused sampler test also imports the CPU benchmark utilities. The tests leave the saved measurements unchanged.

## Reproduce the experiments

The CPU runs used JAX 0.12.1. They require additional benchmark utilities for target distributions, diagnostics and output. The NUTS comparison also needs BlackJAX and the Eight Schools data and reference moments from posteriordb. These dependencies are separate from the saved results. The CPU drivers overwrite their CSV and JSON outputs in [results](results/).

| Command | Experiment and output |
| --- | --- |
| `python code/python/run_bench.py` | Runs the 400-step suite, guard tests, sensitivity grid and oscillator controls. The 533-step control is in `bench_summary.json` under `extreme_stiff_controls`. |
| `python code/python/run_converged_comparison.py` | Four samplers, three targets and 1,500 draws per chain in `converged_comparison.csv`. The two oscillator leapfrog runs mix poorly. |
| `python code/python/run_sota_posteriordb.py` | BlackJAX NUTS and Eight Schools in `sota_posteriordb.csv`, the 256D and 300D runs in `high_d_stiff.csv`, and the 128D gate experiment in `mult_rotated_funnel_128d.csv`. Use `--skip-sota`, `--skip-high-d` or `--skip-mult-funnel` to omit a suite. |
| `python code/python/bench_colab_gpu_bf16.py` | Run on a GPU with CUDA-enabled JAX. The L4 run used JAX 0.11.1. The script prints JSON between `===JSON_START===` and `===JSON_END===`. The saved L4 measurements are in `colab_gpu_bf16.json`. |

The [nutpie and CmdStan measurements](results/colab_sota_nuts.csv) and [run details](results/colab_sota_nuts.json) cover the 12D oscillator, Neal’s funnel and centered Eight Schools. Each run used four chains with 400 warmup steps and 600 retained draws per chain. The reported sampling time includes warmup. The drivers above do not regenerate these runs.

Run `make analyze` to rebuild figures and tables with R, ggplot2, dplyr, tidyr, readr, jsonlite and scales. Run `make all` to rebuild them and compile the PDF.

## Implementation and proof scope

A frozen harmonic integrator can reuse a basis built at a warmup center. The [JAX sampler](code/python/spatial_jit_km_hmc.py) draws a fresh anchor for each KM segment and includes both anchor densities in the acceptance ratio. It checks reverse admission for Tier 2 by default and offers the Tier 1 check as an option. The force uses JAX backend casts. The NumPy regression reference rounds directly from fp64 to bf16.

Lean 4 proofs cover volume preservation for smooth leapfrog shears, leapfrog reversal and reversibility of the frozen split-harmonic step. The [appendix](manuscript/main.typ) gives the arguments for measurable forces, random anchors and tier selection. The formal proofs do not cover the full cascade or mixed-precision IEEE-754 roundoff.
