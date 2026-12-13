# Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC

[Read Paper 02](https://papers.numenomics.com/html/02-spatial-jit-km.html) · [PDF](https://papers.numenomics.com/pdfs/02-spatial-jit-km.pdf) · [Sampler atlas](https://atlas.numenomics.com)

Paper 02 studies two ways to reduce the cost of Hamiltonian Monte Carlo. One uses a low-precision force while keeping the state and endpoint energies in double precision. The other freezes a local quadratic model at a random anchor and rotates its positive Lanczos modes analytically. The proofs establish stationarity in exact arithmetic. The three-tier Spatial-JIT experiment asks when switching between these methods and ordinary leapfrog pays for the extra checks.

On the NVIDIA L4, the mixed-precision logistic regression run took 5.18 seconds versus 48.10 seconds for fp64 after compilation. On the 12D oscillator, every cascade step selected Krylov-Magnus (KM). The 28.05× result compares **ESS per 1,000 modeled gradient equivalents** with 533-step fp64 HMC at nearly equal trajectory length. The 300D wall exercised all three tiers. None of the KM variants crossed the sharp gate in the 128D funnel.

## Build and test

Run these commands from `papers/02-spatial-jit-km/`. The manuscript uses the shared Typst template and the figures and tables already in `results/`.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
uv run --project ../../harlequin python code/python/test_spatial_jit_km.py
```

The seven regression tests use JAX with x64 enabled, NumPy and SciPy. They leave the benchmark files alone. A Python environment with those packages can also run the test script directly. The CPU experiments used JAX 0.12.1 and the L4 run used JAX 0.11.1.

## Reproduce the experiments

Keep the Harlequin, APIN and papers repositories side by side. The Eight Schools comparison reads APIN’s data and reference moments. The CPU drivers use Harlequin's Python environment and the bridge modules in `../shared/python/`. They overwrite their own CSV and JSON files in `results/`.

| Command | Experiment and output |
| --- | --- |
| `make bench` | `run_bench.py` runs the 400-step suite, guard tests, sensitivity grid and oscillator controls. The 533-step control is in `bench_summary.json` under `extreme_stiff_controls`. |
| `uv run --project ../../harlequin python code/python/run_converged_comparison.py` | Four samplers, three targets and 1,500 draws per chain in `converged_comparison.csv`. The two oscillator leapfrog runs mix poorly. |
| `uv run --project ../../harlequin python code/python/run_sota_posteriordb.py` | BlackJAX NUTS and Eight Schools in `sota_posteriordb.csv`, the 256D and 300D runs in `high_d_stiff.csv`, and the 128D gate experiment in `mult_rotated_funnel_128d.csv`. Use `--skip-sota`, `--skip-high-d` or `--skip-mult-funnel` to omit a suite. |
| `python code/python/bench_colab_gpu_bf16.py` | Run on a GPU with CUDA-enabled JAX. The script prints JSON between `===JSON_START===` and `===JSON_END===`. The saved L4 measurements are in `colab_gpu_bf16.json`. |

The separate nutpie and CmdStan runs are in `results/colab_sota_nuts.{csv,json}`. Their three targets and timing protocol differ from the repository-wide comparison in `../results/colab_sota_nuts_bakeoff.md`. The local drivers do not regenerate those compiled-engine runs.

Run `make analyze` to rebuild figures and tables with R, ggplot2, dplyr, tidyr, readr, jsonlite and scales. `make all` runs the analysis and PDF build. Edit the manuscript in `manuscript/main.typ` and its bibliography in `manuscript/references.bib`.

## Implementation and proof scope

The paper's JAX sampler is in `code/python/spatial_jit_km_hmc.py`. Harlequin projects 20, 84 and 105 supply the mixed-precision, frozen harmonic and guarded leapfrog prototypes. Project 84 builds a basis at a warmup center. Paper 02 draws an anchor for each KM segment and includes its forward and reverse densities in the acceptance ratio.

The atlas calls `spatial_jit_km_step` in Numenomics' `crates/numenomics-gpu/src/spatial_jit_km.rs` on CPU with software bf16. The illustrated path is a replay. Rust checks reverse admission for both leapfrog tiers by default. JAX defaults to the full Tier 2 check and makes the extra Tier 1 check optional. Its single-rounding NumPy routine is a regression reference. The JAX force uses backend casts.

Pudding's `Cascade/Leapfrog.lean` and `CascadeVNext/Leapfrog.lean` cover related leapfrog identities. `Cascade/SplitHarmonicWindow.lean` treats the frozen harmonic split and window selection used in `numenomics-vnext/src/sota/harmonic_window.rs`. The measurable-force and random-anchor arguments for Paper 02 appear in the manuscript appendix. These Lean results do not certify the full cascade or IEEE-754 execution.
