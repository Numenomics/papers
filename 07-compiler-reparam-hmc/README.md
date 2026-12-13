# White-box reparameterization for Hamiltonian Monte Carlo

The JAX compiler looks for scale parameters in a traced log density, checks their effect on curvature, and fits a change of coordinates before BlackJAX starts warmup. It can non-center selected children, straighten quadratic ridges one level deep and whiten the remaining curvature. NUTS samples the transformed density including the log-Jacobian. A poor fit can still leave divergences or miss a mode.

## Which results use the current code?

The 11-target benchmark, warmup ablation and four-engine comparison all predate the Pass 2a ridge gate. On centered Eight Schools the earlier compiler mistook the log scale for a ridge parent. The gate removed that shear and reduced divergences from 153 to 2 across 7,200 retained transitions. The later run kept all five Rosenbrock edges.

- [Main runs](results/bench_results.json) include 132 target–method–seed records and 30 additional warmup runs. The archive contains summaries without raw chains or a complete source snapshot.
- [Gate and scale-link checks](results/tier2_pass2a_and_syntax.json) cover centered Eight Schools, Rosenbrock and the power and softplus funnels. Only these four targets have separate results from the revised compiler here.
- [Four-engine measurements](results/colab_sota_nuts_bakeoff.csv) supply the VM comparison. The [local CmdStan runner](code/python/run_cmdstan_bench.py) produced a [separate archive](results/cmdstan_sota_bench.json) with two log-density probes per target. It cannot regenerate the VM timings.

The [manuscript](manuscript/main.typ) describes the VM timing protocol and a separate stress test in which Pass 1 missed the scale direction on all four rotated hierarchies. The archive contains no per-run data for that stress test.

## Build and rerun

From this directory, `make pdf` compiles the manuscript with the archived [tables](results/tables/) and [figure](results/figures/fig1_ess_per_1k_grads.svg). To regenerate them first, use `make all` with R, dplyr, tidyr, ggplot2 and scales installed. Both builds require the Typst paper template to be available under the configured build root.

The [Python scripts](code/python/) require JAX, BlackJAX, NumPy, SciPy and access to a PosteriorDB loader, model data and reference draws. The local benchmarks used JAX 0.12.1 and BlackJAX 1.7.1 on CPU with 64-bit arithmetic. With those dependencies and pytest installed, run the tests from this directory.

```bash
python -m pytest code/python/test_compiler_reparam.py
```

Use a disposable copy for benchmark runs. The following commands overwrite the main archive and the four gate and scale-link checks, respectively.

```bash
python code/python/run_bench.py
python code/python/run_tier2_verification.py
```

Fresh main runs record source hashes and optimizer termination details. Subset runs require matching source, environment and sampling settings, so they cannot merge into the archived run. Rebuilding the main tables after a fresh benchmark will mix compiler versions with the historical VM comparison.
