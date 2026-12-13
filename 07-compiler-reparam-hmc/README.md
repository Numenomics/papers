# Paper 07 · White-box reparameterization for Hamiltonian Monte Carlo

[Read the paper](https://papers.numenomics.com/html/07-compiler-reparam-hmc.html) · [Download the PDF](https://papers.numenomics.com/pdfs/07-compiler-reparam-hmc.pdf) · [Explore Reparam NUTS in the Atlas](https://atlas.numenomics.com)

The JAX compiler looks for scale parameters in a traced log density, checks their effect on curvature, and fits a change of coordinates before BlackJAX starts warmup. It can non-center selected children, straighten quadratic ridges one level deep and whiten the remaining curvature. NUTS samples the transformed density including the log-Jacobian. A poor fit can still leave divergences or miss a mode.

## Which results use the current code?

The 11-target benchmark, warmup ablation and four-engine comparison all predate the Pass 2a ridge gate. On centered Eight Schools the earlier compiler mistook the log scale for a ridge parent. The gate removed that shear and reduced divergences from 153 to 2 across 7,200 retained transitions. The later run kept all five Rosenbrock edges.

- [Main runs](results/bench_results.json) include 132 target–method–seed records and 30 additional warmup runs. The recorded base revision `d16c1f1` predates the paper. The archive contains summaries without raw chains or a complete source snapshot.
- [Gate and scale-link checks](results/tier2_pass2a_and_syntax.json) cover centered Eight Schools, Rosenbrock and the power and softplus funnels. Only these four targets have separate results from the revised compiler here.
- [Four-engine measurements](results/colab_sota_nuts_bakeoff.csv) supply the VM comparison. The [local CmdStan runner](code/python/run_cmdstan_bench.py) produced a separate archive with two log-density probes per target. It cannot regenerate the VM timings.
- [Rotation tests](../results/bayes_afl_self_redteam.md) found that Pass 1 missed the scale direction on all four rotated hierarchies. The [VM protocol](../results/colab_sota_nuts_bakeoff.md) describes the separate timing experiment.

## Build and rerun

From this directory, `make pdf` compiles the [manuscript](manuscript/main.typ) with the archived tables and figure. To regenerate them first, use `make all` with R, dplyr, tidyr, ggplot2 and scales installed. Both builds use the parent directory as the Typst root.

The Python scripts use the sibling Harlequin environment, the shared PosteriorDB loader and the sibling APIN data and reference directories. Run the tests from this directory with

```bash
uv run --project ../../harlequin --with pytest python -m pytest code/python/test_compiler_reparam.py
```

In a disposable copy, run `make bench` for the whole suite or use the following command for the four gate and scale-link checks. Both commands overwrite their respective archives. Fresh main runs record source hashes and optimizer termination details. Subset runs require matching source, environment and sampling settings, so they cannot merge into the archived run. Rebuilding the main tables after a fresh benchmark will mix compiler versions with the historical VM comparison.

```bash
uv run --project ../../harlequin python code/python/run_tier2_verification.py
```

## Related implementations

[Harlequin project 05](../../harlequin/projects/05_graph_rewriter/) pairs a single-parent detector with fixed-step HMC. The [Atlas](../../harlequin/atlas/rust/src/samplers/reparam_hmc.rs) uses [Numenomics’ Rust compiler](../../numenomics/crates/numenomics-algo/src/compiler_reparam.rs), which reads a declared model DAG. Its optional independence Metropolis step is off by default and absent from the JAX experiments. The [Stan MIR importer](../../numenomics/crates/numenomics-ir/src/stan_mir.rs) and [factor-graph planner](../../numenomics/crates/numenomics-ir/src/planner.rs) handle structural reduction separately.

For opaque gradient oracles, [conditional subspace discovery](../../numenomics/crates/numenomics-vnext/src/sota/discover.rs) searches for a rotated driver subspace. [Multi-driver CGTT](../../numenomics/crates/numenomics-vnext/src/sota/cgtt.rs) fits conditional means and scales in that frame. [Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html) covers the successor engine. Pudding formalizes [frozen pullbacks](../../pudding/lean/Cascade/Transform.lean), [CGTT identities](../../pudding/lean/Cascade/MultiDriverCgtt.lean) and [limits of single-anchor identification](../../pudding/lean/CascadeVNext/FiberNormal.lean).
