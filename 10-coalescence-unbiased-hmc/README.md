# Paper 10 · Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo

[Read online](https://papers.numenomics.com/html/10-coalescence-unbiased-hmc.html) · [PDF](https://papers.numenomics.com/pdfs/10-coalescence-unbiased-hmc.pdf) · [Sampler Atlas](https://atlas.numenomics.com)

CE-HMC fits a preconditioner on a pilot run, freezes it, then advances independent pairs with synchronous HMC and reflection-maximal MALA. The JAX implementation accumulates the lagged Glynn–Rhee correction as it runs. Under Proposition 1, each completed, uncapped replicate estimates a posterior expectation without initialization bias.

## Reading a run

Use `safety_cap=None` for estimation. Both chains must start from the same law, meet exactly and stay together. The lead chain must finish the averaging window. In timing runs, check `met` for **every** pair. A failed initialization returns NaNs and `tau=-1`. A pair stopped at the cap can return a partial sum. Neither averaging partial sums nor keeping only fast pairs generally preserves unbiasedness. The main benchmark recorded 324 unfinished pairs out of 2,560. Its daggered rows describe the fixed budget.

A short median and even 100% meetings can hide a missed mode. The default `init_scale_factor=0.20` concentrates both starts near the pilot mean. Compare dispersed starts from different basins and repeat the pilot independently. A scale of 1.0 uses the fitted covariance and can still miss a mode.

Run `summarize_coupled_diagnostics(result)` on the batch. Inspect `p95_tau`, `max_tau`, coordinatewise `replicate_mcse` and `max_replicate_leverage`. A value above 0.5 warns that one pair may dominate the correction. Keep that pair. The [stress tests, §3.4](../results/bayes_afl_self_redteam.md) document both failures. The separate [NUTS comparison](../results/colab_sota_nuts_bakeoff.md) did not benchmark CE-HMC.

## Implementations and proofs

- Numenomics `numenomics-algo/src/coalescence.rs` runs the HMC/MALA mixture and withholds aggregate estimates under censoring. Atlas replays its traces. The JAX pilot and benchmark settings are specific to this paper.
- In `numenomics-vnext/src/tce/coupled.rs`, HMC uses random-walk and optional independence meeting moves. F-11 requires a nonempty batch with all windows and meetings complete before `unbiased_complete` is true. Resume unfinished states. The separate burn-in check in `sota/plan.rs` returns `tv_upper=1` and no burn-in time under censoring, and abstains if certification is required.
- Pudding’s `lean/CascadeVNext/CoupledLag.lean` proves the lag weights, pathwise identity and bounded-meeting unbiasedness result. See `VNEXT_SPEC_MAPPING.md` §8. A deterministic meeting bound is stronger than observing all pairs meet. `lean/Cascade/Unbiased.lean` concerns importance sampling for the normalizing constant.
- Harlequin project 10 contains the earlier coupled sampler. Project 114 randomizes bracket refinement levels. Project 120 adds a coupled tail to a tempered ensemble. Their results are separate from these experiments.

## Reproduction

Run these commands from this directory with Typst, R and the sibling Harlequin uv environment available. The first two commands use the archived tables and figures.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
make test
make bench
make matched
make all
```

`make bench` regenerates the main, scaling, mixture and curved-valley experiments. `make matched` writes [the matched-pilot and Laplace results](results/tier2_unconfounded_verification.json). The manuscript contains those rows inline. After a rerun, compare them with the JSON. `make all` runs the R analysis and builds the PDF.

The historical `var_cost_product` field multiplies mean logical rollout gradients by standardized replicate **MSE** in the main and curved-valley archives and by standardized sample **variance** in the matched experiment. The paper distinguishes the two. Neither includes pilot fitting or vectorized waiting time. See the [literature notes](literature/literature_notes.md) for the estimator and related methods.
