# Paper 10 · Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo

[Manuscript](manuscript/main.typ) · [Sampler Atlas](https://atlas.numenomics.com)

CE-HMC fits a preconditioner on a pilot run, freezes it, then advances independent pairs with synchronous HMC and reflection-maximal MALA. The JAX implementation accumulates the lagged Glynn–Rhee correction as it runs. Under Proposition 1, each completed, uncapped replicate estimates a posterior expectation without initialization bias.

## Reading a run

Use `safety_cap=None` for estimation. Both chains must start from the same law, meet exactly and stay together. The lead chain must finish the averaging window. In timing runs, check `met` for **every** pair. A failed initialization returns NaNs and `tau=-1`. A pair stopped at the cap can return a partial sum. Neither averaging partial sums nor keeping only fast pairs generally preserves unbiasedness. The main benchmark recorded 324 unfinished pairs out of 2,560. Its daggered rows describe the fixed budget.

A short median and even 100% meetings can hide a missed mode. The default `init_scale_factor=0.20` concentrates both starts near the pilot mean. Compare dispersed starts from different basins and repeat the pilot independently. A scale of 1.0 uses the fitted covariance and can still miss a mode.

Run `summarize_coupled_diagnostics(result)` on the batch. Inspect `p95_tau`, `max_tau`, coordinatewise `replicate_mcse` and `max_replicate_leverage`. A value above 0.5 warns that one pair may dominate the correction. Keep that pair. The manuscript’s “When meeting times mislead” section explains both failure modes.

The Rust reference sampler saves unfinished states and withholds aggregate estimates under censoring. Atlas averages only finished pairs as it replays Rust paths. The Lean 4 proofs cover the streaming identity and unbiasedness under a deterministic meeting bound. Proposition 1 gives the argument under a geometric tail bound.

## Reproduction

Run the first two commands here with Typst and the archived tables and figures. The Python tests and benchmarks use the sibling Harlequin uv environment. The analysis requires R.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
make test
make bench
make matched
make all
```

`make bench` regenerates the main, scaling, mixture and curved-valley experiments. `make matched` writes [the matched-pilot and Laplace results](results/tier2_unconfounded_verification.json). The manuscript contains those rows inline. After a rerun, compare them with the JSON. `make all` runs the R analysis and builds the PDF.

The historical `var_cost_product` field multiplies mean logical rollout gradients by standardized replicate **MSE** in the main and curved-valley archives and by standardized sample **variance** in the matched experiment. The paper distinguishes the two. Neither includes pilot fitting or vectorized waiting time.
