# Paper 17 · Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks

[The manuscript](manuscript/main.typ) derives and evaluates `DeFinettiEpistemicPFN`, an analytic-plus-residual prior-fitted network for single-pass joint posterior predictive distributions and noiseless counterfactual contrasts. It covers candidate-bank posterior projections, Lomax-tailed $2^{24}$-dyadic bars, `BalancedCoupling` marginal-preserving transport, integer total-variation witnesses, and three bias corrections for joint predictive benchmarking.

## Build and test

Run these commands from this directory with Typst 0.15+ and Python 3.10+:

```bash
make test
make analyze
make pdf
make html
```

`make analyze` reads the archived ten-family run in [`results/benchmark_10families.json`](results/benchmark_10families.json) and writes [`manuscript/tables.json`](manuscript/tables.json), which `manuscript/main.typ` renders directly. Building and testing require no live benchmark runs.

## Companion artifacts

- [Rust reference engine (`numenomics-sbi::pfn` and `pfn_worker`)](https://github.com/Numenomics/numenomics)
- [Lean 4 theorems (`CascadeVNext.PriorFittedNetwork`) and `cargo-anneal` captured-MIR proofs (`rust-verify/anneal/pfn`)](https://github.com/Numenomics/pudding)
- [Joint posterior predictive benchmark suite (`apin_eval.pfn_ppd`)](https://github.com/Numenomics/apin)
