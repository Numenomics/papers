# Paper 17 · Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks

[The manuscript](manuscript/main.typ) derives and evaluates `DeFinettiEpistemicPFN` (`NumenomicsPFN`, `NumenomicsPFNDyadic` and `NumenomicsPFNAuto`), a dual-head analytical-plus-residual prior-fitted network for single-pass joint posterior predictive distributions and noiseless counterfactual policy contrasts. It formalizes continuous elliptical-mixture processes with an 80/20 protected residual, Lomax-tailed $2^{24}$-dyadic De Finetti mixtures, chronological PSD AR(1) innovation splitting, exact GP Schur conditioning, context-only Bayesian model discovery, marginal-preserving discrete and rank transport (`BalancedCoupling` and `PriorLabsTabPFNBalanced`), integer total-variation witnesses, and unbiased joint predictive scoring.

## Build and test

Run these commands from this directory with Typst 0.15+ and Python 3.10+:

```bash
make analyze
make test
make pdf
make html
```

`make analyze` validates the strict-JSON benchmark archive in [`results/benchmark_10families.json`](results/benchmark_10families.json) (`schema_version = "pfn_ppd.sota.v1"`; filename retained for stable repository paths, covering all 10 declared structural families plus 4 prospective blind raw-tabular discovery families) and writes [`manuscript/tables.json`](manuscript/tables.json). `make test` checks table summarization, task-digest pairing, infinite-loss markers, conformal-versus-transfer classification, and live Typst PDF/HTML compilation.

To regenerate the benchmark archive from scratch against a sibling [`apin`](https://github.com/Numenomics/apin) checkout and compiled [`numenomics`](https://github.com/Numenomics/numenomics) `pfn_worker` binary (with `tabpfn`, `epicl`, and `ngboost` installed):

```bash
make bench
make analyze
```

## Companion artifacts

- [Rust engine (`numenomics-sbi::pfn`) and `numenomics.pfn_worker.v2` subprocess](https://github.com/Numenomics/numenomics)
- [26 Lean 4 theorems (`CascadeVNext.PriorFittedNetwork` and `CascadeVNext.PriorFittedNetworkV2`) and 8 `cargo-anneal` captured-MIR scalar proofs (`rust-verify/anneal/pfn`)](https://github.com/Numenomics/pudding)
- [Joint posterior predictive benchmark suite (`apin_eval.pfn_ppd` and `scripts/run_pfn_ppd_sota.py`)](https://github.com/Numenomics/apin)
- [Interactive release explorer (`eval.numenomics.com`, PFN & PPD tab)](https://eval.numenomics.com)
