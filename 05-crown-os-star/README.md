# Paper 05 · CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling

[HTML](https://papers.numenomics.com/html/05-crown-os-star.html) · [PDF](https://papers.numenomics.com/pdfs/05-crown-os-star.pdf) · [Sampler atlas](https://atlas.numenomics.com)

An affine upper bound on a log likelihood shifts the mean of a Gaussian proposal inside each box. The Python sampler partitions a finite core and samples the exterior by the first coordinate that leaves it. Given sound bounds and exact arithmetic, rejection produces independent posterior draws with mean proposal count $U_{\mathrm{tot}}/Z$ per draw. A finite batch can accept none.

## Reading the results

The paper extends Harlequin project 109. Its JAX implementation in `code/python/crown_os_star.py` searches for a partition and samples in float64. The reported acceptance rates are empirical. The NumPy verifier in `certified_ieee754.py` recomputes evidence bounds for selected partitions. It assumes outward interval operations, four-ULP host transcendental bounds, and valid model inputs and ceilings. It does not certify the random draws.

For example, the 6D regression comparison uses 64 boxes after QR standardization and reports 98.6% acceptance and a float64 width of 0.0469 nats. The separate outward-rounded run uses 128 boxes and gives 0.0476 nats. The QR factors and padded ceiling are inputs to that check. The archived core and comparison summaries record a sampler SHA-256 beginning `c6e23b39`. The shipped copy begins `29e73f45`.

## Rust and formal verification

- In Numenomics, `numenomics-algo/src/crown_os.rs` samples inside the supplied box. The atlas defines its target on that viewport. The independent `CrownOsVerifier` in `numenomics-core/src/cert.rs` checks the partition and affine bounds against a trusted target. Its upper bound on $Z$ includes an exterior mass ceiling and uses cell volumes times maximum envelope heights. The proposal weights integrate the exponential slopes separately.
- Pudding’s `lean/Cascade/CrownCert.lean` proves the real-valued cell and global mass bounds in `Milestone4Spec.lean`. `CertFloatingPoint.lean` proves the abstract rounding and partition results in `Milestone5Spec.lean`. The five certificate harnesses in `rust-verify/kani/src/cert_kani.rs` check mirrored arithmetic, including factored endpoint selection for products and squares. Host transcendental accuracy and the Python implementation remain outside those proofs.
- The separate `numenomics-cert-pdmp` crate integrates tilted reference measures in `enclosure.rs` and verifies residual bounds in `cert_core.rs`. Pudding’s `lean/CascadeVNext/CertifiedCore.lean` covers the corresponding mass, total variation and allocation results. [APIN Eval](https://eval.numenomics.com) evaluates diagnostic and evidence tasks separately from these proofs.

## Reproduction

Run these commands from the workspace containing sibling `papers` and `harlequin` checkouts. The PDF target uses Typst and the archived tables and figures.

```bash
make -C papers/05-crown-os-star pdf
```

To rerun the core benchmarks with Harlequin’s uv environment and rebuild the figures, tables and PDF, run

```bash
make -C papers/05-crown-os-star bench
make -C papers/05-crown-os-star all
```

The benchmark writes `bench_results.csv`, `convergence_results.csv` and `bench_summary.json` in `results/`. The R analysis uses ggplot2, dplyr, tidyr, readr, jsonlite and scales. It also reads archived results from other suites. The benchmark target leaves those suites untouched.

The other drivers in `code/python/` include `run_sota_posteriordb.py` for BlackJAX comparisons, `run_scaleup_bench.py` for selected outward checks and structured targets, `sparse_hub_crown.py` for hierarchical models, and separate factorial, concentration and asinh experiments. Run the numerical regressions and 50-digit cross-check from the workspace with

```bash
cd harlequin
uv run python ../papers/05-crown-os-star/code/python/test_all_regressions.py
uv run --with mpmath python ../papers/05-crown-os-star/code/python/verify_mpmath_crosscheck.py
```
