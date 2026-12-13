# Cascade for budgeted posterior inference

[Paper 15](https://papers.numenomics.com/html/15-cascade.html) covers two experiments. The first asks how often Cascade finished within 30 seconds at [engine revision `9ed045a`](https://github.com/Numenomics/numenomics/tree/9ed045a). The second asks whether coupling one last Metropolis move across saved states improved the results at a fixed proposal count. The [PDF](https://papers.numenomics.com/pdfs/15-cascade.pdf) and HTML both include the [working note](manuscript/coupled.typ).

## Reproduce the posterior table and PDF

Run from the papers root with Harlequin beside it. The script reads seed arrays from the [archived release](https://github.com/Numenomics/harlequin/blob/fa189c8/eval/web/data/releases/9ed045a.json). The [viewer](https://eval.numenomics.com/#paper/9ed045a/none) also shows a median screen. The paper requires every seed to pass.

```bash
python3 15-cascade/summarize.py ../harlequin/eval/web/data/releases/9ed045a.json > /tmp/cascade-counts.json
diff -u 15-cascade/manuscript/counts.json /tmp/cascade-counts.json
typst compile --root . 15-cascade/manuscript/main.typ 15-cascade/manuscript/main.pdf
```

The archive calls the ensemble route `Cascade_vNext`. The [engine guide](https://github.com/Numenomics/numenomics/blob/main/docs/CASCADE.md) distinguishes this v0.3 line from the older v0.2 router in `numenomics-algo`. The [Atlas](https://atlas.numenomics.com) illustrates both and the later v0.4 frozen transport. The [archive review](https://github.com/Numenomics/planning/blob/main/research/cascade-review.md) explains why we exclude the 2D results. At ε = 0.04 the raw flags mark 170 runs successful while the summary reports 130 failures.

The [Lean proof](https://github.com/Numenomics/pudding/blob/main/lean/CascadeVNext/PilotProposal.lean) and [Rust reference test](https://github.com/Numenomics/numenomics/blob/main/crates/numenomics-vnext/tests/pilot_proposal.rs) both postdate the measured engine. The [proof notes](https://github.com/Numenomics/pudding/blob/main/CASCADE.md) distinguish the finite expectation identity from the sampling assumptions still needed for continuous proposals.

## Coupled final moves in Cascade vNext

[Round 007](https://github.com/Numenomics/planning/tree/main/research/cascade-next/007) paired [engine `daf7078`](https://github.com/Numenomics/numenomics/tree/daf7078/crates/cascade-next) with [APIN `78603d8`](https://github.com/Numenomics/apin/blob/78603d8/contenders_cascade/trial.py). The table counts public Frontier Standard passes by 15 seconds on one shared Colab CPU, with three seeds per problem. Independent final moves passed 8 of 18 runs and coupled moves passed 14. These were local development runs without independent competition verification.

With planning beside the papers checkout, rebuild the table and compile the note separately from the papers root.

```bash
python3 15-cascade/check_coupled.py | diff -u 15-cascade/manuscript/coupled.json -
typst compile --root . 15-cascade/manuscript/coupled.typ 15-cascade/manuscript/coupled.pdf
```

The variance bound covers linear averages of Gaussian innovations before acceptance. The [finite Lean example](https://github.com/Numenomics/pudding/blob/d5a76e7/lean/CascadeVNext/Ensemble.lean) shows why stationarity of each row need not preserve the product law. The analyses of [Gaussian shells](https://github.com/Numenomics/pudding/blob/main/SHELLS.md) and [conditional width](https://github.com/Numenomics/pudding/blob/main/CONDITIONAL_SHELLS.md) concern proposal design. They supply no additional benchmark runs.

## What changed since these experiments?

The [December 12 trials](https://github.com/Numenomics/planning/tree/main/research/cascade-dec12) tested stricter stopping on development models and Gaussian elimination on one funnel. A broader test still needs fresh families, matched external baselines and error measurements at equal cost. Before submission, verify the bibliography and review the mathematical assumptions separately from the numerical tests.

The [development log](https://github.com/Numenomics/planning/tree/main/research/cascade-next) spans 18 rounds with changing protocols. [Round 018](https://github.com/Numenomics/planning/tree/main/research/cascade-next/018) retired the single-driver warp after it failed the HMC comparison. That decision concerned the coordinate fit. Round 007 coupled final proposals.

[Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html) covers the unified engine and its separate evaluation. Numenomics v0.5.1 fits and freezes a [`SotaPlan`](https://github.com/Numenomics/numenomics/blob/main/crates/numenomics-vnext/src/sota/plan.rs) with optional multi-driver transport. New benchmarks run through [APIN](https://apin.numenomics.com). Its [Referee v2](https://github.com/Numenomics/apin/blob/main/apin_eval/referee_v2.py) uses split references for Bias-ESS. The [Lean inventory](https://github.com/Numenomics/pudding/blob/main/SOTA_FOUNDATIONS.md) covers the transport and risk identities. Neither Paper 15 table estimates Bias-ESS.
