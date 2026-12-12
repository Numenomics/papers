# Cascade for budgeted posterior inference

This working draft covers the ensemble path at [engine revision 9ed045a](https://github.com/Numenomics/numenomics/tree/9ed045a). The finite proposal calculation has a [Lean proof](https://github.com/Numenomics/pudding/blob/main/lean/CascadeVNext/PilotProposal.lean) and a [Rust reference test](https://github.com/Numenomics/numenomics/blob/main/crates/numenomics-vnext/tests/pilot_proposal.rs). Both checks postdate the measured engine.

## Reproduce the table and PDF

Run these commands from the papers repository with Harlequin beside it. The [input file](https://github.com/Numenomics/harlequin/blob/fa189c8/eval/web/data/releases/9ed045a.json) is the archived release. The script reads seed arrays directly.

```bash
python3 15-cascade/summarize.py ../harlequin/eval/web/data/releases/9ed045a.json > /tmp/cascade-counts.json
diff -u 15-cascade/manuscript/counts.json /tmp/cascade-counts.json
typst compile --root . 15-cascade/manuscript/main.typ 15-cascade/manuscript/main.pdf
```

The draft excludes the 2D results until the raw status flags and aggregate failure counts agree. Before submission, add matched external baselines, a comparison with and without structural elimination, and a fresh evaluation set. Verify the bibliography and review the mathematical assumptions separately from the numerical tests.

## Coupled final moves in Cascade vNext

The [working note](manuscript/coupled.typ) studies a separate experimental sampler. It compares independent and coupled final moves at equal proposal counts. Its variance bound applies to linear averages of Gaussian innovations before the Metropolis decision. The [finite Lean example](https://github.com/Numenomics/pudding/blob/d5a76e7/lean/CascadeVNext/Ensemble.lean) explains why one-row stationarity says little about the joint output law.

With the planning repository beside this checkout, rebuild the table and note from the papers root.

```bash
python3 15-cascade/check_coupled.py | diff -u 15-cascade/manuscript/coupled.json -
typst compile --root . 15-cascade/manuscript/coupled.typ 15-cascade/manuscript/coupled.pdf
```

The [development study](https://github.com/Numenomics/planning/tree/main/research/cascade-next/007) includes the complete paired record. The table counts three seeds per problem on a single shared Colab CPU. It cannot establish performance on unseen families or a general variance reduction after acceptance.
