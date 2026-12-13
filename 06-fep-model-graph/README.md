# Paper 06 · FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference

[Read the paper](https://papers.numenomics.com/html/06-fep-model-graph.html) · [Download the PDF](https://papers.numenomics.com/pdfs/06-fep-model-graph.pdf)

An edge from model i to model j estimates log Zⱼ − log Zᵢ. Fitting one value per vertex gives every pairwise log-Bayes factor up to numerical error in the estimates. A cycle whose estimates fail to sum to zero gives us a reason to check its edges. A common error on both crossings of a two-edge cut can pass every cycle check.

On the synthetic 16-dimensional coupled funnel and curved block, the graph reduced pairwise RMSE from 0.1391 to 0.0446 nats relative to independent Warp-III at matched evaluation counts. Independent Warp-III had lower RMSE and used fewer calls on all three real-data suites.

## Which implementation produced the results?

[The paper's JAX implementation](code/python/model_fep_graph.py) fits conditional Student-t pseudo-priors for private coordinates and builds a spanning tree with extra chords. Pilot draws select direct importance sampling, Bennett's acceptance ratio (BAR) with optional Warp-III, or replicated bidirectional sequential Monte Carlo (SMC). Execution uses fresh draws. Generalized least squares (GLS) accounts for shared draws through influence functions and supports within-chain Bartlett covariance estimates. Leave-one-edge-out scores rank suspects and can tie.

- Harlequin project 110 is the original prototype. It uses diagonal weights, forward IS when the destination has no private coordinates, and a separate benchmark. Project 116 bounds evidence on a compact domain. Its certificates do not apply to cycle residuals.
- Numenomics `fep_graph.rs` accepts a connected edge list, fits lifts on the first half of each vertex's draws and routes on the production half. It pools both directions for direct IS, uses a logistic-derivative overlap cutoff of 0.02 (JAX uses 0.05 on a different scale), and runs forward SMC. Its diagonal weighted solve and the Hodge projection in `aegis_abi.rs` use a reference vertex. FEP ranks edges by weighted deletion scores. Aegis uses an unweighted cycle projector for its fault scores.
- Pudding's `lean/CascadeVNext/StateGraphGls.lean` proves properties of the diagonal weighted solve and zero circulation for conservative ratios. These results leave the pilot router and estimated covariance outside their scope.
- The [apin evidence arena](https://apin.numenomics.com) evaluates absolute log evidence for a single normalized target. A graph needs an absolute anchor to enter that comparison.

## Build from the archived results

Run these commands from this directory with Typst installed. Both builds use the shared template in the parent directory.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
```

## Regenerate the experiments

Keep the sibling Harlequin and apin checkouts alongside papers. The scripts use Harlequin's uv environment, the shared Python helpers, `apin/data/sblrc.json`, and the bundled Linespots CSV. These commands overwrite local benchmark outputs.

```bash
make bench
(cd ../../harlequin && uv run python ../papers/06-fep-model-graph/code/python/run_tier2_fixes.py)
(cd ../../harlequin && uv run python ../papers/06-fep-model-graph/code/python/run_sota_posteriordb.py --suite all)
make all
```

[The main benchmark](code/python/run_bench.py) covers synthetic models, fault injection and incremental attachment. [The calibration study](code/python/run_tier2_fixes.py) runs 80 fixed-plan trials and the coupled funnel control. [The real-data runner](code/python/run_sota_posteriordb.py) also accepts `16model`, `20model` or `linespots` separately. [The R script](code/R/analyze.R) uses ggplot2, dplyr, tidyr, jsonlite, scales and readr to regenerate figures and tables before the PDF build. Run `make analyze` to skip compilation.

The archived bidirectional hard-edge and Linespots runs predate the change to how SMC replicates draw from multiple chains. The 20-model run uses the current split. Rerunning the older experiments can change their values. The archive records only the maximum directional discrepancy per chasm replicate, so it cannot identify which crossing raised each alarm.
