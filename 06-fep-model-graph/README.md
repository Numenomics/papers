# Paper 06 · FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference

An edge from model i to model j estimates log Zⱼ − log Zᵢ. Fitting one value per vertex gives every pairwise log-Bayes factor up to numerical error in the estimates. Adding a constant to all vertex values leaves every contrast unchanged. Absolute log evidences require a reference model with known or independently estimated log evidence. A cycle whose estimates fail to sum to zero gives us a reason to check its edges. A common error on both crossings of a two-edge cut can pass every cycle check.

On the synthetic 16-dimensional coupled funnel and curved block, the graph reduced pairwise RMSE from 0.1391 to 0.0446 nats relative to independent Warp-III at matched evaluation counts. Independent Warp-III had lower RMSE and used fewer calls on all three real-data suites.

## How the graph estimates Bayes factors

[The paper's JAX implementation](code/python/model_fep_graph.py) fits conditional Student-t pseudo-priors for private coordinates and builds a spanning tree with extra chords. Pilot draws select direct importance sampling, Bennett's acceptance ratio (BAR) with optional Warp-III, or replicated bidirectional sequential Monte Carlo (SMC). Execution uses fresh draws. Generalized least squares (GLS) accounts for shared draws through influence functions and supports within-chain Bartlett covariance estimates. Leave-one-edge-out scores rank suspects and can tie.

## Build from the archived results

The [manuscript](manuscript/main.typ) uses the figures and tables in [results](results/). The literature notes (`literature/*.md`) have been removed. The [bibliography](manuscript/references.bib) contains the cited works.

Run these commands from this directory with Typst and the shared templates available. Neither build reruns the experiments.

```bash
make pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
```

## Experiments and analysis

The [experiment code](code/) requires shared Python helpers. The regression suites also need the external sblrc data. The Linespots observations are [included](code/python/data/full_evaluation.csv). Rerunning the experiments overwrites the corresponding archived results.

[The main benchmark](code/python/run_bench.py) covers synthetic models, fault injection and incremental attachment. [The calibration study](code/python/run_tier2_fixes.py) runs 80 fixed-plan trials and the coupled funnel control. [The real-data runner](code/python/run_sota_posteriordb.py) also accepts `16model`, `20model` or `linespots` separately. [The R script](code/R/analyze.R) uses shared plotting and table helpers plus ggplot2, dplyr, tidyr, jsonlite, scales and readr to regenerate figures and tables before the PDF build. Run `make analyze` to skip compilation.

The archived bidirectional hard-edge and Linespots runs predate the change to how SMC replicates draw from multiple chains. The 20-model run uses the current split. Rerunning the older experiments can change their values. The archive records only the maximum directional discrepancy per chasm replicate, so it cannot identify which crossing raised each alarm.
