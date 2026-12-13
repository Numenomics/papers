# Paper 08 · Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization

[Manuscript](manuscript/main.typ) · [JAX solver](code/python/polished_inla.py) · [Results](results/)

The JAX solver takes a differentiable, unnormalized log density. It uses changes in curvature to choose a latent block, fits a conditional Gaussian approximation and scores fresh draws against the full joint density. For a quadratic conditional with an unmodified positive definite solve, the conditional weight cancels. Otherwise the correction can reduce error, at the cost of more variable weights.

In three-seed Poisson experiments, the mean error fell from 0.252 to 0.039 at dimension 42 and from 0.235 to 0.043 at dimension 202. The latter result includes two NUTS fallbacks. BlackJAX NUTS had lower mean error on both models and on Linespots, where the reference uncertainty obscured any gain from polishing.

## Reading the diagnostics

The JAX solver escalates when `pareto_k >= 0.7` or when `pareto_k >= 0.5` and raw Kish ESS falls below 5% of the pool. Treat the whole interval `0.5 <= pareto_k < 0.7` as a warning. A tied or undersized tail gives an undefined estimate and does not trigger escalation. With a latent block the default fallback runs four Laplace-preconditioned NUTS chains. With no latent block it uses independence Metropolis–Hastings (IMH).

In an adversarial test of the earlier single-chain IMH policy, seven of 30 cases passed the diagnostics despite large errors in moments or mode probabilities. A chain can accept 31–61% of proposals while missing the tails of a funnel or horseshoe. High ESS can also hide a separate mode. Check runs from dispersed starting points and compare tail quantiles and mode occupancy. Escalation leaves the original importance estimate of the normalizing constant unchanged.

## Building the paper

Run these commands from this directory with Typst installed. Both formats use the archived [figures](results/figures/) and [tables](results/tables/).

```bash
typst compile --root .. manuscript/main.typ manuscript/main.pdf
typst compile --root .. --features html --format html manuscript/main.typ manuscript/main.html
```

## Reproducing the results

[The main table](results/tables/tab_main_benchmark.typ) uses the archived seven-model runs. At dimension 202 the earlier threshold sent only seed 2 to IMH (mean error 0.059). The [Poisson comparison](results/tier2_poisson_fixes.json) uses the joint rule, which sent seeds 0 and 2 to IMH (0.080) or NUTS (0.043). The [six-model cloud comparison](results/colab_sota_nuts.csv) used the joint rule with IMH. Its Linespots response is EXAM. The separate AUROC experiment used a different likelihood and reference.

The [R analysis](code/R/analyze.R) uses dplyr, ggplot2, scales, tidyr and readr. Run `make analyze` to regenerate the figures and tables from the archived data. The manuscript typesets the Poisson comparison separately.

The Python benchmarks require JAX, BlackJAX, NumPy and SciPy. These commands overwrite local benchmark outputs. The current fallback rule changes which seeds escalate compared with the archived main table.

```bash
python code/python/run_bench.py
python code/python/run_tier2_poisson_fixes.py
```
