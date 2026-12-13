# Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling

[Read the paper](https://papers.numenomics.com/html/14-psis-hurwitz-concentration.html) · [Download the PDF](https://papers.numenomics.com/pdfs/14-psis-hurwitz-concentration.pdf) · [Explore Harlequin Atlas](https://atlas.numenomics.com)

For independent Pareto weights, increasing the number of smoothed weights reduces heavy-tail oracle variance while leaving the leading midpoint bias unchanged. The paper derives the bias coefficient, studies clipping at the sample maximum and tests a correction based on a zero of the Hurwitz zeta function. The concentration bounds center on the conditional mean at the population threshold. They apply to the oracle with known shape.

## Which smoother produced the results?

[The Python implementation](code/python/psis_theory.py) uses `hz_psis_gated_smooth` for Algorithm 1. It blends capped midpoint PSIS and the uncapped regularized offset **before normalization**. The ungated arm is `hz_psis_smooth`. The fitted correction can increase error. For Pareto weights at $k=0.70$ and $S=100{,}000$, gated RMSE exceeded capped PSIS by 12.6%.

- The tail length is $M=\min(\lfloor S/5\rfloor,\lfloor3\sqrt S\rfloor)$. Fitting requires at least five tail observations. The Zhang–Stephens fit shrinks the raw shape to $(M\hat k_{\rm raw}+5)/(M+10)$.
- For $0<\hat k<1$, let $s=(1+\hat k)/\sqrt M$. The regularization uses $r=(1-\hat k)/(1.5s)$ and $\lambda=r^2/(1+r^2)$. The offset interpolates from $1/2$ to the approximate Hurwitz zero at $\max(0,\min(\hat k,1-0.5s))$. The corrected GPD quantiles use $\min(\hat k,0.96)$.
- Set $v=\operatorname{clip}((\hat k-0.5s-0.68)/0.12,0,1)$. The corrected arm gets weight $v^2(3-2v)$. Outside the open shape interval or with `signed_integrand=True`, Algorithm 1 returns capped midpoint PSIS. The separate `snis_integrand_split_estimate` smooths positive and negative contributions independently.

The Rust crate `numenomics-diag` defaults to ungated `HzPsisMode::SeReg`. It returns normalized log weights and raw Kish ESS. For finite fits it reports `Good` below 0.5, `WarnInfiniteVar` from 0.5 to below 0.7 and `Fail` from 0.7 onward. These quality labels are independent of the gate. Rust defaults to undefined for tied tails. Python returns unchanged weights and a zero sentinel for tied tails or insufficient draws.

Harlequin's `atlas/rust/src/samplers/psis_is.rs` applies the same gate to separately normalized arms. Intermediate blends can differ from Algorithm 1. Its standalone `shared/metrics.py` diagnostic uses a ceiling for the square-root term, at least five tail observations, positive excesses only and a different grid average without prior shrinkage.

Algorithm 2 in `khat_second_order_diagnostic` compares a nested-tail heuristic with changing the standard diagnostic cutoff. Both buffers default to $z=1$. Their relative performance varies with the false-alarm rate. Pudding's Lean proofs cover defensive raw importance sampling and auxiliary inequalities. Appendix A gives the arguments for the smoothed estimators.

## Reproduction

Run these commands from this directory. The checked-in figures and tables suffice for both Typst builds.

```bash
make pdf
make html
make test
```

The [Makefile](Makefile) uses the sibling Harlequin environment through `uv` for Python. With NumPy, SciPy and pytest installed, `python -m pytest -q code/python/test_psis_theory.py` also runs the 19 tests. The tests read the archive and use temporary files for write checks.

To regenerate the results, `make bench` runs [the experiment suite](code/python/run_experiments.py) and **overwrites the CSV and JSON files** in [results](results/). Then `make all` runs [the R analysis](code/R/analyze.R) and compiles [the manuscript](manuscript/main.typ) to PDF. Run `make html` again to refresh HTML. The R script uses ggplot2, dplyr, tidyr, readr, scales and gridExtra.

The archive used for the reported comparisons has SHA-256 `c1b881901f3300e61c0b7fbfe77eb75593d70eb48ff0ba0cb1d0053afbd7ec97` over the concatenated CSV files in filename order. This identifies the snapshot across partial runs.
