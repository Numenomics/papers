# Paper 10: Coalescence Engineering for Unbiased Parallel HMC

**Working Title:** Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo

This directory contains the literature review, verified bibliography, JAX/Python implementation, benchmark suite, R analysis pipeline, vector figures, Typst tables, and publication manuscript for **Paper 10**.

## Overview

Unbiased Markov chain Monte Carlo (MCMC) via coupled chains and the Glynn--Rhee telescoping estimator removes burn-in bias and enables embarrassingly parallel estimation across independent replicates. In practice, however, coupled Hamiltonian Monte Carlo (HMC) suffers from slow coalescence, heavy-tailed meeting times $\tau$, and severe variance inflation on anisotropic, curved, or high-dimensional posteriors.

Paper 10 develops a systematic **coalescence engineering** framework for exact, finite-sample unbiased parallel HMC:

1. **Pilot-Conditioned Frozen Preconditioning:** A short adaptive HMC pilot fits a frozen initial distribution $\pi_0$, a whitened preconditioner $L = \mathrm{chol}(\Sigma_0)$, and HMC/MALA step scales. Conditioning on the pilot preserves exact finite-sample unbiasedness by the law of total expectation.
2. **Two-Scale Whitened Reflection--Maximal + Synchronous HMC Mixture:** A frozen $\pi$-invariant mixture kernel combining synchronously coupled preconditioned HMC (to contract macro-scale separation along curved valleys) with two-scale reflection--maximal coupled preconditioned MALA in whitened coordinates (to achieve rapid micro- and meso-scale coalescence).
3. **Strict Untruncated Exactness & Parallel Scaling:** Shared Metropolis--Hastings uniforms, exact whitened mean gaps, no pair-rescue teleports, and untruncated Glynn--Rhee / $L$-lag bias correction, vectorized for parallel execution in JAX/BlackJAX and evaluated on synthetic pathologies and `posteriordb` benchmarks.

## Directory Layout

- `Makefile`: Build automation (`make bench`, `make analyze`, `make pdf`, `make all`, `make clean`).
- `literature/literature_notes.md`: Literature positioning, research gaps, and quantitative baselines to beat.
- `manuscript/references.bib`: Verified peer-reviewed BibTeX bibliography.
- `manuscript/main.typ`: Typst publication manuscript (to be drafted).
- `code/python/`: Core JAX implementation and multi-seed benchmark runner (`run_bench.py`).
- `code/R/`: R analysis scripts (`analyze.R`) generating vector figures and Typst tables.
- `results/figures/`: Generated vector figures (`.svg`, `.pdf`).
- `results/tables/`: Generated Typst tables (`.typ`).
- `reviews/`: Peer-review critiques and revision logs.

## Reproducibility

From `papers/10-coalescence-unbiased-hmc/`:

```bash
# 1. Run the Python benchmark suite
make bench

# 2. Generate R figures and Typst tables, then compile manuscript/main.pdf
make all
```
