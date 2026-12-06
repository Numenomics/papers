# Paper 7: White-Box Compiler-Pass Reparameterization and Local Flattening for HMC/NUTS

**Working Title:** White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo

This directory contains the literature review, verified bibliography, JAX implementation, benchmark harness, R analysis pipeline, vector figures, Typst tables, and publication manuscript for Paper 7.

## Core Idea

Standard Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) treat the target log-density $\log p(\theta)$ as a black-box gradient oracle, forcing either manual user reparameterization, expensive implicit Riemannian integrators, or high-variance black-box neural flow training. This paper introduces a **white-box compiler-pass reparameterization and local flattening pipeline** that:

1. **Inspects the traced computation graph (`jaxpr`) and local second-order geometry** to detect hierarchical scale-location (funnel) couplings and order-invariant scale anchors without modifying user model code.
2. **Constructs an explicit, unbounded, permutation-equivariant triangular flattening diffeomorphism** combining analytical exponential non-centering, sequential nonlinear ridge straightening, and score-regression / Laplace affine whitening—with exact $O(d)$ or $O(d^2)$ closed-form inverse and log-Jacobian determinant.
3. **Freezes the learned bijection before sampling** and executes exact Euclidean HMC/NUTS (optionally interleaved with audited independence Metropolis-Hastings when the flattened density approaches $\mathcal{N}(0, I)$) in the flattened coordinates, guaranteeing exact target invariance via the change-of-variables formula.

## Directory Layout

- `literature/literature_notes.md`: Positioning, literature taxonomy, open gaps, and quantitative baselines to beat.
- `manuscript/references.bib`: Verified peer-reviewed BibTeX bibliography (47 entries).
- `manuscript/main.typ`: Typst manuscript (to be authored).
- `code/python/`: Self-contained JAX compiler-pass rewriter, flattening transport, and benchmark runner.
- `code/R/`: R analysis scripts for vector figures (`.svg`, `.pdf`) and Typst tables (`.typ`).
- `results/figures/` & `results/tables/`: Generated benchmark outputs, plots, and tables.
- `reviews/`: Internal review notes and revision logs.

## Reproducibility

From `papers/07-compiler-reparam-hmc/`:

```bash
# 1. Run the Python benchmark suite
make bench

# 2. Generate R figures and Typst tables, then compile manuscript/main.pdf
make all
```
