# Paper 9: Stein-Constrained Lasserre Moment-SOS Hierarchies

**Title:** Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies

This directory contains the literature review, mathematical scaffold, Python implementation, R analysis pipeline, vector figures, Typst tables, and publication manuscript for **Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies**.

## Overview

Standard Bayesian inference methods—Markov chain Monte Carlo (MCMC), Hamiltonian Monte Carlo (HMC/NUTS), and variational inference (VI)—provide either asymptotic guarantees with unquantified finite-sample bias or fast point approximations without global containment certificates, especially on multimodal or non-convex posteriors. This work develops a **sampling-free, globally certified** framework for bounding posterior expectations $\mathbb{E}_p[f(x)]$ of unnormalized Gibbs/exponential-family densities $p(x) \propto \exp(V(x))$ on compact semi-algebraic domains $K \subset \mathbb{R}^d$ (such as $[-1, 1]^d$):

1. **Boundary-Vanishing Stein Moment Equations:** Using polynomial test functions $g_i(x) \cdot x^\beta$ that vanish on $\partial K$, integration by parts (Stokes' theorem) eliminates boundary integrals and yields exact linear identities on the raw moments $m_\alpha = \mathbb{E}_p[x^\alpha]$ without knowing the normalizing constant $Z$.
2. **Lasserre Moment-SOS SDP Hierarchy:** Combining the Stein moment equations with Lasserre positive semidefinite (PSD) moment matrices $M_r(m) \succeq 0$ and Putinar localizing matrices $M_{r - d_j}(g_j m) \succeq 0$ produces a hierarchy of semidefinite programs whose optimal values monotonically tighten lower and upper bounds on $\mathbb{E}_p[f(x)]$.
3. **A Posteriori Certified Dual SOS Bounds:** Extracting explicit PSD dual sum-of-squares (SOS) certificates and bounding residual norms rigorously certifies containment even under finite interior-point solver tolerances.
4. **Correlative Sparsity & Taylor-Model Enclosures for Non-Polynomial Potentials:** Exploiting the correlative sparsity graph of $V(x)$ decomposes the SDP into independent or clique-coupled blocks, while interval/Taylor-model sup-norm enclosures $|V(x) - \hat{V}(x)| \le \delta_V$ extend certified containment from exact polynomial log-densities to general smooth non-polynomial posteriors.

## Directory Layout

- `literature/literature_notes.md`: Comprehensive literature positioning, gap analysis, and exact theorem statements to prove.
- `manuscript/references.bib`: Verified peer-reviewed BibTeX bibliography.
- `manuscript/main.typ`: Typst manuscript (to be authored).
- `code/python/`: Core Python implementation and benchmark runner.
- `code/R/`: R analysis scripts for publication figures and Typst tables.
- `results/figures/` & `results/tables/`: Generated vector plots and Typst tables.
- `reviews/`: Peer-review critiques and revision logs.

## Reproducibility

From `papers/09-stein-sos-moments/`:

```bash
# 1. Run the Python benchmark suite
make bench

# 2. Generate R figures and Typst tables, then compile manuscript/main.pdf
make all
```
