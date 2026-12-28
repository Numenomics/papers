# Spectral Neck Pencils and Neck-Mass Discrimination

*Affine-Invariant Black-Box Discovery of Scale Funnels without Prior–Likelihood Confusion*

## Overview

This directory contains the Typst manuscript (`manuscript/main.typ`) and verified BibTeX bibliography (`manuscript/references.bib`) for **Spectral Neck Pencils and Neck-Mass Discrimination**.

The paper introduces *NeckPencil*, a purely black-box, affine-invariant geometric discovery method for rotated multi-driver scale-coupled hierarchical posteriors accessed solely through an unsplit log-density and gradient oracle. Using a two-point Hessian pencil $H(x_1)^{-1} H(x_2)$, eigenspace second differences, a unimodular complement shear, and a $C^2$ flat-top bounded non-centering transport, the method recovers and flattens rotated scale funnels without program-graph inspection. To prevent local Hessian detectors from mistaking scale-coupled likelihood blocks for hierarchical scale priors, the paper establishes a fiber-marginal identifiability obstruction and resolves it with an affine-invariant one-sided neck-mass gate ($\kappa/n < 1/2$) paired with an analytic separability consistency check. All core algebraic, measure-theoretic, and invariance theorems are proved in full in the manuscript and machine-checked in Lean 4 under standard axioms without unproved admissions.

## Building

From this directory inside the papers checkout:

```bash
make pdf
make html
```

The builds use the shared Typst template in `../shared/typst/paper.typ` (Typst 0.15.1) and write `manuscript/main.pdf` and `manuscript/main.html`.

## Status

The mathematical theory, algorithmic specification, perturbation analysis, and experimental protocol are complete. Standalone cross-engine empirical benchmark tables are marked with explicit placeholders pending execution of the experimental suite.
