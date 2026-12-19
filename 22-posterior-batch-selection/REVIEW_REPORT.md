# Referee-Grade Review Report — Paper 22

**Manuscript:** *Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion* (`papers/22-posterior-batch-selection/`)
**Date:** 2026-12-19

## Summary of Checks and Fixes

### 1. Self-Containment, Cross-References, and Numbering
- Added `supplement: [Appendix]` to `#set heading(numbering: "A.1", supplement: [Appendix])` in `manuscript/main.typ` and added subsection labels (`<app-thm1>`, `<app-limits>`, `<app-thm3>`) in `manuscript/appendix.typ`.
- Converted single-appendix references across `main.typ` and `appendix.typ` to live Typst references (`@app-deletion`, `@app-informed`, `@app-transition`, `@app-thm1`, `@app-limits`, `@app-thm3`). Verified in both PDF and HTML5 output that all appendix references render as `Appendix A`–`Appendix C` (and `Appendix A.1`, `Appendix C.1`, `Appendix C.5`), with zero `Section A`–`Section C` regressions and zero stale Part I/II or unified-draft references.
- Removed the notation collision where `$N = m + k$` denoted pool size in Definition 1 and Section 3.1 while `$N in {50, 200, 1000, 5000}$` denoted sample size in Section 4.3.
- Fixed a stale comment in `code/python/selection.py` (`# Sweep for Figure 3.` → `# Sweep for Figure 1.`).
- Fixed an undefined shorthand `$g(X_1)$` in Section 3.5 prose to match Theorem 4's `$Pr(E | X_1)$`.

### 2. Audit of Section 4.3 and `code/python/logistic_example.py`
- **Mathematical verification:** Verified the logistic log-posterior, Newton–Raphson Laplace fit, 2D Gauss–Hermite quadrature (`order = 45` vs `65` agrees to `< 2.9e-14`), exact Rao–Blackwellized group density $g_A(y_1, \dots, y_l) = (l + 1)\mathbb{E}_{Y_0 \sim Q}[p_{\mathrm{del}}(Y_0; Y_0, y_1, \dots, y_l)]$, and all three closed-form deletion rules (`p_del_projected_exact`, `p_del_varopt_exact`, `p_del_priority_exact`, verified to $\le 2.2 \times 10^{-16}$ against direct definitions).
- **Stale outputs fixed:** `code/python/logistic_example.py` had been updated to share one set of 4,000 Monte Carlo batches across $k \in \{1, 4\}$ at each $N$ (with `mean(g)` checks), but `results/logistic_laplace.csv`, `results/logistic_log.txt`, Table 1, and Figure 3 still reflected an earlier run with separate draws per $k$ (causing `Raw Q` to disagree between $k = 1$ and $k = 4$ at the same $N$). Re-ran `logistic_example.py` and `make_figures.R`, and updated Table 1, Figure 3, and Section 4.3 text so every reported value and standard error matches `results/logistic_log.txt` and `results/logistic_laplace.csv` exactly (e.g., at $N = 5000$, shared Raw $Q$ is `0.04478 ± 0.00064`, $k = 4$ projected deletion pre-shuffle TV is `0.00358 ± 0.00013` — a $12.5\times$ reduction — vs `0.00747` for priority sampling, `0.00927` for VAROPT, `0.00259` for power-adjusted VAROPT, and `0.02754` for Theorem 1).
- **Honest distinction between exact densities and Monte Carlo TV estimates:** Corrected phrasing in the Abstract, Section 1.1, Section 4.3, Table 1 caption, Figure 3 caption, `code/R/make_figures.R` panel title (`k = 1 spare (exact joint TV)` → `k = 1 spare (whole-batch joint TV)`), `code/python/logistic_example.py` docstrings (also removing a stale `"Dec 16"` draft comment), and `code/README.md`. Clearly stated that quadrature gives exact $D$ and exact Rao–Blackwellized group densities, while whole-batch ($k = 1$) and pre-shuffle grouped ($k = 4$) joint TVs are Monte Carlo estimates over 4,000 shared batches with explicit standard errors.

### 3. Proofs, Citations, Lebedev-Free Boundary, and Build
- **Proof fix in Appendix A.2 (Proposition 1, Part 1):** Corrected the justification of $D \le p d^2/2 + (1-p)a^2/(2(1-a))$ from *"Integrating the second derivative of $w - 1 - \log w$"* (which gives $(1-a)^2$ in the denominator if bounded by its supremum) to *"Integrating the derivative $(w - 1)/w$ of $w - 1 - \log w$ above and below $w = 1$"*.
- Verified all remaining proofs in Appendices A–C and confirmed `bash code/checks/run_all.sh` passes (`deletion` and `constants` both exit 0).
- Confirmed all 30 BibTeX entries in `manuscript/references.bib` are cited (0 unused, 0 unknown).
- Confirmed the Lebedev-free boundary is stated accurately everywhere (only the $\sqrt{e/2}$ refinement in Theorem 4, part 3, uses the symmetric-event variance lemma from `scholz2026pinsker` / `lebedev2026sum`; tightened Section 2.3 from *"almost the entire theory"* to the exact scope).
- Verified `Makefile` targets and confirmed both PDF (`manuscript/main.pdf`) and HTML5 (`format='html'`) compile with zero errors and zero warnings.

### 4. Visual Inspection and Prose Pass
- Inspected all rendered PDF pages and figures (`results/fig_*.pdf`).
- Added thin spacing in `sqrt(e slash 2) thin F` (Section 1.1 and Theorem 4, part 1) to prevent visual crowding of $\sqrt{e/2}F$, grouped `((1 - F(v)) / F(v)) · n F(v)` in Lemma 1's proof, and bracketed `log EE[e^(B / m)]` in Appendix C.1.
- Standardized QED markers across all appendix proofs to flush-right `#h(1fr) $square$` (zero orphan QEDs), inserted `#pagebreak(weak: true)` before Appendix B to eliminate an orphan heading/1-line break, and wrapped Lemma 1 in `#block(breakable: false)` so it no longer splits across pages 15–16.
- Applied a tight `humanizer` + `orwell-writing` prose pass (tightening wordy sentences, fixing subject-verb agreement in Section 2.2, replacing a shallow `-ing` closer in Section 4.3, and removing a live-status phrase *"a separate local Lean rebuild is underway"* from Section 5.3).
