# Referee Review Report: Paper 19

**Manuscript:** *Sharp Pinsker bounds for iid products and minimax selection of posterior batches*  
**Author:** Maximilian Scholz  
**Reviewed:** 19 December 2026  
**Files audited and updated in place:** `manuscript/main.typ`, `manuscript/appendix_part1.typ`, `manuscript/appendix_part2.typ`, `manuscript/references.bib`, `code/python/curves.py`, `code/R/make_figures.R`, and regenerated `results/fig_*.pdf`, `results/curve_tv_vs_m.csv`, `results/transition.csv`, `results/curves_log.txt`, and `manuscript/main.pdf`.

---

## Overall assessment

The mathematical core of the manuscript is remarkably sound. Every major theorem (Theorems 1–8), lemma (Lemmas 1–8), and proposition (Propositions 1–4) was audited line by line across both appendices (`appendix_part1.typ` and `appendix_part2.typ`), checking every algebraic identity, derivative, sign, quantifier, branch condition, edge case, and numerical constant. No theorem statement had to be weakened or retracted.

However, the audit uncovered **two severe rendered-equation bugs** in the compiled PDF (caused by Typst fraction precedence), **one wrong Lean theorem citation** in Remark 1, **one misspelled author name** and **19 missing arXiv identifiers** in the rendered bibliography, **one mathematical mismatch on Figure 4's asymptote labels and caption**, several minor proof-clarity and notation slips, and a handful of prose/spelling inconsistencies. All of these have been fixed directly in place, and the checkers, figure pipeline, and Typst build all pass cleanly with zero errors and zero warnings.

---

## (a) Mathematical and statistical audit: findings and fixes

### Summary by result

| Result | Audit status | Key checks & notes |
| :--- | :--- | :--- |
| **Lebedev Thm 1.1 → Lemma 2** (`app-lebedev`) | Verified | Self-contained derivation of the `2 - 1/k` exponent and `3k/n` remainder from Lebedev's recursion (`Theorem 1.1` only; `Corollary 1.2` is explicitly excluded). Edge cases `k = 1`, `e = 0` (`a = k - 1`), and `a = n` (`t = 0`) all hold. |
| **Lemma 1** (`app-lebedev` A.3) | Verified + tightened | The proof works directly on any measurable space without finite-alphabet discretization. Added explicit citation of Fubini's theorem for measurability of the section `g(x)` and `E[d_i / D_1 | X_i] = g(X_i)`, and noted that Lemma 2 applies pathwise to `F_n` because `n_0(m)` depends only on `m`. |
| **Theorem 1** (`app-thm1` B.1–B.9, Lemma 3–4) | Verified + 3 fixes | All identities in B.1–B.3, compactness and lower semicontinuity with singular mass in B.4 (`E_Q[X 1_{X>K}] <= K e^{-K}` holds because `x e^{-x}` decreases for `x >= 1`), first variations in B.5, quadratic Hermite interpolation in B.6, two-contact bound in Lemma 3, tilt/Hölder/moment identity in B.8, and analytic tails + interval cover in Appendix C all verified. Fixed two broken Typst fractions (eqs. (42) and (54)), an endpoint typo in C.3, and imprecise weak-convergence wording in B.4. |
| **Proposition 1** (`app-poisson` D) | Verified | Part 3 (`T_m(c) / sqrt(c) -> (1 - 1/(2m))^{m - 1/2}`), which the draft flagged as unreviewed, was checked algebraically step by step and is exact; updated "Status of the proofs" accordingly. |
| **Theorem 2** (`app-poisson` D) | Verified + tightened | Confirmed the `+` sign on `c A V'(c) / (2m)` (contrary to a `-` typo in `literature/priority_audit.md`) via the expansion `C_z(x, s) = C_0(x, s)(1 - z x/2) + O(z^2)` and gradient proportionality. Broadened the Poisson-optimality proof from `x < s` to arbitrary `x, s >= 0`. |
| **Theorem 3** (`app-stability` E.1–E.4) | Verified + tightened | Verified the exact residual identity (`R_c = m E_Q min(chi(U), chi(U-y)) + m e^{z Lambda - y} sigma >= 0`), the rank-1 identity `R_c = y G_c`, the local `U_0 > 2/5` bound, the `chi(a' + b') <= C(chi(a') + b'^2)` transfer, and the reverse `2 x 2` linear-system inversion. Added the explicit inequality `(lambda - eps) e_0 <= 1 + eps m y H_*` justifying boundedness of `e_0` and `R_c` at a maximizer in E.3. |
| **Theorem 4 & Lemma 5–6** (`app-fixed` F.1–F.5) | Verified + 1 fix | Verified that `0 < k/m < rho_I <= 1/2` forces `m >= 3`, that Lemma 6's `Delta / L^2 >= (-A_Y + c_1) F/m` handles singular mass `sigma > 0`, that eq. (47) stays valid for `Delta < 0`, that `D_1(p_B) L^2 A_Y / m = (1-s)^m s / (s-r) = Gamma` holds identically, and that the `rho^{1/4}` band coupling costs `O(F sqrt(rho))`. Fixed Remark 1's Lean identifier (`sharpRounding` -> `tailRounding` in `Rounding.lean`, ranks `>= 32`). |
| **Theorem 5 & Prop. 2** (`app-deletion` G.1–G.2) | Verified | Verified the signed-density reduction, Young-type bound `eq-young`, balanced group sum, log-weight stability, `m = 256` separation, `O(sqrt(D))` derivatives for VAROPT and product-weight resampling, and the `6(m+k)D` power-adjusted VAROPT coupling. |
| **Theorem 6 & Lemma 7** (`app-informed` H.1–H.5) | Verified | Verified the informed lower bound (`R_* >= J(H) - 3t`), the exact group identity `g - g_0 = E_z B(T) - A` with `A >= 0`, the decreasing-cutoff martingale `N(v) = E[R | G_v]` (including ties), Doob's `L^2` maximal bound `E K^2 <= 4 E R^2`, both branches of `T` vs `theta`, the `Var(Y) >= ((1-F)/F) b(v)^2` bound, telescoping product multipliers, and every rational inequality (`47/5`, `29/3`, `< 12`). |
| **Theorem 7** (`app-transition` I.5) | Verified + tightened | Verified eq. (104), the fourth-factorial-moment bound `R_* <= (2187/8) tau^2 < 384 tau^2`, the separation `h_1(p'') - h_1(p') >= tau/2`, and the tight final margin `(3/64 - 1/256 - 384 * 2^{-15}) tau = tau/32`. Added the explicit shift choice `C = log(1 - p d)` in the diffuse-proposal construction so the visible log weights match identically across `p'` and `p''`. |
| **Theorem 8, Lemma 8, Props. 3–4** (`app-transition` I.1–I.4) | Verified + 1 fix | Verified the `sqrt(13/12)` proportional-clipping calculation (including the exact cancellation of the `u` terms upon integrating out `B_n`), Lemma 8, the negative-threshold Lipschitz bound `1/2`, the `119/12 < 10` upper bound, the lower bound `D <= eps` and `(1 - 2r - s) F(r,s)`, Proposition 3's Rayleigh-quotient eigenvalue fix and `U/F` monotonicity, and Proposition 4's priority-sampling conditional density and `u < w <=> t < w` equivalence. Fixed Theorem 8's notation `R_{m,k}(eps)` -> `R_{m,k}(C)` to match Definition 1. |

### Concrete mathematical / formalization fixes applied

1. **Broken rendered fraction in Appendix B.8, eq. (42) (`appendix_part1.typ`):** `/ sin theta` was parsed by Typst as `(... / sin) * theta`, rendering `\theta` outside the denominator. Fixed to `/ sin(theta)`.
2. **Broken rendered fraction in Appendix C.2, eq. (54) (`appendix_part1.typ`):** `F_z (q_star) / eta_m^2` was parsed by Typst as `F_z * (q_star / eta_m^2)`. Fixed to `(F_z (q_star)) / eta_m^2`.
3. **Wrong Lean theorem name in Remark 1 (`main.typ`):** Remark 1 cited `sharpRounding` for ranks at least 32. In `pudding/overlap/`, `AppliedOverlap.lean`'s `sharpRounding` holds for `k >= 6`, whereas the small-`(c, rho)` argument in `critical-review/README.md` uses `tailRounding` in `Rounding.lean` (which requires `k >= 32`). Fixed to `` `tailRounding` in `Rounding.lean` ``.
4. **Notation precision in Section 3.1 (`main.typ`):** Clarified `If Q and P are equivalent, W = dP/dQ and L = log W, then E_Q e^L = 1...` (so it does not conflict with the singular-mass case `E_Q e^X = 1 - sigma` used in Section 5 and Appendix B.4).
5. **Variable naming bug in Appendix C.3, step 5 (`appendix_part1.typ`):** Replaced `(b - a)` and `(a + b)` with `(b_1 - a_1)` and `(a_1 + b_1)` to match the box endpoints `[a_1, b_1]` introduced in C.3.
6. **Consistent minimax-risk notation in Theorem 8 (`main.typ`):** Replaced `R_{m,k}(epsilon)` with `R_{m,k}(C)` for a binary-rich class `C` with `D <= epsilon`, matching Definition 1.
7. **Proof clarifications:** Added explicit Fubini measurability and pathwise application of Lemma 2 in Appendix A.3; corrected "by bounded convergence" to weak continuity of bounded continuous functions on product spaces in Appendix B.4; removed the unnecessary `x < s` restriction in Appendix D's Poisson optimality proof; added the explicit bound `(lambda - eps) e_0 <= 1 + eps m y H_*` in Appendix E.3; and added the explicit shift `C = log(1 - p d)` in Appendix I.5.
8. **Direction convention check:** Verified across the abstract, main text, all appendices, captions, `code/README.md`, and Python scripts that `Q` is always the proposal, `P` is the target, the budget is on `KL(Q || P)`, and Chatterjee–Diaconis and Block–Polyanskiy are consistently contrasted as using the reverse direction `KL(P || Q)` / `D_f(P || Q)`. Note that Appendices B.5–C.1 and E.3 temporarily redefine `W = dQ/dP` locally (explicitly declared at first use in B.5) with all signs consistent.

---

## (b) Citation, reproducibility, code, and figure fixes

### Citations (`manuscript/references.bib` & `main.typ`)

- **All 45 citations cross-checked:** Every `@key` in `main.typ` and both appendices resolves to one of the 45 entries in `manuscript/references.bib`, with zero missing keys and zero unused entries.
- **Priority and attribution verified:** Fedotov, Harremoës & Topsøe (2003) is properly credited for `m = 1` in Theorem 1; Shin, Pang & Jun (`arXiv:2609.34639`, Uniform Race) is credited for `m = 1` bounded-ratio selection in Remark 2; Lebedev (`arXiv:2612.24469v1`) is cited only for Theorem 1.1; Hu et al. (2025), Guntuboyina et al. (2014), and Wellner (1978) all match `literature/related_work.md`'s caveats; and Parity Replay (`li2026parity`) is absent.
- **Author typo fixed:** `Top{\o}e, Flemming` in `fedotov2003refinements` rendered as "F. Topøe" on page 33. Fixed to `Tops{\o}e, Flemming` ("F. Topsøe").
- **Missing arXiv identifiers fixed:** All 19 `@misc` arXiv preprints in `references.bib` rendered without any arXiv ID or venue in Typst's IEEE bibliography style (e.g., Lebedev appeared only as `N. Lebedev, “Maximizing the sum of squared degrees in every fixed rank.” 2026.`). Converted those 19 entries to `@article` with `journal = {arXiv preprint arXiv:<id>}` (matching `18-split-reference-evaluation` while preserving `eprint`, `archivePrefix`, and all verification comments).

### Code, checkers, and numbers

- **`bash code/checks/run_all.sh`:** Re-run and verified: all 7 exact rational/integer checker runs (`deletion`, `constants`, `protect`, `product_review`, `crossing`, `crossing_joint`, `product_cover`) exited with status 0 in 18 seconds total.
- **Cross-checked every quoted number against script logs:**
  - `T_1(2) = 0.86515`, `V(2) = 0.86483` (`curve_tv_vs_m.csv`: `0.86515145`, `0.86482662`).
  - `m = 4000` scaled gap agrees with `c A V'(c) / 2` to 4 significant digits at `c in {0.1, 0.5, 2.0}` (relative errors `5.1e-5`, `5.2e-5`, `1.6e-4`).
  - `m = 1` vs Fedotov–Harremoës–Topsøe: max abs diff `4.4e-16` (quoted as `4 * 10^{-16}` / `4.4 * 10^{-16}`).
  - Random 3- and 4-letter falsification search: 120 starts across 7 `(m, c)` cells, max excess `4.11e-15` (updated `4 * 10^{-15}` in Section 7 to `4.1 * 10^{-15}`).
  - `m = 256` separation numbers (`7.72281e-6`, `1.245609e-5`, `4.60e-8`, ratio `> 208`) all match `selection_log.txt` and `checks/constants.txt`. Fixed Section 6.3's reference from "Section 7" to `selection.py` (since Figure 3 plots `m in {16, 128}`, not `m = 256`).
  - Lean replay counts (`371 stages`, `32,206 declarations`, `0 skips`) match `pudding/overlap/reproduce.sh` and `audit_receipt.py`. Updated `Lean 4.37` to `Lean 4.37.0` to match `pudding/lean/lean-toolchain`.
- **`code/python/curves.py` cleanup:** Updated stale docstring (`Theorems 1-3 and Theorem 5` -> `Theorems 1-4 and 8 and Propositions 1 and 3`) and log message (`expansion (24)` -> `expansion (12)`).

### Figures (`code/R/make_figures.R` & `results/fig_*.pdf`)

- **Figure 4 (`fig_transition.pdf`) — mathematical label error & overlap fixed:** Because the y-axis plots `Worst-case risk / s`, the dotted asymptotes are `1 / sqrt(e)` (`~ 0.6065`) and `s / (2r)`, not `s / sqrt(e)` and `s^2 / (2r)`. In addition, the old `s/sqrt(e)` label sat directly on top of the solid blue curve. Updated `curves.py` CSV labels, `make_figures.R` annotations (moving `1 / sqrt(e)` cleanly below the curve at `(0.04, 0.45)`), and Figure 4's caption in `main.typ`.
- **Figure 2 (`fig_batch_size.pdf`) — missing log-spaced points fixed:** `curves.py`'s `np.logspace(0, 3, 80)` rounded past `32, 64, 128, 256, 512`, leaving Figure 2 with points only at `1, 2, 4, 8, 16, 1000`. Explicitly unioned `{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000}` into `ms` in `curves.py` so the marked powers of two appear cleanly across the whole log axis.
- **Figure 3 (`fig_selection_exact.pdf`) — ggplot warning eliminated:** Filtered `Bound (m+1)(m+2)D/2` out of `pts3` in `make_figures.R` so `Rscript code/R/make_figures.R` now runs with zero warnings.
- **Style check:** All four figures match Max's monograph style (`scholz_theme.R`, `theme_bw`, boxed light-gray facet strips, Tol/Batlow colorblind-safe palettes, redundant linetype and shape encodings, clean typography, no clipping).

---

## (c) Prose, voice, and humanizer/orwell-writing edits

The draft already followed Max's voice well (practical Bayesian motivation first, first-person plural, short declarative sentences, honest scope limits, no bold-label bullet lists or sales words). The line-by-line pass fixed the remaining tells and inconsistencies:

1. **Undefined symbol in abstract:** Defined `D = KL(Q || P)` in the second sentence of the abstract before using `D` in `(m+1)(m+2)D/2`, `12 m D`, and `sqrt(D)`.
2. **Humanizer tells removed:**
   - Replaced `"The selection problem has a testing problem at its core."` (Humanizer §3) with `"A testing problem governs what any selector can achieve."`
   - Merged repeated `"At small budgets ... At small budgets ..."` openings in Section 1.1 (Humanizer §7).
   - Replaced `"additionally needs"` in Section 8.1 (Humanizer §12) with `"also needs"`.
   - Tightened `"Laplace approximations and other fitted approximations"` to `"Laplace fits and other approximations"` (Section 1) and `"target estimation of sums and are not chosen for"` to `"target subset-sum estimation rather than"` (Section 2.2).
3. **American English spelling consistency (Orwell STE #9):** Standardized British spellings `favours` (3 occurrences) and `least favourable` (2 occurrences) to `favors` and `least favorable`, matching `behavior`, `normalizing`, `formalized`, `generalizes`, and `characterize` throughout the manuscript.
4. **Cross-reference consistency:** Fixed `Section I.1` -> `Appendix I.1` in Section 6.1, and updated Section 8.3 ("Status of the proofs") so it accurately reflects that Proposition 1 part 3 has now received internal mathematical review (while emphasizing that none of the written proofs have undergone external peer review).

---

## (d) Remaining open questions and decisions for Max

1. **Split into two papers or keep together?**  
   **Recommendation: split.** At 35 pages (13 main + 19 appendices + 3 references), the two halves serve distinct audiences and have minimal logical coupling:
   - *Paper 19a (Part I + Theorem 4, Appendices A–F):* Self-contained information-theory / probability paper (*"The exact Pinsker curve for iid products"* or adding minimax fixed-budget selection). Ideal for *IEEE Transactions on Information Theory* or *Bernoulli*. Explicitly scoped as conditional on Lebedev (`arXiv:2612.24469v1`, Theorem 1.1).
   - *Paper 19b (Section 6, Appendices G–I):* Self-contained statistical methods paper on projected log-weight deletion, oracle regret, VAROPT separation, and the transition curve. Nearly **Lebedev-free** (only the `sqrt(e/2)` refinement of `U(r,s)` to `F(r,s)` in Theorem 8 uses Lemma 1; Theorems 5–7 and Propositions 2–4 are completely unconditional). Ideal for *Annals of Statistics* or *JRSS-B*, especially if paired with a worked posterior example.
2. **Dependence on an unrefereed v1 preprint (`lebedev2026sum`, 15 Dec 2026):**  
   The Lean replay (`371 stages`, `32,206 declarations`, `0 skips`) provides strong assurance, and the paper is candid about the dependency. Before submission, decide whether to re-run `pudding/overlap/reproduce.sh` and `pudding/lean` (`lake build`) on a machine with Lean installed so Section 8.3 does not have to say "We did not rebuild either development for this draft."
3. **Real posterior example for Part II:**  
   Right now the manuscript has exact synthetic calculations and a Gaussian bound-certification example (Section 8.1), but no real Bayesian model (e.g., Laplace/VI proposal on a benchmark posterior). If Part II goes to a statistics journal, adding one brief real-model experiment showing both where the `k / m^2` budget regime is realistic and where standard VI falls short will preempt the main applied-referee objection.
4. **Existential constants and strict-maximum tie-band question:**  
   `rho_I` in Theorem 4 and `kappa_I, K_I` in Theorem 3 are existential; making them effective (or proving/disproving whether a strict-maximum rule without a `rho^{1/4}` band fails in a three-cell model) remains open and is honestly flagged.
5. **Copy-editor pass on pre-2025 arXiv venues:**  
   Several older preprints in `references.bib` (`yao2018evaluating`, `domke2018importance`, `burda2016importance`, `dhaka2021challenges`, `axelrod2019sample`, `cohen2008varopt`, `douc2005comparison`) are cited by their verified arXiv records without journal/conference publication venues because those venues were not verified in the literature audit. Before journal submission, verify and upgrade any published venues (e.g., ICML / ICLR / NeurIPS / JACM / SODA) from primary records.
