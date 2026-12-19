# Referee Review Report: Paper 21 (*Minimax optimality of bridge sampling under adaptive allocation*)

**Reviewed directory:** `papers/21-bridge-minimax/`  
**Scope:** Line-by-line mathematical audit of Theorems 1–5, Proposition 1, Remark 1, and Appendices A–E; citation and priority audit against `literature/priority_audit.md` and `literature/related_work.md`; code/number/figure verification; humanizer, Orwell/ASD-STE100, and Max-style prose pass; Typst compilation and visual PDF inspection.

**Overall verdict:** All five main theorems (Theorems 1–5), Proposition 1, and Lemmas 1–8 stand up under line-by-line audit. No theorem had to be downgraded. Every gap we found was a local technical slip, missing side-verification, or notation/rounding error, and all have been fixed directly in `manuscript/main.typ`, `manuscript/references.bib`, `code/R/make_figures.R`, and the Python/README documentation.

---

## (a) Mathematical findings and in-place fixes

Every proof in Appendices A–E was audited line by line. Highlights by result:

1. **Main Theorem 1 & Lemma 2 (Coordinate-to-coin reduction, Appendix B):**
   - Verified the smooth $C^\infty$ positive construction on $[0, 1]$ with $q \equiv 1$, the $2\times 2$ linear system for $(U, LW)$, exact preservation of $Z = b/a$ and $J = 2ab/(a+b)$ via horizontal compression of at most two cells, and the order of limits ($L \to \infty$ at fixed budget $B$ and fixed finite grid $\Lambda_B$ before $B \to \infty$, avoiding any circularity when $I_B \to 0$ or $I_B \to 1$).
   - Verified that whole baseline, middle, and high cell profiles are independent of $(a, b, r)$, so coordinate probes and target draws cannot leak $(a, b, r)$ except via cell counts, repeat visits, and compressed/baseline mass, totaling $O((N+1)^2/L)$ in TV distance.
   - **Fixes applied in Appendix B:** Corrected the unvisited-cell denominator from $L^2 - k$ to $L^2 - v_k$ (where $v_k \le k$ is the number of distinct visited cells), and explicitly stated how $\mathcal{A}'$ handles repeated probes to an already visited cell (returning $f$ from the cached type without spending a coin call).

2. **Theorem 2 (Finite-confidence bound, Appendix D):**
   - Verified every numerical inequality on $I \le 1/2$, $0 < d \le 1/2$: $A \ge 0.803 I$, $A(1-A) \ge 0.40 I$, $C \le 0.6622 < 0.663$, $C(1-C) \ge 0.337 I$, $\sinh d \le 1.0422 d < 1.043 d$, and $\mathrm{kl}(A\|C), \mathrm{kl}(C\|A) \le 3.24 I d^2 < 5 I d^2$, giving $n \ge \mathrm{kl}(1-\delta\|\delta)/(10 I t^2)$ via adaptive KL chain rule and binary data processing.
   - **Fix applied in Appendix D:** Tightened the order-of-limits transfer from Lemma 2 so that for each $L$, $\mathcal{A}'_L$ satisfies $\mathrm{kl}(1 - \delta - \varepsilon_L \| \delta + \varepsilon_L) \le 10 n I d^2$ (with $\varepsilon_L = C_\Lambda (2n+1)^2 / L \to 0$), then $L \to \infty$ and $d \downarrow t$.

3. **Theorems 3–4, Proposition 1, and Lemma 3 (Unequal-cost dichotomy & score root CLT, Appendix A & C):**
   - Verified the Cauchy–Schwarz envelope $D(z)^2/N(z) \le w P(z) + (1-w) Q(z)$, convexity of $D^2/N = \sup_y (2yD - y^2 N)$, attainment of $K_F = 2(1-I)s/I$ under a floor and $K_E = 1/P(z^*)$ under exact overlap, and all 9:1 example numbers ($K_F = 20$, equal spending $36$, $z^* = 0.257961$, $w = 0.412345$, $\alpha = 0.292737$, $12.83$ probes/draw, $K_E = 11.01244$, calibrated equal spending $11.15248$).
   - Verified the overlap-floor local path with slack $J_0 = I + I V (B I V)^{-1/4}$: $|J(x) - J_0| = O(\sqrt{IV/B})$ while $(J_0 - I)/\sqrt{IV/B} = (BIV)^{1/4} \to \infty$, so every grid point lies in $\mathcal{C}_F(I)$ uniformly even as $I_B \to 0$ or $I_B \to 1$.
   - **Fixes applied:**
     - **Reciprocal typo in Appendix A (`_Floor_`):** Fixed `"using kappa n_p in place of n_p for the chain"` to `"using n_p / kappa in place of n_p for the chain"` (the effective target count is $n_p/\kappa \approx B/s$; the displayed algebra was already right).
     - **Theorem 3 / Theorem 5 consistency:** Updated $K(w)$ in Theorem 3 from $\max(c_p/w, c_q/(1-w))$ to $\max(d_p/w, d_q/(1-w))$ (minimized uniquely at equal effective counts), matching Theorem 5's direct substitution of $d_p = \kappa c_p$.
     - **Lemma 3 condition (iv) & root-existence proof:** Refined condition (iv) from a whole-sequence dichotomy to a subsequential condition (closing an alternation gap when $J_B \ge I_B$ varies along $B$); clarified that $\mathbb{E} S(\theta) = 0$ forces either $\alpha = \beta = 1/2$ (so $I'$ cancels) or $I' = J \le 2Q, 2P$; noted that $S(-\infty) > 0 > S(+\infty)$ automatically implies strict monotonicity on $\mathbb{R}$.
     - **Lemma 3 CLT step for chains:** Added the missing verification that whenever the target variance share $\lambda_T > 0$, $\mathrm{Var}(T_B) \le \alpha^2 \kappa \mathrm{Var}_p(v)/n_p$ and $n_p \sigma \to \infty$ imply $n_p \mathrm{Var}_p(v) \to \infty$, so Lemma 8 applies to $(v - V_J)/2$, while $\lambda_T = 0$ is handled by Slutsky.
     - **Uniformity in $I$ for Proposition 1:** Added the missing proof that $z_w/V$ stays in a compact subset of $(-1, 1)$ uniformly in $V \in (0, 1)$, and made explicit why rescaling by $V$ keeps $w, \alpha$ in compact subsets of $(0, 1)$ and $N(z) \asymp I V$ uniformly in $z$.
     - **Appendix C (`_Padding_`, Lemma 4, `_Size of the increments_`, `_Intervals_`):** Tightened the padded budget interval to $(B - \min(c_p, c_q), B]$; made the predictable stopping time $\tau$ and the uniform bound $|\mathbb{E} e^{i\lambda \Lambda_\tau} - c| \le \mathbb{E}|1 - c/\Pi_\tau|$ explicit in Lemma 4; corrected the relative Fisher-information variation across the grid from $O(I|x|/V)$ to $O(|x| + I|x|/V) = O((BIV)^{-1/2})$ (covering $I \to 0$ as well as $I \to 1$); sharpened the interval-overlap remark to note that $N_J(z)/D_J(z)^2 \le K_E$ directly whenever $J \ge I$.

4. **Theorem 5 & Lemmas 6–8 (Stationary reversible chain substitution, Appendix E):**
   - Audited every step of the novel adaptive all-estimator lower bound and blocking CLT upper bound:
     - **Lemma 6:** Verified $(1-a)\dot{u} - a\dot{\ell} = r\dot{a}$, denominator $(1-a)u(1-u) + a\ell(1-\ell) = r a(1-a)(2-r)$, Cauchy–Schwarz lower bound $r/(2-r) \cdot \dot{a}^2/(a(1-a))$, and equality iff $\frac{u}{1-u}\frac{\ell}{1-\ell} = \text{const}$.
     - **Existence & gap preservation of $r(x)$:** Verified that $r \mapsto \frac{ra}{1-ra}\frac{r(1-a)}{1-r(1-a)}$ increases strictly from $0$ to $1$ on $(0, 1)$, guaranteeing a unique smooth $r(x) \in (0, 1)$ with $|\dot{r}| \le |T| = O(1/V)$ (using $2 - r \ge 1$, no circularity), so $r(x) \ge \gamma$ holds across the entire grid for $r_0 = \gamma + (BIV)^{-1/4}$.
     - **Lemma 7 & hidden-prefix argument:** Verified the eigenfunction relation $\mathbb{E}[G(\xi_i) \mid \xi_{i-1}] = (1-r)G(\xi_{i-1})$, telescoping identity $r \sum_{i=0}^{m-1} G(\xi_i) = \sum_{i=1}^m d_i + G(\xi_0) - G(\xi_m)$, Doob $L^2$ constant $(8 N \mathrm{Var}\, g + 8\|G\|_\infty^2)/\gamma^2$, and $\Delta^2 T^2 \max_{m \le CB} |\sum_{i < m} G(\xi_i)| = O_P((BIV)^{-1/2}) = o_P(1)$ uniformly over all adaptive policies.
     - **Lemma 8 (Blocking CLT):** Verified the $L^2$ mixing bound (including for complex exponentials), spectral variance lower bound $\mathrm{Var}\, S_n \ge (n \gamma/(2-\gamma) - 2/\gamma^2)\tau_n^2$, fourth-moment bound $C_\gamma(l\tau^2 + l^2\tau^4)$, characteristic-function decoupling, and Lyapunov ratio $O(1/(n\tau^2) + l/n) \to 0$.
   - **Fixes applied in Appendix E:** Added the explicit existence/smoothness justification for $r(x) \in (0, 1)$ and $2 - r \ge 1$; tightened the first-call contribution to $O(I\Delta^2/V) = O(1/B)$ and corrected the transition sum index to $i < m - 1$; resolved a notation collision in Lemma 8's fourth-moment proof (renamed index gaps from $g_1, g_2, g_3$ to $d_1, d_2, d_3$ so they do not clash with $g_r = g(X_{i_r})$); noted the final remainder block of length $< l + k$ in the discarded-index variance bound.

5. **Remark 1 (Multistate overlap Laplacian):**
   - Verified the algebraic identity $(P^\top c)^\top F^+ (P^\top c) = c^\top H^+ c - c^\top D^{-1} c$ directly via $v = M^{-1} P^\top D H^+ c$. Added the explicit hypothesis $P^\top w > 0$ so $M$ is invertible. Confirmed it is framed strictly as a known remark crediting Kong et al. (2003), Tan (2004), and Shirts & Chodera (2008, App. D), and confirmed the sequential betting test was cut.

---

## (b) Citation, reproducibility, and figure fixes

1. **Citations & priority (`manuscript/references.bib`, `manuscript/main.typ`):**
   - Cross-checked all entries against `literature/priority_audit.md` and `literature/related_work.md`. Confirmed: Micaletto (`2610.17403`) §3.4 quote is verbatim, v1 title discrepancy is documented in `.bib`, eq. (5) and proof of Theorem 18 are accurately credited; Tan (2004) cited by DOI with no unverified theorem numbers; Predescu et al. (2024) cited with no mismatched journal equation numbers; Beretta & Tětek (2024) uses proportional/hybrid wording with no "label hiding"; Meng & Schilling (2002) and Wang, Jones & Meng (2022) both cited properly; Bennett (1976) equal-time attribution honestly routed through Hahn & Then (2009); zero `% UNVERIFIED` entries cited.
   - **Added arXiv IDs and URLs to rendered bibliography:** Typst's IEEE style omitted `eprint` on `@misc` entries (rendering Micaletto 2026, Block & Shetty 2026, Gelman et al. 2020, Hirano & Porter 2023, and Micaletto & Vehtari 2025 without arXiv numbers). Converted those five entries to `@article` with `journal = {arXiv preprint arXiv:...}` and `url = {https://arxiv.org/abs/...}` (matching Paper 18's convention), so arXiv IDs, years, and URLs all render cleanly.
   - **Preempted semiparametric efficiency in Section 1** (per `priority_audit.md` recommendation #2) and added a brief citation to Greenwood, McKeague & Wefelmeyer (1998) (`greenwood1998information`, verified from `literature/references.bib`) in Section 6.2 for dependent-simulation information bounds. All 47 BibTeX entries are verified and cited (0 uncited, 0 missing).

2. **Numerical verification & code consistency (`code/`):**
   - Ran `code/verify_constants.py` (all assertions pass), `code/coin_vs_coordinate.py` (exact match), `make verify`, and `make pdf`, and cross-checked every number in `results/minimax_curve.csv`, `results/tail_probabilities.csv`, and `results/gaussian_check.csv` against text, tables, and captions.
   - **Rounding fix:** In `results/minimax_curve.csv` at $I = 0.2, n = 256$, `fixed_balanced_bayes - adaptive_bayes = 0.15785881 - 0.15433967 = 0.00351914`, which rounds to **`0.0035`**, not `0.0036`. Fixed in `manuscript/main.typ` (§3.3) and `code/README.md`. Also updated `z = 0.19` to `z = 0.192` in §4.3 to match Table 1.
   - **Outdated code docstrings & README numbering fixed:**
     - `code/coin_vs_coordinate.py` and `code/minimax_curve.py`: `Lemma 3` $\to$ `Lemma 2`.
     - `code/unequal_cost.py`: `Theorems 5 and 6 / Theorem 7` $\to$ `Theorems 3 and 4 / Theorem 5`.
     - `code/README.md` and `code/R/make_figures.R`: swapped Figure 1 / Figure 2 comments to match manuscript order (Figure 1 = coordinates vs. coins, Figure 2 = minimax curve).

3. **Figures & PDF layout (`code/R/make_figures.R`, `manuscript/main.typ`):**
   - Visually inspected all four PDF figures and rendered manuscript pages against `scholz_theme.R` and Max's monograph figures.
   - **Figure 4 (`results/fig_tail_probabilities.pdf`) fixes:** Replaced literal ASCII `"1.96 sqrt(K/B)"` on the x-axis with an R plotmath expression rendering $1.96\sqrt{K/B}$; tightened the x-axis right limit from `0.66` to `0.60`; updated strip labels to American English (`hard center`); fixed the manuscript caption where `"The last row"` referred to the bottom row of the top panel (`"The bottom row of the top panel"`). Regenerated all four PDFs via `Rscript code/R/make_figures.R`.
   - **Typst layout & cross-reference fixes:**
     - Set `#set heading(numbering: "A.1", supplement: "Appendix")` so appendix cross-references render as `Appendix A`–`Appendix E` instead of `Section A`–`Section E`.
     - Fixed Theorem 4's `@centred` reference from `"The centred score estimator Equation 4"` to `"The centered score estimator (Equation 4)"`.
     - Replaced the forced `#pagebreak()` before Appendix A with `#v(1em)`, eliminating a nearly blank page 13 where the 3-line Section 7.4 sat alone; the compiled PDF is now 21 well-balanced pages with zero errors and zero warnings.

---

## (c) Prose, voice, and humanizer edits

- The Opus draft was already close to Max's plain, direct academic style (no sales words, no "not X but Y" staging, no one-line verdict closers, no bold-label bullet lists in the body).
- **Consistent American English:** The draft mixed US (`normalized`, `minimized`, `optimizing`, `relabeling`) and UK (`centring`, `centred`, `centre`, `centres`, `colour`, `neighbouring`, `analysed`) spellings. Standardized the entire manuscript, Figure 4, and `code/README.md` to American English, matching Max's published papers (`arXiv:2210.06927`, `arXiv:2408.06504`) and ASD-STE100 rule 9.
- **Minor prose polish:** Changed `"Shirts and coworkers"` to `"Shirts et al."` (§6.1), and cleaned up drafting-pipeline meta-narration in §7.3 (`"checked by automated agent reviews"`) while keeping full epistemic transparency that the proofs have not undergone external peer review and documenting where proof complexity sits. Direct quotations (Micaletto §3.4) were left verbatim.

---

## (d) Remaining open questions / decisions for Max before submission

1. **Micaletto (2026) title check:** The arXiv listing (`arXiv:2610.17403`) gives *"Overlap, Not Moments: Finite-Sample Theory for Bridge Sampling"*, whereas the v1 PDF prints *"Overlap, Not Moments: Sample Size and Standard Errors in Bridge Sampling"*. Check whether a v2 reconciles the title before journal submission.
2. **Bennett (1976) primary text:** Section 4.1 explicitly notes that the equal-time recommendation is attributed to Bennett via Hahn & Then (2009) because Bennett's original 1976 PDF was not read directly. If you obtain Bennett (1976) before submission, verify the equal-time discussion directly and remove that caveat sentence.
3. **Year on self-cited working preprints (`scholz06bayesfactorgraph`, `scholz13mbar`):** Neither BibTeX entry currently carries a `year` field (so entries [41]–[42] print without a year). Add `year = {2026}` if you want dates shown on those two working preprints.
4. **Intermediate overlap-interval regime:** As noted in §4.2 and §7.2, the sharp minimax constant when the supplied overlap is known to an interval of width $\lambda \sqrt{I V / B}$ (for fixed $\lambda > 0$) remains open; only the $o(\sqrt{IV/B})$ and $\omega(\sqrt{IV/B})$ regimes are proved here.
5. **External review of Appendix E (Theorem 5):** Although Lemmas 6–8 and both halves of Theorem 5 passed our line-by-line check, the adaptive Markov lower bound (constant-odds path + hidden-prefix maximal inequality) and blocking CLT are the newest and most intricate parts of the paper; flagging them for a specialist colleague before submission is worthwhile.
