# Referee Review Report — Paper 19

**Manuscript:** *Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence*  
**Scope:** `papers/19-product-pinsker/` (self-containment after split, math/notation/citations, build targets, visual inspection, and `humanizer` + `orwell-writing` prose pass).

---

## 1. Self-Containment & Cross-References

- **Stale unified-draft references:** Zero occurrences of "Part I", "Part II", or stale unified-draft section/theorem pointers in `manuscript/main.typ`, `manuscript/appendix.typ`, or `code/README.md`.
- **Fixed appendix supplement bug (`manuscript/main.typ`):** `#set heading(numbering: "A.1")` omitted `supplement: [Appendix]`, causing `@app-stability` and `@app-crossing` to render as `Section E` (pp. 13–14) and `Section C` (p. 15). Updated to `#set heading(numbering: "A.1", supplement: [Appendix])`; all 25 rendered appendix references now read `Appendix A`–`Appendix F`, with zero `Section [A-Z]` occurrences in `main.pdf`.
- **Fixed internal appendix reference (`manuscript/appendix.typ`, B.9):** Changed `Sections B.5 and B.6` to `Appendices B.5 and B.6` and `the branch condition of B.7` to `the branch condition of B.8` to match Appendices E.2 and F.3 (where B.8 opens with the branch assumption $p > 1/2 + 2\sqrt{m}\eta_m\theta$).
- **Numbering consistency:** Verified all environments in order — 1 Definition, 4 Theorems, 1 Proposition (parts 1–3), 6 Lemmas, 2 Remarks, Sections 1–8, Appendices A–F, and Figures 1–2. Aligned `code/README.md` (`Proposition 1(iii)` -> `Proposition 1 (part 3)`).
- **Companion Paper 22 pointer (`manuscript/main.typ`, Sections 1.1 & 5, Remark 1):** Verified against `22-posterior-batch-selection/` and tightened transitions to point cleanly to the companion paper on posterior batch selection under reverse KL (projected log-weight deletion in the vanishing-budget regime, finite-sample joint error bounds, and uniform regret against an informed selector).

---

## 2. Math, Notation, Citations & Build

- **Fixed Typst math precedence typo (`manuscript/appendix.typ`, B.3):** `-T_m''` parsed as $-T_{m''}$ (tiny double prime on subscript $m$ on p. 13). Fixed to `-T''_m`, rendering cleanly as $-T''_m$. Audited all other subscript+prime expressions across both files; none affected.
- **Fixed symbol clarity and antecedents (`manuscript/main.typ`):**
  - Declared the domain $\Omega$ in Definition 1 (`on a standard Borel space $Omega$`) before using $A \in \Omega^m$.
  - Removed ambiguous antecedent after Proposition 1 (`This constant` -> `The small-budget limit $(1 - 1/(2m))^{m-1/2}$`, distinguishing it clearly from the Pinsker ratio $\sqrt{2}(1 - 1/(2m))^{m-1/2}$).
  - Clarified `inverse likelihood ratio $W = \mathrm{d}Q/\mathrm{d}P$` in Section 4.5 to flag the orientation relative to Section 3.
  - Defined the within-cell divergence $F$ in Section 5 before referencing $O(F/h^2)$ and $O(F\sqrt{\rho})$, and removed unused $s_0 = -m\log(1-b)$ from Section 5 (retained in Appendix F.5 where $K_0$ uses it).
  - Clarified $m \to \infty$ in the abstract's small-budget Pinsker ratio statement and specified "120 random starts in total" in Section 6 (matching `code/python/curves.py`).
- **Numerical cross-check:** Confirmed every number reported in `main.typ` (`4.4e-16`, `2e-4`, `T_1(2)=0.86515`, `V(2)=0.86483`, `5.1e-5`/`5.2e-5`/`1.6e-4` at `m=4000`, `0.090 < 0.1` for $|\text{diff}|/\rho^3$, `4.1e-15` over 120 starts in 7 cells, `10,925` leaves, `5,589` tests, `684` pools / `340` count laws) directly against `code/python/curves.py`, `results/curves_log.txt`, and `results/checks/*.txt`.
- **Citations (`manuscript/references.bib`):**
  - All 29 BibTeX keys are cited (`0` unused keys, `0` undefined `@` references).
  - Spot-checked upgraded entries against primary records: `kontorovich2025tensorization` (*Electron. Commun. Probab.* 30, paper no. 32, pp. 1–10, 2025, DOI `10.1214/25-ECP680`), `yao2018evaluating` (ICML 2018, PMLR vol. 80, pp. 5581–5590), and `dhaka2021challenges` (NeurIPS 2021, vol. 34, pp. 7787–7798). All three match primary records.
- **Build & exact checkers:**
  - `make verify`: all 5 exact checkers (`protect`, `product_review`, `crossing`, `crossing_joint`, `product_cover`) exited `0`.
  - `make pdf` and `make html`, plus direct Typst Python compilation for both PDF and HTML5 (`root='.'`): passed with zero errors and zero warnings.

---

## 3. Visual Inspection & Prose Pass

- **PDF & figures inspection:** Rendered and visually inspected both figures (`results/fig_extremal_curve.pdf`, `results/fig_batch_size.pdf`) and all 24 pages of `manuscript/main.pdf`. Both figures are sharp with clean legends, readable tick labels, and no text collisions.
- **Typographic fixes caught visually:**
  - Prevented inline math `$c -> 0$` from breaking across lines/pages (`#box[$c -> 0$]`) in Sections 5 and 6 (previously broke across pp. 7–8); after edits, Theorem 4 also sits intact at the top of p. 7 without splitting across pp. 6–7.
  - Replaced `$Q$-probability` in Appendix E.3 with `probability $O_I(1/m)$ under $Q$` to eliminate a broken `Q\n-probability` line wrap on p. 19.
  - Attached manual QED squares with non-breaking space (`~$square$`) in `appendix.typ` to eliminate an orphan `□` on its own line on p. 12.
- **Prose (`humanizer` + `orwell-writing`):** Tightened the abstract, intro, split transitions, Section 5 limitations, Section 6 opening, and Section 7 scope paragraph to cut filler (`recent`, `namely`, `throughout`), replace passive constructions (`is governed by`, `Both figures are computed...`), and sharpen technical precision while preserving all claims, caveats, and mathematical voice.
