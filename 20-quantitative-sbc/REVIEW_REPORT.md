# Review Report: Paper 20

**Manuscript:** *What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration*  
**Directory:** `papers/20-quantitative-sbc/`  
**Compiled output:** `manuscript/main.pdf` (24 pages, 0 errors, 0 warnings)  
**Checks:** `make all witnesses` passes cleanly (exact rational checks, LP witness regeneration matching `certificate.json` byte-for-byte, Cascade replay, figure curves, R figure generation, and Typst compilation via `uv run --with typst`).

---

## (a) Major Mathematical & Statistical Findings and Fixes

1. **Theorem 2 (1 block vs. $K$ blocks) — verified 1 block suffices, and tightened the proof (Section 4 & Appendix B):**
   - **Audit verdict:** Comparing the draft's 1-block construction with the bundle's $K$-block construction (`review/23/README.md`, `methods/15/README.md`), **1 block genuinely suffices** for Theorem 2 and Corollary 1 under Definition 2's access model (which grants whole-function forward-image queries $y \mapsto p(y \mid \theta)$ and charges a unified budget $T$ across simulations and queries). In `methods/15`, $K$ blocks were originally needed to keep $m$ simulations in separate blocks for a linear-in-queries point-oracle bound; once the forward-image oracle is allowed, the collision bound becomes quadratic in $T$ anyway, and a $K$-block replacement construction for $b = 2a - a^2$ would actually be exposed by a single whole-function forward-image query (which reveals all $K$ blocks at once).
   - **Proof gaps fixed in Appendix B:**
     - Formalized Step (a) (point-query to forward-image reduction) explicitly by constructing the wrapper procedure $\mathcal{P}'$ that simulates $\mathcal{P}$ with identical internal randomness and invokes the data-processing inequality for TV distance.
     - Formalized Step (b) by proving by induction on step $t$ that the likelihood of any history $H_{t-1}$ given $\phi$ equals $\mathbf{1}\{\phi \text{ is consistent with } S_{t-1}\}$ times a $\phi$-free factor, so $\phi \mid H_{t-1}$ is strictly uniform over consistent maps on the no-collision event $E_{t-1}$ even under adaptive queries conditioned on common-value draws.
     - Fixed the $j > H/s$ edge case in Step (c): under Model B, $E_{t-1}$ has positive probability only for $j \le H/s$; stopping the step-by-step coupling at the first collision $\tau$ ensures $j \le \min(t - 1, H/s)$ whenever we evaluate the hazard $j(s - 1)/(H - j)$, and if $T > H/s$ the $t = H/s + 1$ summand already equals $1$, bounding TV trivially.
     - Simplified the $D_B$ derivation in Appendix B using $\delta_y = \sum_{\ell \in \phi^{-1}(y)} (P_y(\ell) - Q_y(\ell)) = s(d/z - d/H)$ directly.

2. **Corollary 1 quantifier order and boundary note (Section 4):**
   - Clarified Part 1's quantifier order explicitly: for every $\epsilon > 0$, there exists a pair of finite model families (with $D \le a$ and $D \ge b$, depending on $(a, b, T, \epsilon)$ but not on the test) on which the average type I plus average type II error of every $T$-request test is at least $1 - \epsilon$, and hence for every such test some pair of models in those families has error sum at least $1 - \epsilon$.
   - Explicitly quantified "for any $J \ge 1$" in Parts 2 and 3 (previously $J$ appeared unbound after "Fix $0 < a < 1$ and a budget $T$").
   - Clarified why the boundary $b = 2a - a^2$ remains open: our construction falls below $b$ by $O(1/s + s/H)$, and closing it requires a modification that stays indistinguishable under whole-function forward-image queries.

3. **Section 6 "no-evaluator $1/8$" claim — proved rigorously as Proposition 5 (Section 6.2 & Appendix D):**
   - The draft previously asserted without proof that $\bar{S}_1 - 1/8$ has worst-case error close to $1/8$ and "we expect a matching lower bound but have not proved one here."
   - Upgraded to **Proposition 5 (No-evaluator limit for empirical CDF loss)** with a complete elementary proof in Appendix D:
     - *Upper bound:* $\mathbb{E}[S_1 \mid y, O] - \mathcal{R} = N^{-1}\sum_i F(x_i)(1 - F(x_i)) \in [0, 1/4]$, $S_1 \in [1/12, 1/3]$ (range $1/4 \implies \mathrm{Var}(S_1) \le 1/64$), and $\mathcal{R} \in [0, 1/3]$, so clipping $\bar{S}_1 - 1/8$ to $[0, 1/3]$ gives $\mathbb{E}|\hat{R} - \mathbb{E}\mathcal{R}| \le 1/8 + 1/(8\sqrt{J})$ for every continuous $F$.
     - *Lower bound:* Comparing two continuous-prior models on $\mathrm{Unif}(0, 1)$ with $K$ blocks and constant single-point production output $x_1 = 1/2$ (independent fair bit, loss $1/12$, vs. half-indicator XOR a hidden per-block fair bit, loss $1/3$) gives transcript TV at most $J(J - 1)/(2K)$, yielding the Le Cam floor $(1/3 - 1/12)/2 = 1/8$ as $K \to \infty$.
   - Added an exact rational check of the $1/12$ vs. $1/3$ risk gap in `code/check_exact.py` and updated Table 3 (`@tab-status`).

4. **Appendix E LP contest sufficiency — fixed imprecise exchangeability claim with exact factorization proof (Section 5 & Appendix E):**
   - The draft's Appendix E stated that "the positions of the high labels among the $m$ revealed labels are then exchangeable given their number" and called sufficiency an unverified written argument. That wording was slightly inaccurate because the truth position $B_0$ is size-biased by weight $5$ relative to $B_1, \dots, B_{64}$ (so $B_0$ is not exchangeable with $B_1, \dots, B_{64}$).
   - Replaced with the exact 4-line factorial factorization for any bit string $(b_0, b_1, \dots, b_{64}) \in \{0, 1\}^{65}$ of sum $b$:
     $$\Pr(B_0 = b_0, \dots, B_{64} = b_{64} \mid k) = (1 + 4 b_0) \cdot \frac{J}{J + 4k} \cdot \frac{k!(J - k)!(J - m)!}{(k - b)!(J - k - m + b)! J!},$$
     showing $\Pr(B_0 = b_0, \dots, B_{64} = b_{64} \mid B = b, k) = (1 + 4 b_0) / \bigl[\binom{m}{b}(m + 4b)/m\bigr]$ is strictly independent of $k$. Together with the lazy-revelation law of $(U, \theta_0)$, $B$ is an exact sufficient statistic for $k$ across all randomized adaptive procedures. Also added the side condition $\sum_k (w_k)_+ > 0$ for the dual bound and updated Table 3.

5. **Proposition 1, Theorem 1, Theorem 3, Theorem 4, and Proposition 4 tightening (Sections 3, 5, 6 & Appendices A, C, D):**
   - **Proposition 1 (Appendix A):** Fixed a subtle bug in the proof: the draft placed approximate draws "in order" into the remaining slots after choosing the truth's index $I$, which would fix $\theta^{(1)}$ deterministically rather than uniformly among the other $S$ slots. Rewrote using a uniformly random permutation $\sigma$ of all $N$ points, and noted $\sum_j f(z_j) > 0$ a.s. since $P(f = 0) = 0$.
   - **Theorem 1 part 1 (Section 3 & Appendix A):** Clarified that $L_S$ is defined for $S \ge 2$ and displayed the two explicit strict inequalities proving $f(z_j) < \bar{f} < f(z_i)$ whenever $f(z_i) > t_{ij} \ge f(z_j)$.
   - **Proposition 2 (Appendix A):** Noted that concavity alone suffices for Jensen's inequality when averaging over datasets.
   - **Theorem 3 tilting step (Appendix C):** Made the tilting step fully rigorous via the lazy-revelation representation of $(U, \theta_0, b_1, \dots, b_M)$, establishing cleanly that $\tau(b) \in [0, B_T]$ does not depend on $p$ even under arbitrary adaptive revisits and zero-region probes.
   - **Theorem 4 & Proposition 4 (Section 6 & Appendix D):** Specified that the branch weights in Theorem 4 sum to one and are fixed given $(y, O)$; clarified in Section 6.2 that $\theta_0$ denotes the prespecified scalar coordinate and $R$ counts returned values strictly below $\theta_0$ (a.s. equal to standard SBC rank); strengthened Proposition 4's lower-bound domain from $\eta \in [0, 1]$ to all $\eta \ge 0$ (matching the proof).

---

## (b) Citations, Reproducibility, Numbers, Typographic & Figure Fixes

1. **Citation & priority audit:**
   - Verified all 55 entries in `manuscript/references.bib` and all in-text attributions against `literature/priority_audit.md` and `literature/related_work.md`. Melot (2024, Prop. 4.2), Modrák et al. (2025, Thm. 6), Yao & Domke (2023, Ex. 4 & Eq. 10), Paninski (2008), Canonne & Rubinfeld (2014), Posterior SBC (2026, arXiv:2502.03279), conditional importance sampling (`andrieu2010particle`, `andrieu2018uniform`, `calderhead2014general`), pick-freeze (`janon2014asymptotic`, `goda2017pickfreeze`), and Paper 18 (`scholz2026splitreference`) are all credited accurately; Aaronson (2002) is omitted as instructed.
   - **Fixed broken BibTeX title rendering:** In `manuscript/references.bib`, `vonbahr1965inequalities` had `$1 \leq r \leq 2$`, which Typst's Hayagriva parser rendered as `1l = rl = 2` on page 15. Changed to `$1$ ≤ $r$ ≤ $2$`, which renders cleanly as `1 ≤ r ≤ 2`.
   - Clarified in Section 2.2 that Posterior SBC simulates truths from the *fitted* posterior given the observed data.

2. **Numbers, factual accuracy & reproducibility:**
   - Verified every number in Tables 1–2 and Sections 5 and 7 against `results/check_exact.txt`, `results/lp_contest_check.txt`, `results/curves.txt`, `results/replay.txt`, and `results/archive_m15/results_rerun.txt`. All numerical values match script outputs.
   - **Fixed Section 7.2 audit-cost description:** Replaced the imprecise "Every audit charged 129 extra target evaluations per run per variant" (and the implication that i-SIR ran 64 transitions) with the exact archive accounting: global IMH and conditional importance resampling shared one pool of 129 calls per non-empty run (the truth plus 64 proposals per branch), coordinate IMH charged another 129, and the pooled resampling comparator inserted the truth once among 128 proposals.
   - Clarified in Section 7.1 that the broken-oracle clearance at 92 datasets is deterministic (not random across runs).
   - Specified $H = \frac{1}{2} S^{1/r}$ in the Figure 2 caption so the exact `curves.py` parameterization for both $r = 3/2$ and $r = 2$ is transparent.
   - Confirmed `Makefile` works cleanly with `uv run --with typst` fallback when system `typst` is absent, and `make all witnesses` exits with status 0 and reproduces `code/lp_contest/certificate.json` byte-for-byte.

3. **Typographic & figure fixes:**
   - **Fixed math typo in Section 2.1:** `$p_a(theta | y)$` was parsed by Typst as $p_{a(\theta \mid y)}$; fixed to `$p_a (theta | y)$`.
   - **Fixed equation-number collisions in Appendices B & C:** Split Equation (22) (formerly overflowing into `(22)`) and Equations (25)–(26) (formerly colliding with `(25)`) cleanly across two lines.
   - **Fixed orphan box splits:** Wrapped Theorem 2, Corollary 1, and Proposition 5 in `#block(breakable: false)[...]` so no theorem/proposition heading is orphaned at the bottom of a page.
   - **Figure polish (`code/R/make_figures.R`):** Inspected all three PDFs (`results/fig_region.pdf`, `results/fig_rates.pdf`, `results/fig_replay.pdf`) against Max's monograph figures and `scholz_theme.R`. Fixed Figure 2's legend to use a proper en-dash (`von Bahr–Esseen`), added horizontal legend spacing (`legend.spacing.x`), and set `byrow = TRUE` for balanced two-row alignment.

---

## (c) Prose & Voice Edits (Max's Style + Humanizer + Orwell)

Reviewed every prose section (Abstract, Sections 1–8) while preserving all mathematical meaning and scope:
- Removed staged run-ups (e.g., "We then derive limits that hold for every procedure" in the Abstract; "Can a cleverer procedure do better with the same kind of information? We show that the answer is no..." in Section 4; "The factor $N/S$ in $U_S$ matters." in Section 3; "One simulated truth per dataset supports quantitative error statements, within limits that we can now state." in Section 8).
- Merged staccato clusters of short sentences in the Introduction, Related Work, Section 3, Section 6, Section 7.1, and Discussion into direct, natural declarative prose matching Max's voice in `arXiv:2408.06504v2`.
- Replaced vague/cliché phrasing ("the latter type" in Section 2.2, "The bag scores are only as good as..." in Section 7.1, "None of this enters the argument" in Section 6.1) with concrete technical wording.
- Kept zero em-dash chains, zero decorative bold lists, and zero sales language throughout.

---

## (d) Remaining Open Questions / Decisions for Max Before Submission

1. **Target venue & structure:** Currently framed for a statistics journal (JRSS-B or JASA T&M). If targeting JMLR instead, Section 6 (black-box samplers) and Section 7 (Cascade replay) could move earlier and the minimax TV rate material could be tightened.
2. **Signed-score rates (Remark 2):** Remain explicitly marked provisional and unverified. Before submission, decide whether to keep Remark 2 + the exact finite LP contest as a compact illustration, or invest in a full line-by-line human verification of the universal-honesty signed construction from `review/23/README.md`.
3. **Boundary case $b = 2a - a^2$ of Corollary 1:** Left explicitly open under Definition 2's whole-function forward-image oracle. If closing exact equality matters for a referee, the access model would need per-block forward queries (as in `review/23/README.md`) or a different modification of the 1-block likelihood.
4. **Prospective Cascade validation & software citation:** Section 7.2's 12 rank-lower tests ($L_{1/6}$) are explicitly retrospective. A prospective replication with a pre-registered test menu on fresh calibration runs (plus a Zenodo DOI or formal software citation for Cascade / `numenomics` v0.5) would preempt the two easiest empirical referee objections.
5. **Primed-priors citation & self-reference (`fazio2024primed`):** Confirm whether to keep "our earlier work on SBC" (Fazio and Scholz are shared first authors on arXiv:2408.06504) and verify whether a journal version exists by submission time.
6. **Optional M15 section & IMH squared-error rates:** Confirm whether to keep the synthetic M15 evaluable-density study (Section 7.1) and whether to continue omitting the bundle's separate ratio-oracle $n^{1-r}$ / $n^{2-2r}$ squared-error rates.
