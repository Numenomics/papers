# Draft report: paper 19

Sharp Pinsker bounds for iid products and minimax selection of posterior batches.
Maximilian Scholz. Working preprint, December 2026. Target: Annals of Statistics
(alternative: IEEE Transactions on Information Theory).

This report covers the state of the draft on 19 December 2026. It lists what each
result depends on, which steps nobody has verified, and where a referee will
push.

## Files

| Path | Content |
| --- | --- |
| `manuscript/main.typ` | Main text (13 pages in the PDF) |
| `manuscript/appendix_part1.typ` | Appendices A to E: Lebedev input and Lemma 1, proof of Theorem 1, scalar crossing lemma, Proposition 1 and Theorem 2, Theorem 3 |
| `manuscript/appendix_part2.typ` | Appendices F to I: Theorem 4, Theorem 5 and Proposition 2, Theorem 6, Theorems 7 and 8 and Propositions 3 and 4 |
| `manuscript/macros.typ` | Notation macros |
| `manuscript/references.bib` | 45 entries, copied verbatim with their check comments from `literature/references.bib` |
| `manuscript/main.pdf` | Compiled PDF, 34 pages, zero errors and zero warnings |
| `code/README.md` | What each script does and how to run it |
| `code/python/curves.py` | Curves for Figures 1, 2 and 4 and floating-point consistency checks (modified, see below) |
| `code/python/selection.py` | New. Exact count-law errors of one-spare selectors (Figure 3) |
| `code/R/make_figures.R` | New. Four vector figures from the CSV files |
| `Makefile` | `pdf`, `analyze`, `verify`, `audit`, `clean` |
| `results/` | CSV files, logs, `fig_*.pdf`, checker transcripts |

Build: `make pdf` (falls back to the Python typst binding through `uv`),
`make analyze`, `make verify`. On this machine all three run cleanly.
`make verify` gives exit 0 for all seven checker runs.

## Structure of the paper

1. Introduction. The Bayesian-workflow motivation comes first: batches of draws for
   calibration checks and posterior predictive checks. The KL direction is fixed
   in the third paragraph: `Q` is the proposal, `P` the target, budget on
   `KL(Q || P)`.
2. Related work: Pinsker-type bounds and products; selection designs; importance
   sampling and the direction of the divergence. The last subsection contrasts
   our direction with Chatterjee and Diaconis and with Block and Polyanskiy,
   who use `KL(P || Q)`.
3. Setting: notation, Definition 1 (selector and joint risk), binary-rich classes.
4. Part I. Theorem 1 (exact curve, credited at `m = 1` to Fedotov, Harremoës and
   Topsøe), Proposition 1 (shape, strict decrease, small-budget constant),
   Lemma 1 (symmetric events), Theorem 2 (Poisson limit and `1/m` term),
   Theorem 3 (stability), proof outline.
5. Part II at fixed budget: Theorem 4 (exact minimax error through the near-tie
   band `rho^(1/4)`), expansion in the spare fraction, Remark 1.
6. Part II at vanishing budget: Algorithm 1 (projected deletion,
   `(t - l_i)_+`), Theorem 5 (`(m+1)(m+2)D/2`, `mD` under a range condition,
   several groups), Proposition 2 (separation from priority sampling, VAROPT,
   product-weight resampling; the power-adjusted VAROPT comparison),
   Theorem 6 (within `12mD` of the informed selector), Theorem 7 (order `mD`
   is sharp), Theorem 8 (transition), Proposition 3 (a weaker transition without
   Lebedev), Proposition 4 (priority sampling), Remark 2 (bounded ratios).
   Remark 2 is the only place for #13: it credits Uniform Race
   (arXiv:2609.34639) for `m = 1` and covers #31, #33 and #39 in one sentence.
7. Numerical illustrations: four figures, all computed without simulation.
8. Discussion: what a posterior application needs, scope, status of the
   proofs, open problems.
9. Reproducibility, then Appendices A to I, then references.

## What each result depends on

| Result | Depends on | Evidence |
| --- | --- | --- |
| Lemma 2 (degree profile) | Lebedev Theorem 1.1 | Lean (`DegreeLimit.lean`, `degreeControl`) for finite alphabets; written in Appendix A.2 |
| Lemma 1 (symmetric events) | Lemma 2 | Lean for finite alphabets (`AppliedOverlap.lean`, `projectionInequality`, `globalInequality`); the transfer to general spaces is written (A.3) |
| Theorem 1 | Lemma 1, Lemma 3, Lemma 4 | `m = 1`: classical. `m >= 2`: written (B.4 to B.9). Lemma 4: analytic tails plus exact interval cover (two independent checkers) |
| Proposition 1 | Theorem 1 | Written (Appendix D). Part 3 is new in this draft (see below) |
| Theorem 2 | Theorem 1 | Written (Appendix D); `1/m` coefficient checked numerically at `m = 4000` |
| Theorem 3 | Theorem 1, Lemma 1 | Written (Appendix E). Constants are existential |
| Theorem 4 | Theorems 1 and 3, Lemmas 5 and 6 | Written (Appendix F). Cutoff `rho_I` is existential. Finite audit of the rule in `checks/protect` |
| Theorem 5 | None of the above | One-spare finite-support case and range bound in Lean (`Deletion.lean`, `Projection.lean`); general and grouped versions written (G.1) |
| Proposition 2 | Theorem 5 | `m = 256` numbers in exact rationals and in Lean (`comparison256`); part 2 and part 3 written (G.2) |
| Theorem 6 | Theorem 5, Lemma 7 | Written (Appendix H). Rational constants (`47/5`, `29/3`, `< 12`) checked in `checks/constants` |
| Theorem 7 | None | Written (I.5); the CDF cuts checked in `checks/constants` |
| Theorem 8 | Theorem 6; Lemma 8, hence Lemma 1, for the upper bound | Lemma 8 in Lean for finite alphabets (`logResidualInequality`); the rest written (I.3) |
| Proposition 3 | Theorem 6 only | Written (I.3). Floating-point check of `F <= U <= sqrt(e/2) F` |
| Proposition 4 | Theorem 5 | Written (I.4); categorical version in Lean |

Lebedev's theorem therefore enters Theorems 1 to 4 and the sharp upper bound in
Theorem 8. Theorems 5 to 7 and Propositions 2 to 4 do not use it.

## Steps that nobody has verified

The `results/checks/` transcripts and Lean modules cover finite statements only.
I did not build the Lean modules (Lean is not installed here). I checked the
module and theorem names against the source files. The paper says both things
in its "Status of the proofs" subsection. The following are written arguments.
I transcribed them from the research drafts and checked them for internal
consistency. I did not verify them line by line, and the agent reviews in the
bundle are not peer review.

1. **Appendix A.3, transfer of Lemma 1 to general measurable spaces.** The
   labelling and `L^2` density argument is short, and a referee will want it
   spelled out.
2. **Appendix B.4 to B.8, the variational proof of Theorem 1 for `m >= 2`.** This
   is the heart of Part I. The weakest points are the existence argument (B.4;
   lower semicontinuity with singular mass), the atom and support variations
   (B.5), and the tilt along the arc in B.7, which needs the branch condition
   `p > 1/2`. Remark 3 shows that the branch condition cannot be dropped, and the
   exact checker confirms that example.
3. **Appendix C, reduction of Lemma 4 to two variables.** The interval cover
   (`1/128 <= y <= 16`) is exact and has two independent implementations, but
   the reduction to that scalar inequality and the two analytic tails are
   written.
4. **Proposition 1 part 3 and Theorem 2.** Part 3, the limit
   `T_m(c)/sqrt(c) -> (1 - 1/(2m))^(m - 1/2)`, is my own derivation during
   drafting. Nobody else has reviewed it. `curves.py` checks it for
   `m in {1, 2, 4, 16, 256, inf}`, with relative error `1.7e-4` at `c = 1e-6`
   and an error of order `sqrt(c)`. The identification with the extremal event
   of Lemma 1 (cell mass `1 - 1/(2m)`) is a short computation, also mine.
5. **Theorem 3 (stability).** Compactness argument with existential constants.
6. **Theorem 4 (Appendix F).** Lemma 6 (fixed-cell improvement) contains the
   delicate step: the comparison `Psi_Y(X + z d_B) >= c_1 chi(X - u_i)` and two
   tangent bounds whose errors must be `o(F)`. The band coupling in F.4 gives
   `O(F sqrt(rho))`, which is where the width `rho^(1/4)` comes from. The claim
   that a strict-maximum rule fails in a three-cell model comes from the issue
   notes. The `protect` checker does not construct such an example, so the
   paper now says that we have not verified one and leaves the question open.
7. **Theorem 6 (Appendix H).** Lemma 7 rests on a martingale in the cutoff and a
   Doob-type maximal inequality. The paper cites Wellner (1978) only for the
   ratio process and calls the inequality our own. The bib comment says that the
   record does not confirm the inequality. The product-telescoping step in H.4
   and the constants in H.5 are written; only their rational inequalities are
   checked.
8. **Appendix I.** The proportional-clipping limit `sqrt(13/12)` (I.1) uses a
   CLT argument with an `O_{L^1}(1/m)` remainder that is only sketched. The
   negative-threshold case in the proof of Theorem 8 and the reduction of
   continuous priority sampling to its categorical form (I.4) are written. The
   lower bound of Theorem 7 (I.5) is written. Its final margin is tight:
   `3/64 - 1/256 - 384 * 2^-15 = 1/32` exactly at `tau = 2^-15`.
9. **Proposition 3.** While drafting I found and fixed a gap: the transcribed
   proof restricted `eta <= 1`, which needs `b >= 1/2`. The fixed version takes
   the supremum over all `eta >= 0` and identifies it with the top eigenvalue.

## Changes from the source drafts and issues

- The squared-degree claim now rests on Lebedev Theorem 1.1. The exponent
  `2 - 1/m` comes from Lemma 2, whose proof follows `DegreeLimit.lean` (direct
  and reflected branches, clique bound, remainder `3k/n`). The paper does not
  cite Corollary 1.2.
- Parity Replay (`li2026parity`) is not cited.
- The KL direction is stated in the introduction, in Section 2.3, in the code
  headers and in the README. Part I is symmetric in the direction. The paper
  says so, and it explains why the selection problem is not.
- Hu et al. is cited only for "optimal acceptance rate as a subset-selection
  problem", matching their Section 3. The missing-region obstruction for one
  output is not attributed to them.
- Guntuboyina et al. is described with their abstract's wording.
- I removed the Bretagnolle–Huber curve from Figure 1 and did not cite
  Harremoës–Vajda, Gilardoni or Polyanskiy–Wu. None of them is in the verified
  bibliography, so I did not add them.
- The metadata follows `literature/references.bib` (titles without
  identifiers, Lebedev v1 in `note`, corrected sparsemax author).

## Citations

All 45 entries are copied from `literature/references.bib`, where each was
checked against arXiv, Crossref or a publisher page. None is marked
`% UNVERIFIED`. Two caveats carry over from the literature audit:

- Fedotov, Harremoës and Topsøe: the content (sharp KL at fixed TV) was
  confirmed from a secondary summary because the IEEE page was blocked.
  `curves.py` confirms that our `m = 1` curve matches their parametrization to
  `4.4e-16`.
- Wellner (1978): the bib comment says that the maximal inequality is not
  confirmed. The paper does not attribute it to him.
- Several venues are taken from arXiv records only (Domke and Sheldon has no
  venue; ICML 2018 for `burda`/`domke` was not checked). A copy-editor pass on
  the bib is needed before submission.

## Code changes

- `curves.py`. Three robustness fixes, all documented in comments:
  - Check (b) uses a relative tolerance of `1e-7` instead of `1e-9`, because of
    cancellation at `y = 0.01`, `m = 1000`.
  - `candidate()` is rewritten to avoid overflow at large `y`.
  - The strict-decrease check drops `c = 8`, where all ranks agree with the
    Poisson limit in double precision.

  It also has a new check (e') for Proposition 1 part 3. All checks pass.
- `selection.py` (new) computes exact output-count laws with 60-digit `mpmath`.
  For label-based selectors on a family whose laws agree within cells, the
  joint TV equals the TV of the count of high outputs, so the computation is
  exact. It reproduces the Proposition 2 numbers: projected `4.60e-8`, priority
  `1.2456e-5`, VAROPT `4.13e-7`, product-weight `1.07e-4` at `m = 256`. It also
  confirms the slopes: about 1 for projection, priority and power VAROPT, and
  about 1/2 for VAROPT and product weights.
- Figure provenance: Figure 1 and Figure 2 come from `curve_tv_vs_c.csv` and
  `curve_tv_vs_m.csv`, Figure 3 from `selection_exact.csv`, and Figure 4 from
  `transition.csv`. All are made by `make_figures.R` with
  `shared/R/scholz_theme.R`. One harmless ggplot warning about removed rows
  remains.

## Open decisions

1. **Split into two papers?** Part I (Theorems 1 to 3, Appendices A to E, about
   9 appendix pages) is a self-contained information-theory result. Part II
   uses Part I only through Theorem 4 and the sharp constant in Theorem 8.
   Theorems 5 to 7 and Propositions 2 to 4 stand alone. My recommendation is to
   split. Part I alone fits IEEE Trans. Inf. Theory or Bernoulli well. Part II
   is a methods paper, possibly with Theorem 4 as a corollary of Part I, and
   could go to Annals of Statistics or JRSS-B together with a real posterior
   example. As one paper it is 34 pages, 19 of them appendices, and the two
   halves have different audiences. The draft mentions the possible split in its
   scope subsection.
2. **The title** names both halves. If the paper is split, Part I could be
   called "The exact Pinsker curve for iid products".
3. **A posterior example.** The draft has worked budget examples (`m = 100`
   gives `epsilon <= 1.9e-6`) but no real model. An applied journal will want
   one. It should also show how rarely a fitted approximation meets such a
   budget.
4. **Effective constants.** `rho_I` in Theorem 4 and the constants in
   Theorem 3 are existential. Making them effective would strengthen Part II
   considerably.

## Where a referee will attack

1. **Dependence on an unrefereed v1 preprint.** Lebedev (arXiv:2612.24469, v1, 15
   December 2026) carries Theorems 1 to 4. The Lean replay of his development
   mitigates this, but a referee will want either an independent proof of
   Lemma 1 or a clear statement that Part I is conditional. Proposition 3 shows
   that the transition survives without it up to `sqrt(e/2)`. Part I has no
   such fallback.
2. **Length and verification burden of Appendix B.** The variational proof is
   long and uses many case distinctions. Its strongest support is the exact
   cover for Lemma 4. The surrounding analysis is written only.
3. **Practical relevance of the budgets.** Theorem 5 is useful only when
   `m^2 KL(Q || P)` is small. For `m = 100` this requires `KL < 2e-6`, far below
   what variational approximations reach. The draft states this in the scope
   subsection. A referee may still question the posterior framing.
4. **Unknown divergence.** The guarantees are stated for a known bound on
   `KL(Q || P)`, which is never observed. The rules do not need the bound, but
   certifying the error does. The draft says this, and it does not claim a
   diagnostic.
5. **Fresh pools and hard caps.** All guarantees average over fresh pools of
   exactly `m + k` proposals. Adaptive pool sizes, reused pools and MCMC
   proposals are outside the scope, and the draft says so.
6. **Existential constants** in Theorems 3 and 4 (see above).
7. **Novelty of the Poisson limit.** Poisson limits of product experiments are
   classical, and Pandey, Maleki and Kulkarni treat a Bernoulli model with a
   Poisson limit. Our claim is narrower: we identify the extremal limit at fixed
   divergence and its `1/m` correction. Expect a request to sharpen this
   comparison.
8. **Informed-selector benchmark.** Theorem 6 compares with a selector that
   knows both laws. Some referees will find this benchmark artificial. Theorem 7
   answers this in part by showing that the order `mD` cannot be improved
   without that knowledge.
9. **The three-cell strict-maximum claim** is now stated as open. A referee may
   ask whether the band is needed at all. We cannot answer that yet.
