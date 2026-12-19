# Draft report: Paper 20

**Draft:** "What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration".
**Target venue:** JRSS-B or JASA T&M, with JMLR as the fallback.
**Status:** working preprint, December 2026. `manuscript/main.pdf` has 22 pages and compiles with zero errors and zero warnings.

No proof in this draft has been refereed. An agent check is not peer review.

## 1. Structure

| Section | Content | Main results |
|---|---|---|
| 1 Introduction | The workflow question: SBC passed, so what do we know? Five contributions. | |
| 2 Setting and related work | Notation as in Fazio et al. (primed priors): $\theta_0$, $S$, $J$, $p_a$. Credits: Yao & Domke, Melot, Modrák, Säilynoja, C2ST, BDMC, pick-freeze, Paper 18. | |
| 3 Bounded scores from one truth | Bag, truth index, upper and lower scores, known normalizer, two-item score, bounded bets. | Prop 1, Def 1, Thm 1, Rem 1, Prop 2, Lem 1 |
| 4 What simulated datasets can certify | Access model, hidden tables, testing boundary, the 1/8 floor, scope paragraph (Bahadur–Savage). | Def 2, Thm 2, Cor 1, Fig 1 |
| 5 Rates at a fixed dataset | Moment class, the optimal order $S^{-(r-1)/r}$ for nonnegative honest scores, signed scores (provisional), finite LP contest. | Thm 3, Rem 2, Fig 2, Tab 1 |
| 6 Black-box samplers | Paired branches from the truth, loss of the returned empirical CDF, rank lower score. | Thm 4, Props 3–4 |
| 7 Retrospective evidence | M15 rerun (evaluable densities, covariance sign flip) and the Cascade archive replay (30,720 runs). | Tab 2, Fig 3 |
| 8 Discussion | Practical advice, limits, status of the proofs (Tab 3), reproducibility. | |
| Appendices A–E | Full proofs for Sections 3, 4, 5 and 6, and the LP contest. | |

## 2. Dependencies of each result

- **Prop 1 (truth index).** Bayes' rule on the shuffled bag. Needs only $P \ll Q$.
- **Thm 1 (bracket).**
  - Part 1 (ordering, $U \le 1$) is combinatorial.
  - Parts 2–3 use Prop 1, Jensen and exchangeability.
  - Part 4 uses $(w-x)_+ \le (w-1)_+ + (1-x)_+$ and the $L^1$ law of large numbers.
- **Remark 1.** A change of measure.
- **Prop 2.**
  - The lower bound is Thm 1 at $S=1$.
  - The upper bound uses $\min(w,w') \ge \min(1,w)\min(1,w')$.
  - Sharpness of the interval is cited from Melot (2024), Prop 4.2, and not reproved.
- **Lemma 1.** Ville's inequality.
- **Thm 2 (hidden tables).** Closed forms for $D_A$ and $D_B$. The transcript bound uses three steps:
  - (a) A reduction from point queries to forward-image queries.
  - (b) Each request reveals at most one new special value.
  - (c) The collision hazard $j(s-1)/(H-j)$, plus uniformity of a new image given no collision, by exchangeability.
  - Then a coupling and a union bound.
- **Cor 1.**
  - Part 1: Thm 2 and the definition of TV, then the step from averaged to fixed maps.
  - Part 2: Prop 2 and Hoeffding.
  - Part 3: Le Cam's two-point bound, plus Prop 2 for the matching estimator.
- **Thm 3.**
  - Upper bound: Thm 1 part 4, Lyapunov, and von Bahr–Esseen with constant 2.
  - Lower bound: the hard family, a tilting identity, a birthday coupling that gives iid bits as $M \to \infty$, a polynomial with nonnegative coefficients, the five-node moment certificate, and membership of the instances in the moment class.
- **Thm 4.** Conditional independence plus the frozen-truth condition (12). The Markov-kernel sufficient condition uses invariance.
- **Prop 3.**
  - Part 1 is a telescoping cube identity; it needs a continuous $F$.
  - Part 2 is Thm 4 at each threshold, plus convexity and Cauchy–Schwarz for $|S_\times| \le 1/3$.
- **Prop 4.** Prop 3 part 1, $H_i^2 = H_i$, and the two sums $N^{-1}\sum a_i(1-a_i)$ and $N^{-1}\sum(1/2-a_i)^2$.
- **LP contest (Tab 1).** Sufficiency of the count statistic (a written argument), then an LP with an exact rational dual certificate.

## 3. Unverified or weak proof steps

1. **The boundary case $b = 2a - a^2$ of Cor 1 is not proved.** The paper says so. Our construction gives $D_B$ slightly below $b$.
2. **Signed scores (Remark 2) are provisional.** The written argument for $S^{-(r-1)/r}(\log S)^{-1/r}$, and for the $r>2$ claims, was not checked. The paper does not claim them.
3. **LP sufficiency.** The claim that the count $b$ is sufficient (Appendix E) is a written argument. The checker verifies the law of $b$, not the sufficiency.
4. **Thm 2, step (a).** "Replace each point query by a forward-image query." This is a data-processing argument for adaptive procedures. It is standard but written briefly. A referee may want it made formal: simulate the point-query procedure from forward-image answers.
5. **Thm 2, simplification from the bundle.** The bundle used $K$ independent blocks. The draft uses a single block. I believe the blocks are unnecessary for the stated result, because the bound only needs $H \gg sT^2$. This should be re-checked against the bundle's reasons for $K$ blocks; they may have been needed for a version with point queries charged separately.
6. **Cor 1 part 1, from averaged to fixed maps.** For a given test, the error sum averaged over random maps is at least $1-\epsilon$, and $D_A$, $D_B$ do not depend on the map, so some pair of fixed maps gives error at least $1-\epsilon$. The fixed maps depend on the test. The statement was reworded to say "for every test there exist models" in that order. A referee may prefer the Bayesian form with the random map as part of the model.
7. **Thm 3, tilting step.** The claim that the conditional expectation $\tau(b)$ of the score given the first $m$ urn draws does not depend on $p$ needs care when the procedure revisits cells or evaluates the zero region adaptively. The argument is written, not formalized. The finite-$S$ certificate values were checked numerically on the same family (`curves.py`, `check_exact.py`), but only for that family.
8. **Thm 3, the limit constant.** Verified in exact arithmetic with Taylor bounds (`check_exact.py`). The finite-$S$ bound includes the $\kappa(y)$ factors and was checked at $S = 64, \dots, 4096$.
9. **Every written proof was checked by me while drafting.** Nobody else has checked them. Nothing is formalized in Lean. The only Lean artifact cited is an AI-generated formalization of Ville's inequality, used as a supporting check only.

## 4. What was re-derived and what comes from archive summaries

- **M15 (Sec 7.1).** We reran `audit.py` from the archive. The output is byte-identical to the archived `results.txt`. All numbers in Sec 7.1 come from that rerun (`results/archive_m15/results_rerun.txt`).
- **Cascade (Sec 7.2).** We did not rerun the sampler. `replay.py` recomputes every reported number from `trials.csv.gz`, after checking the SHA-256 and the totals. These numbers come from archive text, not from our own computation:
  - The engine version (0.5) and commit `fdd737d`.
  - The population definitions.
  - The statement that the 84-test menu was fixed before the panel was summarized.
  - The break-even values 5,423 and 4,358. These are cited only to explain why they differ from our 5,422 and 4,357.

## 5. Open decisions for Max

1. **Venue.** JRSS-B, JASA T&M or JMLR. The draft is written for a statistics journal. For JMLR, Section 6 and the replay could move up and the minimax material could shrink.
2. **Author order and citation of the primed-priors paper.** The draft cites it as Fazio et al. (2024), `fazio2024primed`. Check the author order and whether to call it "our earlier work".
3. **Keep M15 (Sec 7.1)?** It is small, synthetic and exploratory, but it is the only evaluable-density evidence. It also shows the shared-implementation failure (clears after 92 datasets).
4. **IMH rates.** The draft drops the ratio-oracle $n^{1-r}$ and $n^{2-2r}$ rates from the bundle. If they are restored, cite Andrieu, Lee, Power & Wang (2022) only via their Remark 29.
5. **No-evaluator floor.** Sec 6 states that $S_1 - 1/8$ has error close to $1/8$, and says we expect a matching lower bound but have not proved one. Decide whether to prove it or cut the sentence.
6. **Single block or $K$ blocks in Thm 2.** See item 5 of Section 3.
7. **Cascade citation.** No published reference exists. The text names "the Cascade engine of the numenomics library (version 0.5)" without a bibliography entry. A software citation or a Zenodo DOI would help.
8. **The 12 post-hoc lower tests.** They are labelled retrospective. Alternatively, drop the rank-lower decisions from the table and report only the archived 84-test menu.

## 6. Weaknesses a referee will attack

- **"The lower bounds use unstructured models whose size grows with the budget."** True. The paper says so and compares this with Bahadur–Savage and Donoho. A referee may still say the 1/8 floor is irrelevant for smooth models. The answer, that it rules out generic audits, is a positioning argument, not a theorem. A structured lower bound, or an upper bound for smooth families, would strengthen the paper.
- **"Overlap with Yao & Domke (2023) and Melot (2024)."** The bag experiment and the Gini–Hoover interval are credited. The new parts are the bounded TV bracket, the matching oracle lower bound, the rate lower bound, the paired audit and the rank lower score. A referee may consider the bracket a small step beyond Yao & Domke's Example 4. The rate theorem and Thm 2 carry the paper.
- **"The paired identity is a corollary of pick-freeze and of Paper 18."** It is close. The draft says so. The new parts are the application with a frozen truth and invariant kernels, the no-mixing argument, and the CDF-loss version with $|S_\times| \le 1/3$.
- **"The replay is retrospective."** The lower tests and $\eta$ were chosen after seeing the results. The paper says this in Sec 7.2 and Sec 8. A prospective study with a pre-registered menu would remove the objection.
- **"The audit abstains where it matters."** It abstains on the funnel at all caps, although the losses were tiny. This is the main practical cost, and the paper states it.
- **"The amortization argument is weak."** Calibration pays off only after about 4,400–5,400 datasets. If the failed populations are charged, there is no saving at these volumes. The paper says this.
- **"Population averages, not the dataset at hand."** This is stated throughout. Posterior SBC and primed priors are named as the way to move the reference distribution.
- **"The bias rate is the wrong criterion."** A referee may want total-budget minimax risk (datasets × draws). The paper names this as the next step. The LP contest shows the bias–variance trade-off.
- **"Cascade is unpublished software."** See open decision 7.
- **"Assumption (12) is fragile."** Any leak of the truth into the production run, such as shared seeds or initialization at the simulated truth, breaks the audit. The counterexample is in the paper. The workflow advice could say this more explicitly.

## 7. Files

- `manuscript/main.typ`, `manuscript/main.pdf`, `manuscript/references.bib` (55 entries, all from the verified `literature/references.bib`; Aaronson is not cited).
- `code/README.md`, `code/check_exact.py`, `code/lp_contest/{tables,check,solve}.py`, `code/lp_contest/certificate.json`, `code/replay.py`, `code/curves.py`, `code/R/make_figures.R`.
- `results/`: the reports, the CSVs, the three figure PDFs, and `archive_m15/results_rerun.txt`.
- `Makefile`: targets `all`, `pdf`, `check`, `replay`, `curves`, `analyze`, `witnesses`, `clean`. `make all witnesses` ran cleanly in 31 s. Regenerated outputs differ from the earlier copies only in removed timing lines.
