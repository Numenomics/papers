# Related work for paper 19: sharp Pinsker bounds for iid products and minimax selection of posterior batches

Source of the bibliography: `references.bib` in this folder. Issues #34, #35, #36 and #13, the two drafts (`product/main.typ`, `manuscript/main.typ`) and their bibliographies were read in full.

**How the descriptions were checked.** Each entry was tied to a primary record: an arXiv abstract page or the arXiv API, a Crossref DOI record, a PMLR page, or a publisher or catalogue record. Where I read the full text (PDF), the entry says so. Where I only had the title and metadata, the entry says "(title only)". Everything in the bib is an existing work with the stated authors and identifiers.

## Important: direction of the divergence

Paper 19 constrains $\mathrm{KL}(Q\|P)$, with $Q$ the proposal and $P$ the target. Several neighbouring results use the reverse direction:

- Chatterjee and Diaconis (`chatterjee2018sample`) bound the sample size by $\exp(D(\nu\|\mu))$, where $\nu$ is the target and $\mu$ the sampling law. In paper 19 notation that is $\mathrm{KL}(P\|Q)$.
- Block and Polyanskiy (`block2023sample`) constrain $D_f(\nu\|\mu)$, with $\nu$ the target and $\mu$ the proposal. Again this is the reverse of our constraint.

Any comparison sentence must state which direction each result uses. Issue #34 calls the constraint "reverse KL", which is correct for paper 19 but not for these two papers.

## Verification summary

- Distinct works cited in the two drafts and in issues #34, #35, #36 and #13: **20**. Every one exists and has the identifiers used (arXiv id, DOI, or PMLR page).
- Entries in the new bib: **56**. These are the 20 works above plus the additional candidates in the themes below.
- Metadata errors in the drafts' bibliographies: **11 entries** carry the arXiv id or year inside the title field (`race`, `jiang`, `lebedev`, `proxy`, `privacy`, `lip`, `mullhaupt`, `hu`, `tensor` in the product draft; `varopt`, `wang` in the manuscript, and the duplicated `race`, `jiang`, `lebedev` there). One title is malformed beyond that (`lebedev`). One author name is wrong (`sparsemax`). One year is wrong (`lip`).
- Citation support problems (the work exists but does not show what the draft says): **3 strong** (Lebedev Corollary 1.2 cited for a bound; the step from Lebedev's integer-$k$ theorem to exponent $2-z$; Parity Replay as a "closest comparison") and **3 partial** (Hu et al. Section 3 for a missing-cell formula; Guntuboyina et al. "finite support"; Wellner's maximal inequality). See the section "Citation problems found".

## (a) f-divergence inequalities and Pinsker-type bounds, including products

- **Fedotov, Harremoës, Topsøe (2003)**, `fedotov2003refinements`, IEEE TIT 49(6). Gives the sharp lower bound on KL in terms of total variation for two distributions, the unrestricted curve for one experiment (title and abstract summary). This is the $m=1$ case of Theorem 1 in paper 19, and the draft uses it that way. The product draft relies on it for the one-experiment reduction.
- **Guntuboyina, Saha, Schiebinger (2014)**, `guntuboyina2014sharp`, IEEE TIT 60(1). Sharp inequalities between $f$-divergences. Abstract: optimizing one $f$-divergence under finitely many $f$-divergence constraints reduces to small finite-dimensional problems. This supports "reduction to a finite problem" in the draft, but the abstract does not say "finite support", so the draft's phrasing needs softening (see problems).
- **Sason and Verdú (2016)**, `sason2016fdivergence`, IEEE TIT 62(11). Survey of $f$-divergence inequalities, including the hockey-stick family that the product draft's $H_\alpha$ uses. (title only)
- **Berend, Harremoës, Kontorovich (2014)**, `berend2014minimum`, IEEE TIT 60(6). Minimum KL on the complement of a total-variation ball. Abstract: a "reverse Pinsker" bound $D^*(P,\varepsilon) \le C\varepsilon^2 + O(\varepsilon^3)$. Relevant as the reverse-direction counterpart of Pinsker, and it uses the same binary extremal idea. Not cited in the drafts; recommended.
- **Kontorovich (2024)**, `kontorovich2024tensorization`, arXiv:2409.10368. Abstract: for products, TV is bounded between $\|\delta\|_2$ and $\|\delta\|_1$ of the marginal TV sequence $\delta$, and the gap is $\sqrt n$ in the worst case. The product draft cites it for "bounds on product variation from marginal variation". That is consistent with the abstract. It is the nearest result to a product Pinsker bound, and it does not give a sharp joint-range statement.
- **Kontorovich (2026)**, `kontorovich2026homogenization`, arXiv:2604.03882. Abstract: TV of a product is at least a universal constant times the TV of the averaged marginal product. This is a product-to-homogenized comparison. The lab's interpolation review cites it. It belongs next to `kontorovich2024tensorization`.
- **Avital, Kontorovich, Vershynin, Zou (2026)**, `avital2026analytic`, arXiv:2609.21049. Abstract: TV between finite products of arbitrary measures is characterized up to universal constants by one scalar equation (via a theorem of Latała). The product draft cites it for "constant-factor characterizations of general products". This is accurate and supports a remark that the scalar optimum in Theorem 1 is an exact, not up-to-constants, statement.
- **Mullhaupt and Peng (2025)**, `mullhaupt2025neyman`, arXiv:2505.08899. Lower bound on the Neyman–Pearson region from any $f$-divergence, sharp via hockey-stick divergences; improves Pinsker in the KL case (abstract). PDF Remark 1 (Tensorization) gives the factorization the draft uses. Relevant to the scaled hockey-stick claim in Theorem 2.
- **Pandey, Maleki, Kulkarni (2025)**, `pandey2025privacy`, arXiv:2512.00734. Infinitely divisible privacy trade-offs and Le Cam limit experiments. PDF Corollary 9 ("Poisson limits") treats a Bernoulli model converging to a Poisson limit. This is the closest published result to our Poisson extremal experiment, and the product draft's comparison with it is supported. Relevant to the claim that a Poisson experiment with one jump size is the limit, not new.
- **Li and Prokhorov (2024; latest arXiv version 2025)**, `li2024semiparametric`, arXiv:2404.02400. Sharp tail and expected-loss bounds for sums of independent variables with known first two moments. PDF Theorem 1 (extreme distributions reduce to two-point laws) and Proposition 3 are present, and the product draft cites them for the two-point reduction and the centered constant. The first arXiv version is from 3 April 2024.

## (b) Poisson and binomial approximation, Le Cam

- **Le Cam (1960)**, `lecam1960approximation`, Pacific J. Math. 10(4). The classic approximation theorem for Poisson-binomial laws in total variation. The entry is the root reference for the Poisson limit. (title only)
- **Ehm (1991)**, `ehm1991binomial`, Statist. Probab. Lett. 11(1). Binomial approximation to Poisson-binomial laws with explicit constants. (title only)
- **Roos (2001)**, `roos2001sharp`, Statist. Probab. Lett. 52(2). Sharp constants in the Poisson approximation. The sharp-constant literature here is the comparison for any claim that the Poisson limit in Theorem 1 is the sharp one. (title only)
- **Barbour, Holst, Janson (1992)**, `barbour1992poisson`, *Poisson Approximation*, Oxford Studies in Probability vol. 2 (ISBN 9780198522355). The standard monograph on Stein–Chen Poisson approximation. Cite as the general reference for Poisson approximation of sums. (title only)
- **Harremoës, Johnson, Kontoyiannis (2010)**, `harremoes2010thinning`, IEEE TIT 56(9). Thinning and entropy bounds for Poisson approximation. (title only)
- **Kontoyiannis, Harremoës, Johnson (2005)**, `kontoyiannis2005entropy`, IEEE TIT 51(2). Entropy and the law of small numbers. (title only)
- **Pandey, Maleki, Kulkarni (2025)** is in (a).

## (c) Importance resampling, sampling without replacement, priority sampling, VAROPT, amplification

- **Duffield, Lund, Thorup (2007)**, `duffield2007priority`, JACM 54(6) (arXiv cs/0509026). Priority sampling: keep the top $m$ of $w_i/U_i$. Abstract: unbiased subset-sum estimates with the threshold weight. The draft's priority comparison (Section 4) uses exactly this rule.
- **Cohen, Duffield, Kaplan, Lund, Thorup (2008)**, `cohen2008varopt`, arXiv:0803.0473. VAROPT: variance-optimal unbiased subset-sum sampling of fixed size (abstract). The manuscript's Section 4.1 uses the VAROPT inclusion probabilities as one of two competitors.
- **Efraimidis and Spirakis (2006)**, `efraimidis2006reservoir`, IPL 97(5). Weighted sampling without replacement with a reservoir, via keys $u_i^{1/w_i}$ or $-\log u_i/w_i$. Same family as priority. (title only)
- **Chao (1982)**, `chao1982general`, Biometrika 69(3). A general unequal-probability sampling plan without replacement. (title only)
- **Deville (1998)**, `deville1998splitting`, Biometrika 85(1). Unequal-probability sampling without replacement by a splitting method. Possibly the closest classical relative of the "one spare per group" split in the manuscript; the content was not read. (title only)
- **Gerber, Chopin, Whiteley (2019)**, `gerber2019negative`, Ann. Statist. 47(4). Negative association and ordering of resampling methods. Relevant because the manuscript's unconditional joint-TV question is a resampling question. Given names were not re-checked. (title only)
- **Douc, Cappé, Moulines (2005)**, `douc2005comparison`, arXiv cs/0507025. Comparison of resampling schemes in particle filtering. Also relevant to the resampling question. (title only)
- **Smith and Gelfand (1992)**, `smith1992sampling`, Amer. Statist. 46(2). Sampling–resampling (SIR) perspective. Thams et al. (PDF) attribute SIR to Rubin (1987) and Smith and Gelfand (1992), so this is the SIR reference for the resampling discussion. (title only)
- **Gordon, Salmond, Smith (1993)**, `gordon1993novel`, IEE Proc. F 140(2). Nonlinear, non-Gaussian Bayesian state estimation by resampling; the sequential SIR algorithm. (title only; only the first page of the article is confirmed, so no pages)
- **Thams, Saengkyongam, Pfister, Peters (2023)**, `thams2023testing`, JRSSB 85(3), arXiv:2105.10821. Testing under distributional shifts by resampling with weights, with and without replacement. PDF: the resample size must satisfy $m=o(\sqrt n)$ for the procedure to inherit the test's level. This supports issue #13's square-root regime and the draft's description of "distinct product-weight resampling".
- **Axelrod, Garg, Sharan, Valiant (2019)**, `axelrod2019sample`, arXiv:1904.12053. Sample amplification: produce more samples from the same distribution. (title only)
- **Axelrod, Garg, Han, Sharan, Valiant (2022)**, `axelrod2022statistical`, arXiv:2201.04315. Statistical complexity of sample amplification. (title only)
- **Li, Wei, Zhang (2026)**, `li2026parity`, arXiv:2612.00739. Parity Replay: survivorship bias in stored RLVR rollouts and the subsampling bias it causes. Not a result on posterior batches. Peripheral; see problems.

## (d) Importance-sampling sample-size theory

- **Chatterjee and Diaconis (2018)**, `chatterjee2018sample`, AAP 28(2), arXiv:1511.01437. A sample of size about $\exp(D(\nu\|\mu))$ is necessary and sufficient for accurate importance sampling. The PDF confirms the direction: $\mu$ is the sampling law. This is the reverse direction from paper 19 (see the direction section). It is the sharp sample-size statement against which an "exponential in KL" cost is measured.
- **Agapiou, Papaspiliopoulos, Sanz-Alonso, Stuart (2017)**, `agapiou2017importance`, Statist. Sci. 32(3), arXiv:1511.06196. Survey unifying importance-sampling cost through intrinsic-dimension-type quantities (abstract). Useful background for the claim that KL-type quantities govern cost; not a sharp result for our problem.
- **Vehtari, Simpson, Gelman, Yao, Gabry (2024)**, `vehtari2024pareto`, JMLR 25(72), arXiv:1507.02646. Pareto-smoothed importance sampling and the $\hat k$ diagnostic (abstract). The practical companion to the "tail of the log-weights" discussion in the manuscript. It gives a heuristic for unbounded ratios, not a guarantee.
- **Owen and Zhou (2000)**, `owen2000safe`, JASA 95(449). Safe and effective importance sampling. Given names not confirmed. (title only)

## (e) Variational inference with importance correction; reverse KL

- **Yao, Vehtari, Simpson, Gelman (2018)**, `yao2018evaluating`, arXiv:1802.02538. Evaluating variational inference. Likely relevant to checking a VI fit against an importance-corrected reference; the content was not read. (title only; venue not checked)
- **Dhaka, Catalina, Welandawe, Andersen, Huggins, Vehtari (2021)**, `dhaka2021challenges`, arXiv:2103.01085. Challenges and opportunities in high-dimensional VI. (title only; venue not checked)
- **Domke and Sheldon (2018)**, `domke2018importance`, arXiv:1808.09034. Importance weighting and variational inference. (title only; venue not checked)
- **Burda, Grosse, Salakhutdinov (2016)**, `burda2016importance`, arXiv:1509.00519. Importance weighted autoencoders, a generic importance-weighted objective. (title only; venue not checked)
- **Minka (2005)**, `minka2005divergence`, MSR-TR-2005-173. Divergence measures and message passing: the exclusive and inclusive KL differ in which way the approximation is penalized (abstract summary). This is the standard reference for "reverse KL is mode-seeking", which is the direction our bound must control. The lab's Gaussian-fitting notes cite it.

## (f) Exact and perfect sampling; Bernoulli factories

- **Propp and Wilson (1996)**, `propp1996exact`, RSA 9(1–2). Coupling from the past for exact sampling. The standard reference for exact sampling; the draft does not use it directly. (title only)
- **Keane and O'Brien (1994)**, `keane1994bernoulli`, ACM TOMACS 4(2). The Bernoulli factory: produce a coin with probability $f(p)$ from flips of a coin with unknown $p$. Initials not confirmed. (title only)
- **Nacu and Peres (2005)**, `nacu2005fast`, AAP 15(1A), arXiv math/0309222. Fast simulation of new coins from old. (title only)
- **Huber (2016)**, `huber2016nearly`, CPC 25(4), arXiv:1308.1562. Nearly optimal Bernoulli factories for linear functions; the search summary gives a lower bound on expected running time for any Bernoulli factory. (search summary; not read in full)
- **Glynn and Rhee (2014)**, `glynn2014exact`, J. Appl. Probab. 51A. Exact (unbiased) estimation for Markov-chain equilibrium expectations. Relevant to "exact versus approximate" in the manuscript's MCMC discussion. (title only)
- **Lee, Doucet, Łatuszyński (2014)**, `lee2014perfect`, arXiv:1407.5770. Perfect simulation by atomic regeneration with application to SMC. (title only)

## (g) Formal verification of probability results in Lean

- **de Moura and Ullrich (2021)**, `demoura2021lean4`, LNCS (Lean 4). Lean 4 system reference (Crossref DOI and title checked; conference name not checked).
- **The mathlib Community (2020)**, `mathlib2020`, CPP 2020. The Lean mathematical library, the source of the measure-theoretic and probability infrastructure the draft's Lean statements use.
- **Degenne (2025)**, `degenne2025markov`, arXiv:2510.04070. Markov kernels in Mathlib's probability library. The layer on which conditional independence and sub-Gaussian variables are built. (title only)
- **Sonoda, Kasaura, Mizuno, Tsukamoto, Onda (2025)**, `sonoda2025lean`, arXiv:2503.19605. Lean formalization of a Rademacher generalization bound. A probability-inequality formalization in Lean; useful precedent. (title only)
- **Lebedev (2026)**, `lebedev2026sum`, arXiv:2612.24469 (v1). The hypergraph extremal theorem that paper 19's Lemma 3 imports. Its abstract says the extremal formula is formalized in Lean. See the problems list for the citation issue.

Lean note: I could not confirm a Mathlib declaration for Pinsker's inequality or for the binary KL bound. A search found a personal blueprint and a master's thesis, not Mathlib. Do not name any Lean declaration as a Mathlib result without checking the current source.

## Approximate rejection and selection from one pool (core comparison)

- **Block and Polyanskiy (2023)**, `block2023sample`, COLT 2023, PMLR 195, pp. 228–273, arXiv:2302.04658. Approximate rejection sampling from $n$ samples with bounded $f$-divergence: optimal TV is of order $D/f'(n)$ (PMLR abstract). PDF Proposition 4 (linear $f$) and Theorem 5 (superlinear $f$) are lower bounds. This is the single-output analogue of paper 19's selection problem. Direction: reverse of ours (see direction section).
- **Shin, Pang, Jun (2026)**, `shin2026uniform`, arXiv:2609.34639. Uniform race: a parameter-free approximate rejection sampler that matches the best Block–Polyanskiy threshold without knowing it (abstract). Single output only. Relevant as the closest single-output competitor to the paper 19 rule.
- **Jiang, Austern, Dobriban, Klusowski (2026)**, `jiang2026attribute`, arXiv:2609.31607. Black-box attribute alignment by output post-processing: the draft cites Theorem 17 for a count-conditional criterion, and that theorem is present in the PDF. This is the closest result to our "joint law of $m$ outputs" question.
- **Hu, Zheng, Viswanathan, Chen, Rossi, Wu, Manocha, Huang (2025)**, `hu2025multidraft`, arXiv:2502.18779. Multi-draft speculative decoding: the optimal acceptance rate as an optimal-transport and subset-selection problem (abstract, PDF Section 3). The draft cites it for a missing-cell formula. See problems.
- **Martins and Fernandez Astudillo (2016)**, `martins2016sparsemax`, ICML 2016, PMLR 48, arXiv:1602.02068. Sparsemax, the Euclidean projection onto the simplex, used by the manuscript's projection rule. The projection facts are classical; this paper supplies the sparse-projection reference.
- **Wang and Carreira-Perpiñán (2013)**, `wang2013projection`, arXiv:1309.1541. Efficient algorithm for the Euclidean projection onto the probability simplex, the threshold algorithm the manuscript's rule (Section 2) uses (abstract).

## Citation problems found

### A. Metadata errors in the drafts' bibliographies

1. **Title fields with identifiers in them** (both bibs). `race`, `jiang`, `lebedev`, `proxy`, `privacy`, `lip`, `mullhaupt`, `hu`, `tensor` (product), and `varopt`, `wang` (manuscript) carry "(year, arXiv:…)" inside `title`. BibTeX styles print this as part of the title. Fix: move the identifier to `eprint` or `note`. The new bib does this for all of them.
2. **`lebedev`** has "(15 December 2026, arXiv:2612.24469v1)" inside `title`. The arXiv title is "Maximizing the sum of squared degrees in every fixed rank". The new entry uses the title and the version in `note`.
3. **`lip`** gives year 2025. The arXiv record starts on 3 April 2024; the latest version is the one the draft cites. The PDF running title ("Tail Probability and Expected Loss Revisited") differs from the arXiv abstract title ("Improved Semi-Parametric Bounds …"). Cite the arXiv id with a version and use one title.
4. **`sparsemax`** (manuscript) has the second author as "Astudillo, Ramón". The name is "Fernandez Astudillo, Ramón". The new entry is corrected.
5. **`fedotov`**, **`guntuboyina`**, **`sason`**, **`thams`**, **`priority`**, **`wellner`**, **`wang`** have correct DOIs or arXiv ids. Only `priority` lacks pages in the draft; the new entry adds article 32.

### B. Citations that do not support the sentence they are attached to

1. **Lebedev, Corollary 1.2** (product draft, Section 4, "Theorem 1.1 and the proof of Corollary 1.2"). Corollary 1.2 counts the edge numbers for which a given word has the strictly largest score; it is not a bound on the sum of squared degrees. Cite Theorem 1.1 only, or state the bound as a consequence of Theorem 1.1 that the draft proves.
2. **Lebedev, Theorem 1.1 as used for non-integer exponent** (product draft, Section 4). Theorem 1.1 is stated for each integer $k$ and $n\ge n_0(k)$, with the sum of squared degrees for $k$-uniform hypergraphs. The draft applies it with exponent $2-z$, $z=1/m$, which is not an integer, and writes the result as $\max(v^{2-z},\dots)$. Lebedev does not state this form. The draft needs to show the step that turns the integer-$k$ statement into this formula, or flag the step as its own argument.
3. **Hu et al., Section 3** (product draft, Section 12: "Hu et al. @hu, Section 3, give the missing-cell obstruction as an exact optimal coupling formula for one token"). Section 3 is titled "Optimal acceptance rate as subset selection problem" and works through an optimal-transport dual. The missing-cell interpretation and the "exact formula" are not stated in that form. Soften to "the optimal acceptance rate as a subset-selection problem".
4. **Parity Replay as a "closest comparison"** (issue #34). The paper is about survivorship bias in stored reinforcement-learning rollouts. It is not a comparison for posterior batch selection. Drop it from "closest comparisons" or cite it once as an example of subsampling bias.
5. **Guntuboyina et al., "reduction to finite support"** (product draft, Section 2). The abstract reduces finitely many $f$-divergence constraints to small finite-dimensional problems. It does not say "finite support" and it does not cover general divergence constraints. Replace with the abstract's wording.
6. **Wellner (1978), "empirical-ratio martingale argument"** (manuscript, Section 7). The record confirms that the paper studies the ratio $\Gamma_n(t)/t$ of the empirical to the true distribution function, which is the right object. I could not confirm that it contains the maximal inequality the draft attributes to it. Mark as "uses the ratio process; the inequality is the draft's own" until checked.

### C. Divergence direction (not an error, but easy to misstate)

- Block and Polyanskiy and Chatterjee–Diaconis constrain or measure $\mathrm{KL}(\text{target}\|\text{proposal})$. Paper 19 uses $\mathrm{KL}(\text{proposal}\|\text{target})$. Issue #34 says "reverse KL"; say which direction each cited result uses.

### D. Claims I could not confirm

- The Lean "Pinsker" declaration in Mathlib (see the Lean note).
- Fedotov et al.: the abstract was obtained from a secondary summary, not the IEEE page (blocked). The content (sharp KL at fixed TV) is confirmed by the secondary summary and is consistent with the draft's use.

### E. Outside paper 19 (for the owner of `review/15`)

- `review/15/README.md` cites "Holzmüller and Bach, JMLR 2025, §2.2, Lemma 10, Theorems 11–12 and Proposition 13" (JMLR 24-1494) for a capped rejection mixture. A search returned that JMLR entry under the title "Convergence rates for non-log-concave sampling and log-partition estimation", which does not match the claim. Not verified; not used here.

## Leads not verified (not in the bib)

- Rubin (1987), *Multiple Imputation* (SIR origin). Not checked; Smith–Gelfand is used instead.
- Feldman, Kale, Majid, Talwar (2026), "Data-dependent probability estimation via sample amplification", arXiv:2611.28399. Title and authors confirmed only. Could be relevant to (c); needs an abstract read before citing.
- Holtz, Nazarov, Peres (2010), "New coins from old, smoothly". DOI 10.1007/s00365-010-9108-5 confirmed by Crossref. Not read; possibly relevant to (f).
- Mossel and Peres (2005), "New coins from old: computing with unknown bias", Combinatorica 25(6), DOI 10.1007/s00493-005-0043-1 confirmed by Crossref. Not read; possibly relevant to (f).
- Dai, Hu, Zhang, Liang (2022), "Bernoulli factory: the 2p-coin problem", SSRN 4234213. Metadata only; not checked.

## Key concordance (old draft keys to bib keys)

| Old key (drafts/issues) | New key in references.bib |
|---|---|
| `block` | `block2023sample` |
| `race` | `shin2026uniform` |
| `jiang` | `jiang2026attribute` |
| `lebedev` | `lebedev2026sum` |
| `fedotov` | `fedotov2003refinements` |
| `guntuboyina` | `guntuboyina2014sharp` |
| `tensor` (and issue #35's Kontorovich) | `kontorovich2024tensorization` |
| `proxy` | `avital2026analytic` |
| `privacy` (and issue #35's Pandey et al.) | `pandey2025privacy` |
| `lip` | `li2024semiparametric` |
| `hu` | `hu2025multidraft` |
| `sason` | `sason2016fdivergence` |
| `mullhaupt` | `mullhaupt2025neyman` |
| `varopt` | `cohen2008varopt` |
| `thams` (and issue #34's Thams et al.) | `thams2023testing` |
| `priority` (and issue #13's Duffield et al.) | `duffield2007priority` |
| `wellner` | `wellner1978limit` |
| `wang` | `wang2013projection` |
| `sparsemax` | `martins2016sparsemax` |
| (issue #34 Parity Replay) | `li2026parity` |

Recommended additions to paper 19 (highest value first): `berend2014minimum`, `kontorovich2026homogenization`, `chatterjee2018sample` (with the direction note), `agapiou2017importance`, `vehtari2024pareto`, `smith1992sampling`, `gordon1993novel`, `efraimidis2006reservoir`, `chao1982general`, `gerber2019negative`, `douc2005comparison`, `axelrod2019sample`, `lecam1960approximation`, `ehm1991binomial`, `roos2001sharp`, `barbour1992poisson`, `minka2005divergence`, `yao2018evaluating`, `propp1996exact`, `glynn2014exact`, `demoura2021lean4`, `mathlib2020`, `degenne2025markov`.
