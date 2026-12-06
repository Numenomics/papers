# Paper 09 referee report (Fable 5.2, final-round adversarial review)

**Manuscript:** "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies" (`manuscript/main.typ`, 323 lines)
**Standard applied:** JMLR / NeurIPS / JRSS-B
**Verdict: Major Revision**

## Summary of the assessment

The mathematics is sound. I checked every proof line by line and found no error that invalidates a theorem. The numbers in the manuscript agree with the CSV files, with two small exceptions listed below. I replayed all 38 one-dimensional Experiment 1 certificates (76 endpoints) with my own exact-rational checker, written without the paper's verifier, and recomputed the six 1D reference values with 40-digit quadrature. Everything matched.

The paper does not yet meet a top-venue bar for four reasons, none of them about correctness of the certificates:

1. No experiment shows a regime where the method beats the rigorous baseline it dismisses in the introduction (validated quadrature).
2. The MCMC comparison is unfair in its timing and selective in its prose.
3. The positioning against prior work contains one incorrect technical claim and omits the closest prior art, so the novelty of Theorems 1 and 5 is overstated.
4. "Unconditional" is claimed in places where the paper itself says the result is conditional, and the headline count of 113 is padded.

All four are fixable without new theory.

## What I ran

| Check | Result |
|---|---|
| Independent exact-rational replay of `certificates_exp1.npz`, all 1D rows (38 rows, both endpoints), own code, own Stein-image construction | 76/76 endpoints match the CSV to within one binary64 rounding step of my non-directed final conversion; all contain the reference |
| 40-digit `mpmath` quadrature for the six 1D references | Agree with CSV `truth` to 1e-16 |
| Every number quoted in prose and captions against `results/data/*.csv` and `summary.json` | Agree, except items m1 and m2 below |
| Closed forms in Experiment 6 (0.7; 0.49 + 1.44·3 = 4.81; 0.6·(−2) + 0.4·2.5 = −0.2) | Correct |
| Student-t pull-back under the rational map (α = ν − 1, W smooth on the closed cube) | Derived by hand; correct |

I did not rerun the benchmark or the test suite (the system Python has no NumPy or Clarabel; I used an isolated `uv` environment only for the replay). I did not replay 2D, sparse, TI, or Experiment 6 certificates, which are not archived.

---

## Major Issues

### M1. No experiment demonstrates an advantage over validated quadrature, and that baseline is absent

The introduction (l.30) sets aside interval and Taylor-model quadrature because of "exponential O(h^(−d)) box growth unless the integrand is additively separable". The experiments then never leave the regime where that baseline wins:

- Experiments 1, 2, 3, 5 and 6 are all d = 1 or d = 2. Rigorous interval quadrature encloses these integrals to about 1e-10 in milliseconds. The paper's best 1D result is width 3.1e-5; typical 2D results are 1e-2 to 1e-1; the "tight" unbounded Student-t result is width 0.11 on a mean of 0.70 (l.303).
- Experiment 4, the only d > 2 case, is a tridiagonal chain. The paper itself computes its reference by transfer-matrix quadrature (l.199). Adding a rigorous quadrature error bound to that same computation would give certified enclosures many orders tighter than the reported widths of 0.14 to 0.15.
- The paper's own non-polynomial pipeline has the box growth it criticises: `certify_sup_norm_error` subdivides K into `n_subdiv^dim` = 64^d boxes (`code/python/stein_sos.py:1430`).

A referee will ask: on which target does Stein-SOS produce a certified enclosure that validated quadrature, or truncation plus an analytic tail bound for Experiment 6, cannot produce more cheaply and more tightly?

**Action.** Add a validated-quadrature baseline column (width and time) to Tables 1, 3, 5 and 6, and a rigorous transfer-matrix baseline to Table 4. Add at least one target that is neither low-dimensional nor treewidth 1, for example a 2D-grid or loopy sparse model with d ≥ 6, where neither baseline applies. If no such result is available, restate the contribution as a certified-moment method whose value is the Z-free dual certificate and its replayability, and remove the framing that it outperforms existing rigorous methods.

### M2. The NUTS and SMC comparison is unfair in timing and selective in the prose

a. **Timing includes JIT compilation, several times.** `_run_blackjax_nuts` (`code/python/run_bench.py:216`) starts the clock before tracing, loops over chains in Python, and rebuilds `window_adaptation` and the `lax.scan` sampler for every chain, so each of the four chains compiles again. The reported 34.6 to 62.8 s for 9,200 draws of a one- or two-dimensional density is almost entirely compilation. The claim "> 690× faster" (l.235) measures JAX compile time, not sampling cost. The same applies to the SMC times. Report warm, vmapped wall time, or remove the speed ratios.

b. **Width ratio is not a like-for-like quantity.** "> 12× tighter" (l.235) compares a deterministic enclosure with a Monte Carlo interval whose width is set by an arbitrary draw count. State the draw count needed to match, or drop the ratio.

c. **The prose omits the case where a baseline wins.** On the 1D deep bimodal target, Adaptive SMC covers the reference with width 0.068 and error 0.016, while Stein-SOS returns [−0.7241, +0.7313], which is close to uninformative. Table 2 shows this row; the paragraph at l.235 never mentions it. On the 2D deep target, SMC misses by 0.032 with a tuned-by-hand 512-particle run, while Stein-SOS has width 1.53. The caption's "Stein-SOS achieves 100% containment" (l.232) is true but describes intervals that span nearly the whole domain. The abstract's "exposing multimodal trapping where NUTS fails" (l.11) overstates this: a wide interval does not detect trapping, it declines to answer.

d. **SMC interval uses z = 1.96 with n = 8 replicates** (`run_bench.py`, Experiment 2). The t₇ quantile is 2.365. The 2D miss survives the correction ([0.1346, 0.1815] still excludes 0.1257), but the interval should be computed properly.

e. **Baseline tuning.** SMC uses a fixed step size 0.15 and 5 leapfrog steps with no adaptation; NUTS uses 800 warm-up steps and no tempering. Say so in the text, and add one stronger multimodal baseline (parallel tempering, or SMC with more particles) so that the conclusion does not rest on a single configuration.

### M3. One incorrect positioning claim, and the closest prior art is missing

a. **l.32 is wrong as stated.** "Those formulations rely on second-order Fokker-Planck generators that double the polynomial degree." The Langevin generator applied to a monomial x^γ gives Δx^γ + ∇V·∇x^γ, of degree |γ| + d_V − 2. That is the first-order Stein operator applied to the gradient field ∇x^γ. It does not double the degree, and "cuts the degree overhead in half" does not follow. The paper's own identities have degree |β| + d_V + 1 (l.46), which is higher because of the boundary factor. Slater's condition is also not a consequence of using a first-order operator. Remove or correct these three claims.

b. **Stokes-constraint moment relaxations.** Moment-SDP hierarchies for measures with exponential densities on semi-algebraic sets, strengthened by linear constraints obtained from Stokes' theorem with vector fields that vanish on the boundary (g · x^β), already exist in Lasserre's work on volumes and Gaussian or exponential measures of semi-algebraic sets, and in Tacchi, Lasserre and Henrion's "Stokes, Gibbs and volume computation" line, including a correlatively sparse variant by Tacchi, Weisser, Lasserre and Henrion. The repository README itself describes the identities as "integration by parts (Stokes' theorem)". None of this is in `references.bib`. I am citing these from memory, so verify the exact references, but the overlap with Theorem 1(1), the SDP of eq. (primal), and Theorem 4 is direct and must be discussed.

c. **Bootstrap literature.** Combining Schwinger-Dyson (integration-by-parts) identities for exp(−V) integrals with moment-matrix positivity is the "bootstrap" method for matrix integrals and lattice models (Lin 2020; Kazakov and Zheng 2022; and follow-ups). It should be cited and distinguished.

d. **Theorem 5 is a known inequality.** If |V − V̂| ≤ δ, then the Hilbert projective distance between p and p̂ is at most 2δ, and the bound d_TV ≤ tanh(d_H / 4) gives exactly tanh(δ/2). This goes back to the Birkhoff-Hilbert contraction literature (see Atar and Zeitouni 1997 for the filtering use, and later sharp statements). The same shape, (e^ε − 1)/(e^ε + 1), is the standard total-variation bound in differential privacy. The proof at l.139–149 is correct, but "we prove the sharp transfer inequality" (l.36) should become "we use the classical bound", with a citation.

**Action.** Rewrite the second and third paragraphs of the introduction and the contribution list. What remains new after these citations is the uniqueness half of Theorem 1 as used for convergence, the exact-rational dual replay, the TI envelope for log Z, and the Jacobi-weighted compactification. State that plainly.

### M4. "Unconditional" is claimed where the paper itself states a condition

a. **l.195:** "gives unconditionally valid bounds on E_π[U_i] and E_π[U_i²]". W for every Experiment 6 target is non-polynomial, so δ_W comes from the interval kernels that widen NumPy's `exp`, `log`, `sin`, `arccos` by two ULPs on an unproved accuracy assumption (`stein_sos.py:1192–1250`; stated at l.131 and l.151). This sentence contradicts l.151.

b. **Proposition 1 (l.160–163):** "Then, unconditionally," covers eq. (ti-transfer) as well, whose δ_V carries the same assumption.

c. **Abstract (l.11):** "valid regardless of solver tolerances" is followed by "113 certified bounds" with no qualifier. By my count 33 of the 113 (18 in Experiment 3, 2 logistic rows in Experiment 5, 13 in Experiment 6) are conditional on the libm assumption. Round 3 of the previous review marked this as blocking; the manuscript now discloses the assumption in Section 2 but still makes the unqualified claim in the abstract, in Proposition 1, at l.195, and in the conclusion.

d. **Polynomial coefficients are binary64, not the printed decimals.** `_to_fraction` (`stein_sos.py:52`) converts float inputs with `Fraction(fval)`. The certificate for V(x) = −2x⁴ − 1.5x³ + 0.5x² + 1.2x is therefore an exact certificate for the polynomial whose linear coefficient is the binary64 number nearest 1.2. The same holds for 39.6, 0.8, 0.7, 0.6 and others. The effect is about 1e-16 and harmless numerically, but "unconditionally exact in rational arithmetic" (l.151) is a statement about a slightly different target from the one printed. Pass the coefficients as decimal `Fraction` objects, or state that targets are defined by their binary64 coefficients.

**Action.** Either replace the kernels with a validated library (MPFI or Arb through `python-flint` would do it) and rerun the 33 rows, or qualify every "unconditional" and split the headline count into "80 unconditional, 33 conditional on a stated libm accuracy bound".

### M5. The headline count and several result summaries are padded or selective

a. **"113 certified bounds" (l.11, l.199, l.319).** The count includes:
   - 4 Experiment 2 rows that re-solve Experiment 1 problems and return identical endpoints (moderate and deep 1D, both observables, r = 10);
   - 2 Experiment 4 "Dense" rows at d = 2 that are identical to the sparse rows, because a two-variable chain is one clique;
   - 2 rows at r = 2 with zero Stein equations that return [−1, 1] and [0, 1], bounds that hold for any measure on K;
   - 6 deep-bimodal E[x] rows of width 1.455 to 1.760 on a domain of width 2.
   
   Also, containment follows from Theorem 3, so "zero violations" tests the software and the references, not the method. The benchmark asserts containment before it writes each row (`run_bench.py:144`, `:601`), so a violation could never appear in a CSV. Report the count of distinct problems, and describe the check as a regression test.

b. **Experiment 6, mixture target.** Raising the surrogate degree from 10 to 14 halves δ_W (0.175 to 0.090) but widens both enclosures (E[X]: 0.728 to 0.809; E[U]: 4.80 to 6.19). Table 6 and l.303 show only the degree-10 rows. This contradicts limitation four ("raising the polynomial surrogate degree shrinks δ_V rapidly", l.315) as a route to tighter bounds, and it points to conditioning trouble in the monomial basis at degree-28 moments. Report it and explain it. The reported E[U] ∈ [−2.39, +2.42] for a mixture with modes at −2 and 2.5 says only that the mean lies between the modes.

c. **Experiment 5, adaptive grid.** On both targets where uniform and adaptive grids were run at the same M = 20, adaptive is worse (0.01136 against 0.01061; 0.0348 against 0.0318). Table 5 lists neither M = 20 row, and l.170 presents greedy bisection as "focusing refinement where discretization and node uncertainty are largest". Report the comparison or drop the adaptive scheme from the claims.

d. **Experiment 4, sparse against dense.** At d = 4, r = 3 the sparse width is 0.2196 and the dense width is 0.1464, a 50% loss. Table 4 shows no dense row beyond d = 2 and the text does not mention the loss. The dense d = 4, r = 4 problem (495 moments, 70 × 70 block) is easily solvable but was skipped (`run_bench.py:622` limits dense runs to d = 2, or d = 4 at r = 3). The cause is structural: for an interior variable only univariate test monomials give Stein images inside A_sparse (l.127), so most cross-clique identities are dropped. Widths stall near 0.15 for d ≥ 6. Report the dense rows that are tractable, and test overlapping cliques {i−1, i, i+1}, which keep the two-variable test functions at block size 35.

e. **"Scaling to d = 10" (l.11)** is a treewidth-1 chain with a concave-dominated potential, at widths of 0.15 on a mean of −0.20. "Intractable for interior-point solvers" (l.273) for a 1001 × 1001 block is too strong; it is expensive, not out of reach, and first-order solvers handle it.

---

## Minor Issues

**Numerical fidelity**

- m1. l.203 says orders "r ∈ {2, …, 10} in 1D". The runs are r ∈ {2, 3, 4, 5, 6, 8, 10} for the skewed quartic and {3, 4, 5, 6, 8, 10} for the two bimodal targets. There is no r = 7 or 9, and r = 2 exists for one target only.
- m2. l.235 "> 690× faster": with the Stein-SOS time recorded in the Experiment 2 CSV (0.0504 s) and the faster NUTS run (34.65 s) the ratio is 687. The figure of 690 needs the Experiment 1 timing (0.0486 s). Moot if M2a is addressed.
- m3. Only Experiment 1 certificates are archived. Archive the factors for Experiments 3 to 6 so the other 63 bounds can be replayed.
- m4. References are non-rigorous floating-point quadrature. That is fine as a cross-check, but call them "reference values" throughout; Tables 2, 4, 5 and 6 head the column "Truth".
- m5. l.289 explains the deep-bimodal log Z result with "because V(x) is dominated by its even part". Make this precise: the TI integrand is E_β[V], an observable that is nearly mode-symmetric, so the unresolved mode weights barely affect it. Note also that 0.44 of the 0.60 width is SDP node width, not discretization.

**Mathematics (no errors, but tighten)**

- m6. Theorem 2(3), l.89: the proof extracts a subsequence and then writes the limit of the full sequence. Add the sentence that every convergent subsequence has the same limit, and that the bounds are monotone by part 1.
- m7. Theorem 2(2), l.87: say that the feasible set is compact (shown in part 3), so the primal value is finite and the dual optimum is attained. Theorem 3 does not need attainment, but the claim "any candidate dual tuple" reads better once the existence of good candidates is explicit.
- m8. Theorem 3, l.97: the statement takes Q_ℓ "projected onto the PSD cone" in floating point, while the verifier uses Q_ℓ := B_ℓ B_ℓᵀ exactly (l.109). State the theorem for the factored form, which is what is proved to be PSD.
- m9. Theorem 4(2) is immediate (a relaxation of a relaxation, with a restricted dual). It is a remark, not a theorem, and the title "Chordal Clique Factorization" suggests a Waki-Lasserre convergence result that the proof explicitly disclaims at l.124. The running intersection property is assumed but never used.
- m10. Proposition 2 states W ∈ ℝ[x] while eq. (weighted-dens) and every example have non-polynomial W. Add one sentence in the statement that non-polynomial W enters only through Theorem 5 with Ŵ.
- m11. Proposition 2(1) says "Theorems 1 through 5 hold verbatim". The uniqueness argument is correct but compressed; write out η = ψ e^(−W) / (w · (1 − x_i²)) with w = ∏_j (1 − x_j²)^(α_j), and note that T^(α)(q_n) converges uniformly on K.
- m12. Proposition 1: a left/right Riemann envelope converges at O(1/M). Since Var_β(ℓ) is itself a polynomial expectation that the SDP can bound, a certified trapezoid or Taylor rule would give O(1/M²). Worth a remark, since discretization dominates four of the five targets.
- m13. Ratio bounds in Proposition 2(2) apply Theorem 5 to numerator and denominator separately and then divide intervals. This is valid but loose; it is the main reason E[U] widths are 4 to 5 times the E[X] widths. Mention it.
- m14. l.72: the convention deg(0) := 0 for ∂_i V ≡ 0 is fine, but r₀ is defined through d_V globally; say that the per-coordinate degree is used for the test set.

**Methodology**

- m15. State the Clarabel settings fully (`tol_gap_abs = tol_gap_rel = tol_feas = 1e-10`, `max_iter = 400`), and report solver status per row. Four deep-barrier rows have residuals above 1e-7; say whether those solves reached the tolerance.
- m16. The monomial basis is used throughout. The plateau on the deep target and the regression in M5b may be partly numerical. A Chebyshev moment basis is the standard remedy and deserves a sentence in the limitations.
- m17. The 2-ULP assumption is on "the platform libm/NumPy". NumPy dispatches to SIMD kernels on some CPUs, with different error behaviour from glibc. Record the NumPy version and CPU dispatch used.
- m18. `README.md` is stale ("manuscript (to be authored)", "Taylor-model enclosures").

**Prose and remaining AI tells**

- p1. **Abstract** is a single paragraph of about 330 words that lists every component. Cut to the problem, the method in two sentences, the guarantee with its condition, and one honest result.
- p2. **"unconditionally"** appears about ten times, **"exact / exactly"** more than thirty, **"zero-truncation"** seven. Besides M4, the repetition reads as salesmanship. "Exact polynomial posteriors" (l.203, l.277) means "polynomial log-densities".
- p3. **Stacked compound names:** "monotone-envelope Dual-SOS thermodynamic integration with exact ±δ_V transfer", "boundary-weighted rational compactification", "Sampling-Free Certified Global Posterior Inference". Name each thing once, then use a short name.
- p4. **Title-case bold labels inside every theorem** ("*Soundness:*", "*Nested Enclosures:*", "*Exact Preservation:*", "*Zero-Truncation Raw Unbounded Moments:*") and long title-case theorem titles. Use plain numbered parts.
- p5. **Signposted contribution list** at l.34–36 ("First, we establish… Second, we extend… Finally,") restates the abstract theorem by theorem. Replace with three plain sentences.
- p6. **Loaded phrases:** "a silent false-convergence failure" (l.235), "fail silently" (l.319), "100% containment" (l.232, l.252, l.300), "tight zero-truncation enclosures" for a 16% relative width (l.303), "sharp Radon-Nikodym transfer bound" (l.11).
- p7. **"By contrast"** opens three sentences (l.32, l.178, l.195); "Four limitations bound the scope of this method" (l.307) is a staged opener.
- p8. l.219 and l.235 are each a single paragraph of 200+ words made of numbers in parentheses. Move the numbers to the tables and keep one finding per sentence.
- p9. l.323: "All mathematical proofs … were independently checked against high-precision numerical quadrature" is a category error. Proofs are checked by reading; numerical results are checked against quadrature. Reword.
- p10. Code-formatted intervals inside prose (`[0.11346, 0.11350]`) mix two notations with the math-mode intervals elsewhere. Pick one.
- p11. l.311 "not dense high-dimensional problems such as d = 1000" understates the limit; dense is practical to d ≈ 4, so say that.

---

## Verified Strengths

- **Theorem 1 is correct, including the uniqueness half.** The odd-power test sequence removes face mass by dominated convergence (the bound (2k+1)x^(2k)(1−x²) ≤ 2 holds), and the Weierstrass argument with q_n = ∫ p_n gives simultaneous uniform convergence of q_n and ∂_i q_n, so the distributional gradient of e^(−V)μ vanishes on the open cube. No hidden assumption beyond polynomial V.
- **Theorem 2 is correct.** Nesting, strict feasibility of the true moments, the moment bound |m_α| ≤ 1 from the localizing diagonals, and the Putinar step all check. The Stein test set does exhaust all β as r grows.
- **Theorem 3 is correct and the implementation matches it.** My independent replay of the archived multipliers and Gram factors reproduced all 76 one-dimensional endpoints. The factored Gram form B Bᵀ removes any dependence on floating-point eigenvalues.
- **Theorem 4(1) is correct.** The product lift, the Kronecker principal-submatrix argument for moment and localizing matrices, and the factorisation of mixed Stein equations all hold.
- **Theorem 5's proof is correct** (secant bound, the substitution t = q(a² − 1) + 1, AM-GM at t = a, and the two-level extremal measure), even though the inequality is classical (M3d).
- **Proposition 1 is correct**, and the ±δ_V transfer for log Z is the right way to avoid per-node inflation.
- **Proposition 2 is correct.** The weighted operator identity, the face-mass constant −2(1 + α_i), the ratio identity, and the existence condition α_i − k > −1 (equivalently ν > k) check. The Student-t pull-back has α = ν − 1 with smooth bounded W on the closed cube. The scope statements about isotropic multivariate t and Gaussian tails are accurate.
- **Numbers are faithful.** Residual ranges, the four rows above 1e-7, eigenvalue ranges, timings, widths, block and moment counts, and every quoted interval agree with the CSVs. Outward decimal rounding is applied consistently, including to the baseline intervals.
- **Negative results are shown.** The deep-barrier plateau, the NUTS intervals that leave [−1, 1], and the conditional status of the non-polynomial kernels are all disclosed somewhere in the text. The limitations section is accurate as far as it goes.
- **Earlier review rounds were addressed.** Stein-index validation, the rational log 2 base, the rational tanh bound, and exact decimal rounding checks are all present in the code.
