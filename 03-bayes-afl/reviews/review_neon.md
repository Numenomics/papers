# Adversarial Review of Paper 3: *Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference*

**Reviewer:** Reviewer #2 (NeurIPS / ICML / *Bayesian Analysis*)  
**Manuscript:** `papers/03-bayes-afl/manuscript/main.typ`  
**Audited Artifacts:** `results/tables/tab1–tab6`, `results/bench_summary.json`, `results/sota_posteriordb.json`, `code/python/bayes_afl.py`, `code/python/run_bench.py`, `code/python/run_sota_posteriordb.py`, `papers/shared/python/sota_and_posteriordb.py`  
**Overall Recommendation:** **Major Revision / Reject in Current Form** (strong core idea, but undermined by a false theorem, mislabeled "applied" transfer benchmarks, a broken "clean pass" definition, confounded/underpowered ablations, and undisclosed evaluation-budget inflation).

---

## Executive Summary

The central idea—combining a constructive pushforward diffeomorphism AST (providing exact i.i.d. reference draws, analytical log-densities, and VJP gradients) with coverage-guided fuzzing, exact latent-space soft-responsibility Mode-TVD, an Oracle Solvability Gate, and delta-shrinking—is clever, timely, and well-motivated. The VJP gradient verification ($4.52 \times 10^{-9}$) and JAX parity ($3.33 \times 10^{-15}$) show solid engineering hygiene in the core diffeomorphism layer.

However, a line-by-line audit of the proofs, code, and JSON outputs uncovers **critical mathematical, experimental, and reporting defects** that cannot survive peer review at a top venue:

1. **Proposition 3(a) is mathematically false** (Tier A allows `RosenbrockShear` and `SinhArcsinh` on Student-$t$ bases with $\nu \ge 2.5$, which yields **infinite second moments**; 64-sample empirical covariance checks do not prove finite population variance), and **Definition 3 has a threshold inversion** ($\tau_{\text{orc}} = 0.35 > \tau_{\text{err}} = 0.25$).
2. **Proposition 4's 1-minimality proof is invalid** for the combined (pruning + intensity-scaling) algorithm, and the benchmark code caps shrinking to `shrink_budget = [3]` (violating the $K+2$ assumption) while allowing shrunk programs to **drop silent failure** via `or ev_c["e_true"] >= 0.80 * orig_e`.
3. **Two of the six "Tier B Applied Bayesian Models" are literally synthetic Tier A objects**, including the **only** Tier B model (`Bimodal Mix Reg (4D)`) where Pathfinder IS and Local HMC fail silently—which in `bayes_afl.py:1968-1984` is just a plain 4D `MixBase` Gaussian mixture with no regression or data.
4. **"Clean Pass" is misdefined in code** as $e_{\text{true}} < 0.25$ *regardless of diagnostic alarms*, causing runs with $\hat{R} = 1.551, \text{ESS} = 2.5$ (`ce_6`), 64 divergences and $\hat{R} = 1.090$ (`eight_schools_centered`), and $\hat{k} = 0.673$ (`ce_4`) to be counted as "clean passes."
5. **Major experimental confounds and underpowered sample sizes**: Table 1 confounds hand-crafted initial seeds $S_0$ with coverage guidance and is not statistically significant ($p \approx 0.25$ across 3 seeds); Table 3 hides `Evals`, obscuring that BayesSort Gen-3 escalates to 25k–35k-eval Tempered SMC on **all 6/6** Tier B models (8.8$\times$ Gen-1, 6.2$\times$ HMC); $e_{\text{true}}$ silently changes formula between Tier A and Tier B / Static Suite; and 8D co-evolution / dimensional scaling run only 6 mutation steps per seed.

---

## 1. Mathematical Soundness Audit

### 1.1 Proposition 3(a) is False (`main.typ:131-137`)
Proposition 3(a) claims that every counterexample admitted by Bayes-AFL has *"finite second moments and bounded local Lipschitz constant on its typical set,"* and the proof (`main.typ:136`) argues this follows from *"bounded covariance eigenvalues $[10^{-4}, 10^4]$ and $\nu \ge 2.5$."*

This is **mathematically false** for two independent reasons:
- **Infinite second moments under `SinhArcsinh`:** `check_grammar_bounds` (`bayes_afl.py:591`) permits $\delta_j \in [0.4, 2.2]$ (`SINH_TAIL_HI = 1.85`) and Student-$t$ bases with $\nu \ge 2.5$. Since $\sinh(\delta \operatorname{arcsinh}(x)) \sim \frac{1}{2}(2|x|)^\delta$ as $|x| \to \infty$, we have $\mathbb{E}[Y_j^2] = \infty$ whenever $2\delta_j \ge \nu$ (e.g., $\nu = 2.5, \delta_j = 1.3$).
- **Infinite second moments under `RosenbrockShear`:** Since $Y_j = X_j + \alpha(X_a^2 - b)$, finite variance of $Y_j$ requires $\mathbb{E}[X_a^4] < \infty$, which fails for every Student-$t$ base with $\nu \in [2.5, 4.0]$ (actively sampled by `random_program` and `mutate_program` at `bayes_afl.py:1630,1735`).
- **Empirical eigenvalues $\ne$ population moments:** Checking `np.cov(xs)` on 64 finite draws (`bayes_afl.py:644-650`) never implies finite population second moments (even a Cauchy distribution yields finite 64-sample covariance eigenvalues). Likewise, `p99_grad <= 500` on 64 samples does not establish a quantitative Lipschitz bound on the typical set (and qualitative local Lipschitzness is vacuous for any $C^\infty$ map).

### 1.2 Threshold Inversion in Definition 3 & Proposition 3(b) (`main.typ:77,128,132`)
Definition 1 sets the failure threshold $\tau_{\text{err}} = 0.25$, while Definition 3 sets the Oracle Solvability Gate tolerance $\tau_{\text{orc}} = 0.35 > \tau_{\text{err}}$. Consequently, a target can pass the Oracle Gate with witness error $e_{\text{true}}(\mathcal{A}^*, P) = 0.34$ (a failure under $\tau_{\text{err}}$!) while the tested solver fails silently at $e_{\text{true}}(\mathcal{A}, P) = 0.26 < 0.34$. Calling $(\mathcal{A}, \mathcal{A}^*)$ a constructive witness of an actionable defect when $\mathcal{A}$ outperformed $\mathcal{A}^*$ is unsound. Require $\tau_{\text{orc}} \le \tau_{\text{err}}$ (or at least $e_{\text{true}}(\mathcal{A}^*, P) \le \min(\tau_{\text{orc}}, e_{\text{true}}(\mathcal{A}, P) - \Delta)$).

Also, `main.typ:125` claims the Oracle Gate evaluates a fixed portfolio of all three solvers (Pathfinder-IS, HMC, Tempered SMC), whereas `oracle_solvability_gate` (`bayes_afl.py:1539-1555`) uses privileged ground-truth `program.base.n_components > 1` to branch between SMC and HMC, never evaluating all three.

### 1.3 Proposition 4 (Delta-Shrinking 1-Minimality) is Invalid & Misaligned with Code (`main.typ:151-157`)
- **Broken 1-minimality proof:** Step 1 (backward warp deletion) is followed by Step 2 (multiplying remaining warp intensities by $0.5$ or $0.75$). The proof (`main.typ:156`) claims that any retained warp $T_j$ cannot be deleted from $P^*$ because it failed deletion against a superset during Step 1. This ignores that **Step 2 changed the parameters of the remaining warps**: after halving intensities, a previously necessary warp may become redundant. Without a post-scaling deletion pass (or a fixed-point loop), $P^*$ is not 1-minimal even under monotonicity.
- **Code violates the $K+2$ budget and determinism assumptions:** In `run_bench.py:330`, `shrink_budget = [3]`, which is strictly less than $K+2$ whenever $K \ge 2$ (truncating the shrinking search prematurely). Moreover, `_accept` (`run_bench.py:332-340`) is **stochastic** (advancing `rng` on every call), not deterministic.
- **Shrinking does not preserve silent failure:** `_accept` (`run_bench.py:340`) accepts a shrunk candidate if `ev_c["silent_fail"] or ev_c["e_true"] >= 0.80 * orig_e`. Thus a shrunk counterexample can cease to be a silent failure (becoming a flagged failure), contradicting `main.typ:208` (*"while preserving both silent failure and oracle solvability"*). Furthermore, `shrunk_records` (`run_bench.py:365-368`) logs the **pre-shrinking** `e_true`, `tvd`, `k_hat`, and `oracle_solver` rather than the shrunk program's metrics.

### 1.4 Proposition 1 (Pushforward Exactness) & Parameter Bound Discrepancies (`main.typ:84-100`)
- **Undamped vs. damped Newton:** Line 99 states `PlanarPinch`'s inverse is *"recovered to machine precision by 8 damped Newton steps."* In `bayes_afl.py:335-339` and `run_sota_posteriordb.py:131-135`, the update `s_x = s_x - f / df` is **undamped** Newton, which is not guaranteed to reach machine precision in 8 steps for all $s_y \in \mathbb{R}$ when $|\alpha| = 0.85$ (especially for $\alpha = -0.85$ near $s + b = 0$). Separate the mathematical proof of global $C^\infty$-diffeomorphism (monotonicity + surjectivity) from the numerical inversion algorithm, and verify/bracket Newton steps.
- **Unstated bounds in Definition 2:** The proof of Proposition 1 (`main.typ:99`) invokes $\delta_j \ge 0.4$ and $|\alpha| \le 0.85$, which are never stated in Definition 2 (`main.typ:87`). Meanwhile, `bayes_afl.py` uses two conflicting bound sets: mutation clipping (`MAX_WARPS=5`, `FUNNEL_ALPHA_MAX=1.15`, `PINCH_ALPHA_MAX=0.65`) vs. `check_grammar_bounds` (`n_warps <= 6`, `FunnelWarp <= 1.5`, `PlanarPinch <= 0.85`).
- **Minor:** Line 99 writes $\exp((D-1)\cdot 0.5\alpha \cdot 3.5\tanh(x_a/3.5))$ as the "diagonals" of `FunnelWarp`'s Jacobian; that is the Jacobian *determinant*, not the individual diagonal entries.

### 1.5 Proposition 2 Title Misnomer ("Unbiasedness" vs. Consistency, `main.typ:106-116`)
$\text{TVD}_{\text{mode}} = \frac{1}{2}\sum_m |\hat\pi_m - \pi_m|$ is a convex nonnegative function of $\hat\pi$, so by Jensen's inequality it is **positively biased** for any finite $N$ ($\mathbb{E}[\text{TVD}_{\text{mode}}] > 0$). Only $\hat\pi_m$ is finite-sample unbiased (for exact i.i.d. draws; for self-normalized IS, even $\hat\pi_m$ is only asymptotically unbiased). Proposition 2 actually proves **consistency** ($\hat\pi_m \xrightarrow{p} \pi_m$, $\text{TVD}_{\text{mode}} \xrightarrow{p} 0$), not unbiasedness. Rename Proposition 2 to *"Consistency of Exact Latent-Space Mode-TVD"* and tighten the wording in the Abstract (`main.typ:10`) and Introduction (`main.typ:38`).

---

## 2. Claims vs. Exact Numbers in Tables, JSONs, and Code

### 2.1 Broken Definition of "Clean Pass" Inflates Pass Rates (`run_bench.py:173,920,941`; `run_sota_posteriordb.py:290,332,385,436`)
Across all benchmark scripts, `clean_pass` is computed as `(not silent) and (not flagged)`, which reduces to `e_true < 0.25` **completely ignoring whether the diagnostic raised an alarm**. This produces glaring contradictions in the reported tables:
- **Table 6 / `sota_posteriordb.json`:**
  - `eight_schools_centered` (BlackJAX NUTS): `rhat = 1.0901 > 1.05` and **`divergences = 64`**, yet counted as `clean_pass = 1` (`main.typ:302` claims *"100% clean pass"* on `posteriordb`!).
  - `ce_6` (BlackJAX NUTS): **`rhat = 1.5512` (`rhat_bj = 2.224`), `min_ess = 2.5`**, yet counted as `clean_pass = 1`!
  - `ce_8` (`rhat = 1.0686`) and `ce_9` (`rhat = 1.0723`) (BlackJAX NUTS): both exceed $\tau_R = 1.05$, yet both are counted as `clean_pass = 1`! Under a true clean-pass definition ($e_{\text{true}} < 0.25$ AND $\hat{R} \le 1.05$ AND 0 divergences), BlackJAX NUTS's clean-pass rate on Bayes-AFL drops from **70% to 40%** (4/10), and on `posteriordb` drops from **100% to 66.7%** (2/3).
  - `ce_4` (BlackJAX MPF): `k_hat = 0.6728 > 0.50`, yet counted as `clean_pass = 1` (true clean pass = **0%**).
- **Table 3 / `bench_summary.json:1129`:** On `Prior-Data Conflict (4D)`, Local HMC has `Rhat = 1.1762 > 1.05` and is labeled **`Clean pass`** in `tab3_tier_b_transfer.typ:31`.
- **Static Suite / `bench_summary.json:576,646`:** BayesSort Gen-3 has `k_hat = 0.527` on `gmm_4mode_10d` and `k_hat = 0.693` on `student_t_10d` (both $> 0.50$), yet `clean_pass = 1` in `bench_results.csv`.

A proper 2$\times$2 confusion matrix is mandatory: **(1) Clean Pass** ($e < \tau_{\text{err}}$, diag clean), **(2) False Alarm / Flagged Pass** ($e < \tau_{\text{err}}$, diag flagged), **(3) Flagged Fail** ($e \ge \tau_{\text{err}}$, diag flagged), **(4) Silent Fail** ($e \ge \tau_{\text{err}}$, diag clean).

### 2.2 Tier B "Applied Bayesian Models" Mislabeling (`main.typ:266-286`; `bayes_afl.py:1928-2179`)
Section 4.7 claims transfer to *"six realistic Tier B applied Bayesian models."* Inspection of `build_tier_b_models` (`bayes_afl.py:1928-2179`) reveals:
- **`tierB_bimodal_mix_regression_4d` (`bayes_afl.py:1962-1984`):** Literally a **Tier A `MixBase(kind="normal")` 2-component isotropic Gaussian mixture** (`weights=[0.65, 0.35]`, `scales=0.55`). There is no regression, no covariates, and no data! Yet this is the **only** Tier B model on which Pathfinder IS and Local HMC fail silently (`tab3_tier_b_transfer.typ:14-15`).
- **`tierB_robust_student_t_reg_5d` (`bayes_afl.py:1986-2008`):** Literally a **Tier A `PushforwardProgram`** (`MixBase(kind="student_t", df=3.0)` + `OrthogonalMix`). Again, no regression and no data.
- **`tierB_centered_hier_funnel_6d` (`bayes_afl.py:1933-1960`):** A data-free 6D Neal's funnel prior (no Eight-Schools likelihood).
- **`tierB_sparse_horseshoe_6d` (`bayes_afl.py:2010-2055`):** A global-scale log-normal hierarchical normal-means model ($\log\tau^2 \sim \mathcal{N}(-0.5, 1.4^2)$), not a Horseshoe prior (no local half-Cauchy shrinkage parameters $\lambda_j$).

Only 2 of the 6 models (`corr_logistic_reg_5d` and `prior_data_conflict_4d`) are genuinely non-Tier-A data-conditioned posteriors, and on neither of those two did Local HMC or Pathfinder IS commit a silent failure! Calling this suite "six realistic applied Bayesian models" severely overstates transfer.

### 2.3 Undisclosed Metric Switch for $e_{\text{true}}$ (`main.typ:118` vs. `run_bench.py:472,561`)
`main.typ:118` defines $e_{\text{true}} := \max(\text{NED}, \text{NQE}, \text{TVD}_{\text{mode}})$. While Tier A (`bayes_afl.py:556`) implements this exact formula, **Static Suite (`run_bench.py:472`) and Tier B (`run_bench.py:561`) silently replace NQE with `0.5 * swd_norm`:** `e_true = float(max(ned, tvd, 0.5 * swd_norm))`. Indeed, in `bench_summary.json`, nearly every unimodal Tier B and Static Suite `e_true` is identically `0.5 * swd`. This inconsistency is never disclosed.

### 2.4 Confounded & Statistically Insignificant Campaign Comparison (`main.typ:190-205`; `tab1_campaign_comparison.typ`)
- **Hand-crafted seed confound:** In `run_bench.py:216-232`, `bayes_afl` starts with `make_initial_seeds` (`bayes_afl.py:1636-1660`), which includes a hand-crafted bimodal target (`weights=[0.75, 0.25]`, separation `3.6`, scale `0.45`, `RosenbrockShear`) tailor-made to trigger Gen-1 silent failures. `random_ast` does **not** receive these seeds. Thus Table 1 confounds the advantage of initial seeding $S_0$ with the advantage of coverage-guided energy scheduling. A fair ablation must either give `random_ast` the same $S_0$ (or compare against unguided mutation from $S_0$).
- **Not statistically significant & hidden variance:** `bayes_afl` solvable silent counts across the 3 seeds are `[11, 4, 3]` (mean `6.00`, **SD = `4.36`**; 61% come from seed 0 alone), vs. `random_ast` `[3, 1, 2]` (mean `2.00`, SD = `1.00`). A two-sample Welch $t$-test yields $p \approx 0.25$. Table 1 reports `± SD` only for `Bitmap States`, omitting the large variance on `Solvable Silent Rate` and `Unique Silent Sigs`.
- **Confounded Oracle Gate pass rate via backfill (`run_bench.py:300-315`):** `oracle_pass_rate` mixes silent-failure oracle checks with post-hoc backfilled checks on non-silent top-fitness entries (up to 8 total). On **silent failures alone**, the true oracle pass rates are `18/19 = 94.7%` (Bayes-AFL) vs. `6/12 = 50.0%` (Random AST), NOT `97.2%` vs. `70.8%`. In 8D co-evolution, `bayessort_gen3` seed 1 had 0 silent failures yet reports `oracle_pass_rate = 1.0` purely from 2 backfilled non-silent entries (`bench_summary.json:1408`).

### 2.5 Undisclosed Cost Explosion of BayesSort Gen-3 (`tab2`, `tab3`, `tab4`, `bench_summary.json`)
- On Table 2, BayesSort Gen-3 uses **32,575 evaluations**—**8.8$\times$ Gen-1** (3,720), **6.2$\times$ Local HMC** (5,248), **2.3$\times$ Gen-2** (14,254), and **1.8$\times$ standalone Tempered SMC** (17,964).
- On Tier B (`tab3_tier_b_transfer.typ`), the **`Evals` column is omitted**. Checking `bench_summary.json:734-1184` shows that **Gen-3 escalated to Stage 3 Tempered SMC on 6/6 Tier B models** (25,804–34,624 evals each), including 5D logistic regression (34,602 evals vs. Local HMC's 5,251 evals and Gen-2's 6,157 evals with *lower* error 0.062 vs. 0.096) and Sparse Horseshoe (25,804 evals vs. Gen-1's 1,452 evals!).
- On the 4-target Static Suite (`bench_summary.json:369-650`), Gen-3 likewise escalated to Stage 3 on 4/4 targets (25,822–34,018 evals) and still failed (flagged) on 2/4 (`neals_funnel_10d` $e=0.387$, `rosenbrock_10d` $e=0.312$)—a fact omitted when `main.typ:235` praises Gen-3's 0% silent failure rate on the static suite.
- In short, Gen-3 achieves 0% silent failures largely by **always escalating to a 2$\times$ heavier Tempered SMC**, undermining the premise of an *adaptive* fast-path router.

### 2.6 Severely Underpowered 8D Co-Evolution & Dimensional Scaling (`tab4`, `tab5`)
- Both experiments run only `n_iterations = 8` per seed (`run_bench.py:869,872`), of which 2 iterations are the fixed initial seeds—leaving just **6 mutation steps per seed**!
- In 8D co-evolution (24 total evaluations per generation), Gen-3 vs. Gen-1 solvable silent failures is `1/24` vs. `4/24` (Fisher's exact $p = 0.35$, not statistically significant), and Gen-3 still suffered **3/24 (12.5%) raw silent failures** (`bench_summary.json:1243`).
- In dimensional scaling (2 seeds $\times$ 8 iterations = 16 evals/dim), the discovery rate fluctuates wildly (`12.5%` $\to$ `6.2%` $\to$ `43.8%`), making any trend claim about 12D discovery rate noise-dominated.

### 2.7 Exact Number Verification Notes
Most numerical transcriptions in `main.typ` match `bench_summary.json` and `sota_posteriordb.json` accurately (wall time `82.06s`, grad error `4.52e-9`, JAX parity `3.33e-15`, 8D reductions `48.2%` / `60.4%`, timing `25.06 -> 31.62 -> 39.92 ms`, `ce_0` NUTS `Rhat=1.006, TVD=0.272, e_true=0.551`). Minor discrepancies:
- **"10 deduplicated shrunk minimal counterexamples" (`main.typ:219,294`):** False—`run_bench.py:829` has `or len(taxonomy_progs) < 8`, so `ce_0` and `ce_1` are **duplicate signatures** (`d3:normal(K=2):Identity`); only 9 unique signatures exist, and all 10 are in **$D = 3$** (never stated in Section 4.1–4.4 or 4.8!).
- **Warp removal (`main.typ:208`):** Exact removal across 11 records is $(15-10)/15 = 33.3\%$, whereas `33.1%` was computed from rounded means $(1.36-0.91)/1.36$.
- **BlackJAX MPF `ESS/N = 1.000` with `k_hat = 6.47` (`main.typ:303`; `sota_posteriordb.json:112-115`):** Simultaneously having `ESS/N = 1.000` (all 1,024 weights uniform) and `k_hat = 6.47` indicates a **numerical PSIS artifact** on nearly constant log-weights (where GPD fitting blows up on floating-point tail noise), not genuine heavy-tailed importance weights. This undercuts the claim that $\hat{k}$ reliably saved MPF on `ce_0`/`ce_1`.

---

## 3. Positioning vs. ProbFuzz / Storm, SBC, `posteriordb`, and BlackJAX

1. **Cherry-picked, tiny `posteriordb` subset (`main.typ:294,302`):** Evaluating only **3 of ~120** `posteriordb` models—two of which (`blr`, ordered `low_dim_gauss_mix`) are famously easy for NUTS—cannot support the broad claim that *"Static `posteriordb` misses silent failures that Bayes-AFL exposes in production NUTS."* Moreover, `BayesSort Gen-3` is **never evaluated on `posteriordb`** in Table 6.
2. **Missing production SMC baseline & unfair BlackJAX budget (`main.typ:290-304`):** `sota_and_posteriordb.py:304` already implements `run_blackjax_adaptive_smc`, yet it is omitted from Table 6! Meanwhile, BlackJAX NUTS is run with narrow origin-centered initialization (`init_scale=1.0` on shifted targets) and short chains (`300` warmup, `400` samples), and its `grad_evals` are never reported alongside Gen-3's `32,575` evals.
3. **ProbFuzz / Storm nuance (`main.typ:32,66`):** Table 1 and Section 2 characterize ProbFuzz purely as a compiler/runtime bug finder, glossing over its statistical accuracy checks (KS/KL cross-PPL checks). Clarifying that ProbFuzz's statistical checks still fail when *all* PPLs share the same local-MCMC blind spot is sharper and fairer.
4. **BayesSort novelty boundary:** The paper should clarify whether BayesSort Gen-1/Gen-2 are external baselines or introduced here, and discuss prior adaptive-hybrid literature (e.g., Zhang et al. 2022 already using Multi-Path Pathfinder to initialize NUTS).

---

## 4. Presentation, Self-Containment, and Prose

- **Missing formal definitions:** Neither `attack_fitness` $F(P)$ (`main.typ:146-147`) nor the exact normalization of NED, NQE, and SWD (`main.typ:118`) nor the initial seed set $S_0$ (`main.typ:160`) are defined in the manuscript. A reader cannot reproduce Algorithm 1 from the text alone.
- **Hidden dimensionality of main results:** Section 4.1–4.4 and Table 1/2/6 never state that the main fuzzing campaign and all 10 counterexamples are in $D = 3$.
- **Notation collision:** Definition 2 (`main.typ:86-87`) uses $M$ for mixture components and $K$ for warp count, but signature strings (`main.typ:215,302`) use `K=2, K=3` for mixture components.
- **Table formatting (`results/tables/tab2–tab6`):** Raw ASCII identifiers (`e_true`, `khat=0.527`, `Rhat=1.398`) appear in tables instead of math-mode symbols ($e_{\text{true}}, \hat{k}, \hat{R}$). In `tab6_sota_posteriordb.typ:12`, `[Phase-0 + SMC]` is placed in the numeric `Diagnostic` column.

---

## 5. Ranked Actionable Checklist

### Must-Fix (Blocking Acceptance)
1. **Fix Proposition 3(a) & Definition 3 (`main.typ:127-137`, `bayes_afl.py:44,565-658`):** Restrict the grammar (or prove exact moment conditions: e.g., $2\delta_j < \nu$ for `SinhArcsinh` and $\nu > 4$ for `RosenbrockShear` on Student-$t$, or drop the finite-second-moment claim for unbounded-moment combinations) so Proposition 3(a) is actually true. Enforce $\tau_{\text{orc}} \le \tau_{\text{err}}$ (e.g., $\tau_{\text{orc}} = 0.20$ or $0.25$) to eliminate the threshold inversion.
2. **Fix the `clean_pass` definition everywhere (`run_bench.py:173,920,941`; `run_sota_posteriordb.py:290,332,385,436`; Tables 2, 3, 4, 6):** Report the full 4-way outcome breakdown (Clean Pass, False Alarm / Flagged Pass, Flagged Fail, Silent Fail) so runs with $\hat{R} = 1.55$, $\text{ESS} = 2.5$, 64 divergences, or $\hat{k} > 0.50$ are never called "clean passes."
3. **Replace or honestly relabel Tier B models (`main.typ:266-286`, `bayes_afl.py:1928-2179`):** Replace the two Tier A impostors (`tierB_bimodal_mix_regression_4d` and `tierB_robust_student_t_reg_5d`) and the data-free funnel with genuine data-conditioned Bayesian posteriors (e.g., real mixture regression with data, real Student-$t$ linear regression, real Eight Schools, real Horseshoe with local half-Cauchy scales).
4. **De-confound and power up the fuzzing & co-evolution benchmarks (`run_bench.py:183-316,869-872`; Tables 1, 4, 5):**
   - Give `random_ast` (or an unguided-mutation ablation) the same initial seeds $S_0$, increase seeds (e.g., $\ge 10$ seeds) and iterations (especially for 8D co-evolution and dimensional scaling, where 6 mutations/seed is far too short), and report SD/SE + significance tests on all Table 1/4 metrics.
   - Remove the post-hoc backfill from `oracle_pass_rate` (report oracle pass rate strictly on silent failures).
5. **Fix Proposition 4 and `delta_shrink` (`main.typ:149-157`, `run_bench.py:330-370`, `bayes_afl.py:1805-1834`):** Either re-run backward deletion after intensity scaling (or restrict the 1-minimality claim to the pruning stage), remove the `shrink_budget = [3]` cap so $K+2$ actually runs, require `ev_c["silent_fail"]` (removing the `or e_true >= 0.80 * orig_e` escape hatch), and log post-shrinking metrics.
6. **Unify $e_{\text{true}}$ across suites (`run_bench.py:472,561` vs. `bayes_afl.py:556`):** Use the exact same $e_{\text{true}} = \max(\text{NED}, \text{NQE}, \text{TVD}_{\text{mode}})$ on Static Suite and Tier B, or explicitly disclose and justify the difference.
7. **Report evaluation counts in Table 3 and evaluate Gen-3's cost-accuracy trade-off honestly (`tab3_tier_b_transfer.typ`, `main.typ:235,286`):** Add `Evals` to Table 3, acknowledge that Gen-3 escalates to Stage 3 on 6/6 Tier B and 4/4 Static targets (at 25k–35k evals), and report Gen-3's 2/4 clean-pass rate on the Static Suite.

### Should-Fix (High Impact)
1. **Expand `posteriordb` & SOTA comparison (`run_sota_posteriordb.py`, `tab6_sota_posteriordb.typ`):** Add BayesSort Gen-3 on `posteriordb`, add BlackJAX Adaptive Tempered SMC (`run_blackjax_adaptive_smc` is already written!), report `grad_evals` for all BlackJAX runs, increase BlackJAX NUTS warmup/samples to standard defaults (e.g., 1000/1000) with wider initialization, and include genuinely challenging `posteriordb` models (e.g., `hmm_drive`, `arK`, `garch`).
2. **Investigate BlackJAX MPF `k_hat = 6.47` with `ESS/N = 1.000` (`sota_posteriordb.json:112-115`):** Check whether `pareto_khat` is misfiring on near-constant log-weights; if so, fix `pareto_khat` to follow Vehtari et al. (2024) on constant-weight inputs and re-evaluate whether MPF actually commits silent failures on `ce_0`/`ce_1`.
3. **Make the manuscript self-contained (`main.typ:118,146-147,160,178-182`):** Write out the explicit formula for $F(P)$ (`attack_fitness`), exact definitions of NED/NQE/SWD, the initial seeds $S_0$, and explicitly state $D = 3$ for Tables 1, 2, and 6.
4. **Fix Proposition 1 proof & bounds (`main.typ:87,99`):** List all Tier A bounds in Definition 2 (matching `bayes_afl.py`), remove the inaccurate "8 damped Newton steps" claim from the diffeomorphism proof, and fix the `FunnelWarp` diagonal-vs-determinant wording.
5. **Rename Proposition 2 (`main.typ:106-116`):** Change "Unbiasedness" to "Consistency" for Mode-TVD (while keeping unbiasedness for $\hat\pi_m$ under exact draws).

### Minor
1. **Fix notation collision (`main.typ:86-87,215,302`):** Use $M$ consistently for mixture components in signature strings (or $L$ for warp count) so $K$ does not mean both warps and components.
2. **Fix deduplication claim (`main.typ:219,294`, `run_bench.py:829`):** Either remove `or len(taxonomy_progs) < 8` so all 10 counterexamples are truly unique signatures, or state "10 shrunk counterexamples (9 unique signatures)."
3. **Polish table typography (`results/tables/tab2–tab6`):** Render `e_true`, `khat`, `Rhat` in Typst math mode; put a numeric diagnostic in `tab6` row 3 (`BayesSort Gen-3`) instead of `Phase-0 + SMC`.
4. **Fix minor rounding (`main.typ:208`):** `33.3%` exact warp removal (15 $\to$ 10) vs. `33.1%` from rounded means.
5. **Nuance ProbFuzz description (`main.typ:32,66`, `tab-positioning`):** Acknowledge ProbFuzz's statistical cross-PPL checks while noting their shared-blind-spot limitation.
