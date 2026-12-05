# Adversarial Review (Reviewer #2): Paper 6 — *FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference*

**Target Manuscript:** `papers/06-fep-model-graph/manuscript/main.typ`
**Supporting Artifacts Audited:** `results/tables/tab1_benchmark.typ`–`tab6_sota_posteriordb.typ`, `results/bench_summary.json`, `results/bench_results.csv`, `results/sota_posteriordb.json`, `results/sota_posteriordb.csv`, `code/python/model_fep_graph.py`, `code/python/run_bench.py`, `code/python/run_sota_posteriordb.py`.
**Overall Recommendation:** **Major Revision / Reject in Current Form** (strong core algorithmic idea and clean algebra in Theorems 1–3, but undermined by critical experimental confounds, a code-level violation of Theorem 4, an unacknowledged i.i.d. assumption in the IF covariance, cherry-picked interpretation of Gen. GLS vs. Diag. GLS, and overstated novelty/terminology).

---

## Executive Summary

This paper lifts relative Free Energy Perturbation (FEP) cycle-closure networks from computational chemistry to trans-dimensional Bayesian model selection. The core engineering synthesis—local conditional Student-$t$ (and mixture) dimension-lifting edge bridges, 2-edge-connected sparse topologies, empirical influence-function Generalized GLS reconciliation, generalized Sherman–Morrison leave-one-edge-out (LOEO) blame localization, matched-budget bidirectional Tier C SMC, and two-phase plan/execute key separation—is genuinely useful and mathematically well-motivated.

However, a rigorous audit of the proofs, code, and raw JSON/CSV outputs reveals **six severe vulnerabilities** that would trigger an immediate reject at NeurIPS, ICML, or *Bayesian Analysis*:
1. **Engineered / decoupled synthetic benchmark & apples-to-oranges baselines:** In the 16-model benchmark (`run_bench.py:220–228`), the shared 10D Rosenbrock block $u$ is completely independent of both $\beta$ and $y$, so it cancels to exact machine zero on every FEP edge while crippling Gaussian-proposal bridge sampling and from-scratch SMC; meanwhile FEP receives free exact i.i.d. posterior draws at zero counted evaluations.
2. **Cherry-picking Gen. GLS vs. Diag. GLS:** On the primary 16-model benchmark (`tab1_benchmark.typ`), Generalized GLS has *worse* pairwise log-BF RMSE than Diagonal GLS at $N=512$ ($0.0598$ vs. $0.0512$) and $N=1024$ ($0.0242$ vs. $0.0228$), *worse* TVD at $N=1024$ ($0.0020$ vs. $0.0018$), and *worse* $\chi^2/\text{df}$ at $N=256$ ($1.16$ vs. $1.01$), yet the text selectively reports only the favorable cells.
3. **Code-level violation of Theorem 4 in incremental attachment:** `attach_model_to_fep_graph` (`model_fep_graph.py:1546`) feeds cached Phase 2 *execution* estimates (`state.estimates`) into Phase 1 holonomy refinement of new edges, leaking $\kappa_{\text{exec}}$ into $\Pi_{M+1}$ and contradicting Section 3.5.
4. **Unacknowledged i.i.d. assumption in $\hat{\Sigma}_{\Delta,\text{IF}}$ & scaling/shrinkage gaps in Theorem 2:** The IF covariance ignores MCMC autocorrelation completely (even though real Bayesian workflows use MCMC/NUTS), and Theorem 2 Part 3 omits $\alpha = o(1)$, $\epsilon = o(1/N)$, and the $O(1/N)$ scaling of $\Sigma_\Delta$.
5. **Circular / unrealistic fault-localization stress test:** The "silent mode-drop" test (`run_bench.py:665–669`) injects an additive scalar bias *exclusively* into a single edge's `delta` and forward Direct IS estimate `dfwd` (leaving `drev` untouched and reusing the same `exec_draws`, violating independence of $t_k^{\text{blame}}$ and $z_k^{\text{bi}}$), rather than simulating an actual vertex-level mode drop where all $\deg(i)$ incident edges are corrupted.
6. **Confounded incremental attachment & noisy `posteriordb` reference:** Incremental hot-reload beats full rebuild in RMSE ($0.0189$ vs. $0.0372$) primarily because it accumulates 31 edges / 16 cycles vs. 25 edges / 10 cycles for full rebuild; on `posteriordb`, 3-replicate RMH-based BlackJAX SMC has an RMS replicate SD of $0.619$ nats—far too noisy to verify accuracy at the $0.33$-nat level.

---

## 1. Mathematical Soundness of Theorems, Proofs, and Derivations

### 1.1 Theorem 1 & Conditional Pseudo-Prior Equations (`main.typ:81–120`)
- **Theorem 1 (Exact Evidence Invariance):** Sound (direct application of Tonelli's theorem on the product space). Note that it is a local-edge instantiation of Godsill (2001) and Barker & Link (2013), which is appropriately credited in Section 2.1.
- **Mismatch between Eq. (`eq:cond-student-t`, `main.typ:103–105`) and implementation (`model_fep_graph.py:194,201–203`):**
  - The manuscript defines $\hat{\Sigma}_{P|S} = \frac{\nu-2}{\nu} c_{\text{inf}}^2 (\hat{\Sigma}_{PP} - \hat{A}\hat{\Sigma}_{SP}) + \epsilon I$ with ridge-regularized $\hat{A} = \hat{\Sigma}_{PS}(\hat{\Sigma}_{SS}+\lambda I)^{-1}$.
  - The code computes `resid = dp - ds @ A.T` and `cov_cond = (resid.T @ resid) / (n - 1)`. Because $\hat{A}$ is ridge-regularized ($\lambda > 0$), $\text{Cov}(\text{resid}) = \hat{\Sigma}_{PP} - \hat{A}\hat{\Sigma}_{SP} - \lambda \hat{A}\hat{A}^\top \neq \hat{\Sigma}_{PP} - \hat{A}\hat{\Sigma}_{SP}$. The manuscript equation must match the residual covariance actually implemented.
- **`ConditionalMixStudentT` (`main.typ:109–120`):** The integration proof is valid. Note a modeling limitation worth stating: the mixture weights $\pi_c$ are constant rather than $\theta_S$-dependent $\pi_c(\theta_S)$, which works for symmetric sign-unidentified modes but will lose efficiency when mode membership correlates with $\theta_S$.

### 1.2 Meng-Wong BAR Influence Functions & Empirical Covariance (`main.typ:148–163`)
- **BAR M-estimation IF (`main.typ:152–156`):** Verified exact. At $r = \Delta$, $s_1 f_2 + s_2 f_1 = 1$, so $-g'(\Delta) = \mathbb{E}_1[f_1(1 - s_2 f_1)] + \mathbb{E}_2[f_2(1 - s_1 f_2)] = \mathbb{E}_1[f_1] = \mu_f$, and the resulting variance matches Meng & Wong (1996) / Bennett (1976).
- **Major Gap — i.i.d. Assumption vs. MCMC Draws (`main.typ:158–163`, `model_fep_graph.py:779–801,970–1017`):**
  - Eq. (`eq:edge-cov`) forms $\hat{\Sigma}_{\Delta,\text{IF}} = \sum_{m=1}^M \frac{1}{N_m(N_m-1)} \Psi_m \Psi_m^\top$, which is **only valid for i.i.d. draws**.
  - For autocorrelated MCMC/NUTS draws, the asymptotic covariance is the **long-run covariance** $\sum_{m=1}^M \frac{1}{N_m} \Gamma_m(0) + \sum_{\ell \neq 0} \Gamma_m(\ell)$, which requires a HAC / Newey–West / batch-means / multi-chain split estimator (or at minimum ESS-based inflation).
  - Tellingly, `estimate_edge_meng_wong` (`model_fep_graph.py:779–780`) defines `ess_ratio_i: float = 1.0, ess_ratio_j: float = 1.0`, but these arguments are **never passed** anywhere in the codebase, and `assemble_edge_covariance` has no autocorrelation correction at all. On realistic hierarchical models with lower NUTS ESS, $\hat{\Sigma}_\Delta$ will severely underestimate variance and inflate $Q_{\text{cycle}}$ and false holonomy alarms.

### 1.3 Theorem 2 (Generalized DiffNet GLS Optimality, `main.typ:167–180`)
- **Parts 1 & 2 (Gauss–Markov BLUE & Loewner dominance):** Mathematically sound for known $\Sigma_\Delta \succ 0$.
- **Part 3 (Feasible GLS asymptotic efficiency) — Three Technical Gaps:**
  1. **Scaling error:** $\Sigma_\Delta$ itself shrinks as $O(1/N)$, so $\hat{\Sigma}_\Delta \xrightarrow{p} 0$, not $\Sigma_\Delta \succ 0$. The theorem and proof must be stated for the *scaled* covariance $N \hat{\Sigma}_\Delta \xrightarrow{p} V_\Delta \succ 0$ (assuming $N_m / N \to \rho_m \in (0, 1)$), with $\epsilon = o(1/N)$. As written, adding fixed $\epsilon = 10^{-8} I$ in Eq. (`eq:edge-cov`) breaks consistency as $N \to \infty$.
  2. **Hidden hypothesis ($\alpha = o(1)$):** Theorem 2 Part 3 claims consistency via Eq. (`eq:edge-cov`), which fixes $\alpha = 0.08$, while the proof (`main.typ:179`) silently assumes $\alpha = o(1)$. With fixed $\alpha = 0.08$, $\hat{\Sigma}_\Delta$ is inconsistent for $\Sigma_\Delta$ and feasible GLS does **not** attain the Cramér–Rao bound!
  3. **Tier C SMC edges:** On Tier C edges, `v_extra` is estimated from $R = 4$ replicates (`df = 3`), which does not converge to the true variance as $N \to \infty$ unless $R \to \infty$. Theorem 2 should explicitly scope Part 3 to Tier A/B edges (or require $R \to \infty$).

### 1.4 Theorem 3 (Generalized Sherman–Morrison LOEO Blame, `main.typ:188–211`)
- **Parts 1–3 of Theorem 3:** Verified mathematically exact! In particular, profiling out $(z, \delta)$ in $(\hat{\Delta} - Bz - \delta e_k)^\top \Omega (\hat{\Delta} - Bz - \delta e_k)$ does yield the exact Schur-complement precision $(\Sigma_{-k,-k})^{-1}$ on $\hat{\Delta}_{-k}$, so $Q_{\text{cycle}} - Q_{\text{cycle}}^{(-k)} = u_k^2 / (M_\Omega)_{kk}$ holds even for non-diagonal $\Omega$.
- **Flaw in Post-Theorem Combined Blame Score (`main.typ:211`, `model_fep_graph.py:1020–1038`):**
  1. **Broken independence on Tier A/B audits:** The orthogonality proof (`main.typ:139–144`) holds *only* for Tier C Bidirectional SMC where $\hat{\Delta}_e$ is the exact inverse-variance average of independent forward/reverse SMC runs. In the fault-localization experiment (`run_bench.py:551–573,659–670`), $z_k^{\text{bi}}$ is computed via forward/reverse Direct IS on the **same `exec_draws`** used by the graph's Meng-Wong BAR edges, so $t_k^{\text{blame}}$ and $z_k^{\text{bi}}$ are **not independent**.
  2. **Post-selection null violation:** Auditing only the top-3 LOEO suspects conditioned on $\max_C h_C > \tau_{\text{hol}}$ invalidates the marginal $|\mathcal{N}(0,1)|$ null of $t_k^{\text{blame}}$, so $S_k = (t_k^{\text{blame}})^2 + (z_k^{\text{bi}})^2 \not\sim \chi^2_2$ on audited suspects.
  3. **Heavy tails of $z_e^{\text{bi}}$ under $R = 4$ replicates (`main.typ:133–144`):** With $R = 4$ replicates per direction, $\hat{v}_{i\to j}$ and $\hat{v}_{j\to i}$ each have only $3$ degrees of freedom. Under $H_0$, $z_e^{\text{bi}}$ follows a Welch–Satterthwaite $|t_\nu|$ distribution with $\nu \in [3, 6]$, **not** $|\mathcal{N}(0,1)|$. At threshold $3.0$, $P(|t_3| > 3.0) \approx 5.8\%$ per edge (21$\times$ higher than the Gaussian $0.27\%$). Moreover, random inverse-variance weights $w_{\text{fwd}} = 1/\hat{v}_{i\to j}$ break exact finite-sample orthogonality.

### 1.5 Theorem 4 (Two-Phase Zero Adaptive-Bias Leakage, `main.typ:225–231`)
- **Code violation in incremental attachment (`model_fep_graph.py:1543–1580`):** During Phase 1 holonomy refinement of newly attached edges, line 1546 sets `pilot_combined_ests = list(state.estimates) + new_pilot_ests`, where `state.estimates` are **Phase 2 execution estimates** from `exec_key`/`exec_draws`. Thus the frozen plan $\Pi_{M+1}$ for the new edges depends on Phase 2 execution noise of cached edges, violating $\kappa_{\text{plan}} \perp \kappa_{\text{exec}}$ and contradicting `main.typ:238`.
- **Finite-sample unbiasedness caveat (`main.typ:226`):** The parenthetical *"and $\mathbb{E}[\hat{z}_{\text{rel}}^{(2)} \mid \Pi] = P_{\mathbf{1}^\perp} z_{\text{true}}$ for fixed weights"* does not apply to any of the paper's actual estimators: Direct IS, Meng-Wong BAR, and `logsumexp`-pooled Tier C SMC are all biased on the $\log Z$ scale in finite $N$ (by Jensen's inequality), and Generalized GLS uses data-dependent $\hat{\Omega}$. Keep only asymptotic consistency (or explicitly clarify that finite-sample unbiasedness is an idealized assumption).

---

## 2. Audit of Claims vs. Exact Numbers, Tables, JSONs, and Code

| Location | Claim in Manuscript | Ground Truth in Data / Code | Assessment |
| :--- | :--- | :--- | :--- |
| `main.typ:37` vs. `main.typ:272` | Line 37: *"reaching $|\rho| \approx 0.80$ to $0.86$ in practice"*. Line 272: *"reach $|\rho| \approx 0.79$ to $0.84$"*. | `bench_results.csv`: range across all 9 runs is `0.7897` to `0.8346` (`0.79`–`0.83`). Never reaches `0.86`. | **Direct inconsistency** between Intro and Section 4.2 / data. |
| `main.typ:272` vs. `tab1_benchmark.typ` | Highlights Gen. GLS over Diag. GLS on $\chi^2/\text{df}$ ($N=512, 1024$), TVD ($N=256, 512$), and RMSE SD ($N=256$). | In `tab1_benchmark.typ` & `bench_summary.json`: Gen. GLS has **worse RMSE** at $N=512$ (`0.0598` vs. `0.0512`) and $N=1024$ (`0.0242` vs. `0.0228`), **worse TVD** at $N=1024$ (`0.0020` vs. `0.0018`), and **worse $\chi^2/\text{df}$** at $N=256$ (`1.16` vs. `1.01`). Only 3 seeds! | **Severe cherry-picking.** Must report honestly and increase seeds to $\ge 20$. |
| `main.typ:246,270` vs. `tab1_benchmark.typ` | *"compare five methods head-to-head at matched total log-density evaluation budgets"* | `Independent Tempered SMC` uses `99,328` evals at $N=256$ and $N=512$ (vs. `39,808` and `69,632` for FEP) due to `max(64, ...)` clamping (`run_bench.py:1285`). `Spanning-Tree` uses 38–41% fewer evals (`23,424`–`82,603`). | **Inaccurate** budget-matching claim; also ignores free exact posterior draws given to FEP & Bridge. |
| `main.typ:244` vs. `run_bench.py:220–228` | *"shared 10-dimensional curved non-Gaussian latent block $u \in \mathbb{R}^{10}$ ... combined with $N_{\text{obs}}=120$ regression observations"* | $u$ does **not** enter the likelihood or interact with $\beta$ at all; `lp_u(u)` cancels to exact `0.0` on every FEP edge, and draws are exact i.i.d. (`sample_exact_posteriors`). | **Major undisclosed confound** that makes Table 1 artificially easy for FEP and artificially hard for baselines. |
| `bench_summary.json:61–65` | 3-tier router evaluated on 16-model benchmark (`main.typ:247`). | `"tier_c_smc": 0` across all 9 runs (`53` Tier A, `172` Tier B, `0` Tier C). | **Undisclosed:** Tier C is never exercised in the main benchmark. |
| `tab1_benchmark.typ` (`Time (s)`) | FEP Graph takes `6.05 s` ($N=256$), `2.59 s` ($N=512$), `3.16 s` ($N=1024$) vs. `0.15–0.59 s` for baselines. | `bench_results.csv`: $N=256$ seed 0 includes ~14.5 s of JAX JIT compilation (`15.70 s` vs. `0.97 s`, `1.49 s`), while baselines run in NumPy (`run_bench.py:286`). | **Misleading timing comparison** due to unexcluded JIT warmup. |
| `main.typ:292,304` vs. `run_bench.py:665–670` | Silent mode-drop stress test with bidirectional audit reaching 100% Top-1 ($\ge 1$ nat). | Bias `sign * mag` is manually added *only* to `delta` and `dfwd` (never `drev`), on a single edge, using Direct IS on the same `exec_draws`. Diag. vs. Gen. GLS Top-1 are identical at `0.5, 1.0, 2.0` nats (`75%, 75%, 83.3%`); all gain comes from 3/12 trials at `4.0` nats. | **Circular / weak validation** of mode-drop localization. |
| `main.typ:47,336` vs. `tab5_incremental_attachment.typ` | Incremental hot-reload achieves lower final RMSE (`0.0189` vs. `0.0372`) at 8.93$\times$ fewer evals. | Incremental graph accumulates **31 edges / 16 cycles** vs. **25 edges / 10 cycles** for Full Rebuild (`k_neighbors=3` vs. `extra_chords_ratio=0.6`), giving `M16_shifted_prior` higher degree. | **Unexplained structural confound**; `Cum. Evals` also excludes the $M=12$ base graph. |
| `main.typ:349` vs. `sota_posteriordb.json` | RMSE vs. SMC mean is `0.3323` nats, inside 1 SE of SMC 3-rep mean (`0.3574` nats); post-JIT `1.04 s`. | SMC 3-rep SD is `0.619` nats (max `1.08` nats), too noisy to validate `0.33`-nat agreement. Post-JIT FEP graph mean is `(1.026 + 1.042)/2 = 1.034` (`1.03 s`, minor). NUTS grad evals (`37,295`) are added 1-to-1 to scalar log-prob evals (`43,008`). | **Underpowered reference** & mixed grad/log-prob eval counting. |

*Note on verified numbers:* Pairwise BF RMSE ratios (6.4$\times$ at $N=1024$), TVD ratios (11$\times$–58$\times$), Tier C bidirectional RMSE reduction (45%, $6.37 \to 3.51$), bimodal overlap/RMSE gains (1.95$\times$–3.66$\times$, 3.25$\times$–4.53$\times$), incremental eval savings (8.93$\times$), and `posteriordb` SD ratio (13.5$\times$) and eval ratio (11.3$\times$) all match the underlying JSONs accurately.

---

## 3. Positioning vs. Chemistry FEP / DiffNet / CBayesMBAR and BlackJAX Adaptive SMC

1. **Unjustified "Sheaf Model Selection" Branding (`main.typ:41,63,361`):**
   - Cellular sheaves (Hansen & Ghrist 2019) are mentioned in one sentence in Related Work and never used anywhere in the math. There are no restriction maps, no sheaf coboundary operator, and no sheaf Laplacian—$L_\Omega = B^\top \Omega B$ is an ordinary weighted scalar graph Laplacian on $\mathbb{R}^M$. Drop the "Sheaf Model Selection" name (or actually formulate and use sheaf-theoretic machinery); as written, it reads like buzzword inflation.
2. **Incomplete Positioning vs. MBAR / CBayesMBAR / Reverse Logistic Regression:**
   - Section 2.2 contrasts the method with pairwise alchemical DiffNet (where edges are independent), but gives only a passing mention to MBAR (Shirts & Chodera 2008) and `CBayesMBAR` (Ding & Drohan 2024b), and omits Geyer (1994) / Kong et al. (2003) / Tan (2004). MBAR *already* captures exact cross-state covariance when samples are shared across states on a common space. The true novelty boundary should be stated sharply: (i) local dimension-lifting bridges avoid a global $\prod_m \Theta_m$ product space required by MBAR/Carlin–Chib, (ii) empirical IF covariance recovers MBAR-like shared-node correlation *within* a sparse trans-dimensional graph, and (iii) generalized Sherman–Morrison LOEO + bidirectional SMC audits provide trans-dimensional fault localization.
3. **Unfair / Incomplete Baselines:**
   - **Independent Bridge Sampling (`run_bench.py:301–349`):** Uses a plain Gaussian proposal, ignoring Gronau et al. (2020)'s `warp3` proposal specifically designed for skewed/curved posteriors, and ignores Student-$t$ or normalizing-flow proposals.
   - **BlackJAX Adaptive SMC (`run_sota_posteriordb.py:115–192`):** Uses a **random-walk Metropolis (RMH)** rejuvenation kernel with a $\mathcal{N}(0, 3^2)$ reference instead of BlackJAX's gradient-based HMC/NUTS rejuvenation kernel (while giving FEP Graph BlackJAX NUTS!). At minimum, acknowledge this asymmetry or benchmark against HMC-rejuvenated SMC and compute a high-precision ground truth (e.g., 16k particles or 20 replicates) for `posteriordb`.
   - **Missing MCMC-derived baseline in Table 1:** Because Table 1 gives FEP free exact i.i.d. draws while forcing `Independent Tempered SMC` to sample from scratch, the comparison is fundamentally asymmetric. Either include NUTS/MCMC draw-generation cost in FEP and Bridge, or evaluate a coupled hierarchical model where all methods start from the same MCMC draws (or same total wall-clock/eval budget from scratch).

---

## 4. Presentation, Self-Containment, and Prose

1. **Missing Abstract:** `main.typ` jumps directly from metadata into `= Introduction` with no abstract.
2. **Undefined Notation & Symbols:**
   - $P_{\mathbf{1}^\perp}$ (`main.typ:226`) is never defined.
   - $H_{kk}$ (`main.typ:200,208`) is used without defining the hat matrix $H = W_E^{1/2} B L_{W_E}^+ B^\top W_E^{1/2}$.
   - $s_1, s_2$ (`main.typ:152`) are used without defining $s_1 = N_i/(N_i+N_j), s_2 = N_j/(N_i+N_j)$.
   - $I_{ij}$ (`main.typ:47,132,220,312`) is never defined mathematically (it is $\frac{1}{2}(\bar{f}_1 + \bar{f}_2)$ in `model_fep_graph.py:787`).
3. **Algorithm 1 vs. Section 3.1 / Code Disconnect:** Algorithm 1 (`main.typ:217–223`) only fits unimodal `ConditionalStudentT` (`@eq:cond-student-t`), never mentioning `ConditionalMixStudentT` (`@eq:cond-mix-t`), and `plan_and_refine_fep_graph` (`model_fep_graph.py:1275`) cannot even invoke `ConditionalMixStudentT`. Explain clearly when/how the mixture pseudo-prior is integrated into the pipeline.
4. **Raw Typst / Code Identifiers in Tables:** `tab2_fault_localization.typ`, `tab3_tier_c_bidirectional.typ`, and `tab6_sota_posteriordb.typ` print raw ASCII strings (`Med. Max h_C`, `Med. z_bi`, `Alarm (z_bi>3)`, `M03_x1_x2->M06_x12_int`, `Max h_C`) instead of properly typeset math.
5. **Insufficient Seed Count:** Using only **3 seeds** in Tables 1, 5, and 6 makes cross-seed SDs and $\chi^2/\text{df}$ means statistically unreliable (e.g., $\chi^2/\text{df}$ at $N=1024$ has seeds `0.10, 0.74, 0.77`).
6. **Self-Containment of Section 4.1:** Specify the exact data-generating process, $\sigma_y = 0.85$, pilot vs. execution draw counts (`max(192, N/2)` vs. `N`), and exact prior/likelihood definitions (or include a concise model-family table in an appendix).

---

## 5. Prioritized Action Items

### Must-Fix (Blocking for Acceptance)
1. **Replace or augment the decoupled 10D Rosenbrock benchmark (`run_bench.py:220–228`, `main.typ:244`):** Couple the shared non-Gaussian latent block $u$ to the likelihood/regression parameters (e.g., hierarchical random effects or nonlinear latent covariates) so $u$ does not cancel identically to zero on every edge, and make the budget comparison fair (either run MCMC/NUTS for all draw-based methods and count those evaluations, or clearly separate post-MCMC bridge cost from from-scratch SMC cost).
2. **Fix the Theorem 4 violation in `attach_model_to_fep_graph` (`model_fep_graph.py:1546`, `main.typ:238`):** Cache `pilot_estimates` inside `FEPGraphState` and use *only* `pilot_estimates` (never Phase 2 `state.estimates`) during Phase 1 holonomy refinement of attached edges.
3. **Stop cherry-picking Gen. GLS vs. Diag. GLS and scale up seeds (`main.typ:272`, `tab1_benchmark.typ`, `run_bench.py:1115`):** Increase the benchmark from 3 seeds to at least 20 seeds; report honestly when Diag. GLS matches or beats Gen. GLS on RMSE/TVD in finite samples (and explain why: $25\times 25$ covariance estimation noise + fixed $\alpha=0.08$ shrinkage vs. improved $\chi^2$ calibration and LOEO blame).
4. **Fix mathematical gaps in Theorems 2–4 & Eq. (`eq:cond-student-t`):**
   - `main.typ:105`: Update $\hat{\Sigma}_{P|S}$ to match the residual covariance implemented in `model_fep_graph.py:201–203`.
   - `main.typ:167–180`: Restate Theorem 2 Part 3 in terms of $N \hat{\Sigma}_\Delta \xrightarrow{p} V_\Delta \succ 0$ with $\alpha = o(1)$, $\epsilon = o(1/N)$, and scope it to Tier A/B edges (or $R \to \infty$).
   - `main.typ:158–163`: Explicitly state the i.i.d. draw assumption for Eq. (`eq:edge-cov`) and either implement an MCMC-aware HAC/ESS covariance correction or clearly qualify the MCMC regime.
   - `main.typ:133–144,211`: Acknowledge that $z_e^{\text{bi}}$ with $R=4$ replicates has heavy $t_\nu$ ($\nu \in [3,6]$) tails rather than $|\mathcal{N}(0,1)|$, and remove the invalid claim that post-hoc Direct IS audits reusing `exec_draws` on top-3 LOEO suspects yield an exact $\chi^2_2$ null.
   - `main.typ:226`: Remove or qualify the finite-sample unbiasedness parenthetical in Theorem 4.
5. **Run a genuine mode-drop stress test (`run_bench.py:576–733`, `main.typ:290–305`):** In addition to single-edge synthetic bias injection, test an actual **vertex-level** silent mode drop (e.g., truncating one mode of a bimodal model's draws) so all incident edges are corrupted realistically, and disclose the exact forward-only injection mechanism used in the single-edge stress test.
6. **Obtain a high-precision reference on `posteriordb` (`run_sota_posteriordb.py`, `main.typ:338–350`):** Run a high-accuracy ground-truth reference (e.g., 16k-particle SMC or 20+ replicates, ideally with HMC rejuvenation) so `rmse_vs_ref` is meaningful to $<0.02$ nats instead of being swamped by $0.62$-nat SMC noise.

### Should-Fix (Substantially Strengthens Paper)
1. **Resolve the incremental attachment confound (`main.typ:322–337`, `run_bench.py:909–999`):** Explain why Incremental Hot-Reload beats Full Rebuild in RMSE (31 edges / 16 cycles vs. 25 edges / 10 cycles), and add a matched-edge-count comparison; clarify in Table 5 that `Cum. Evals` excludes the $M=12$ base build.
2. **Fix JIT-contaminated timings (`tab1_benchmark.typ`, `run_bench.py:1127`):** Warm up JAX JIT before timing (or report both cold-start and steady-state post-JIT wall times consistently across all tables).
3. **Drop or substantiate "Sheaf Model Selection" (`main.typ:41,63,361`):** Remove the sheaf branding unless sheaf-theoretic operators are actually used; sharpen positioning against MBAR / `CBayesMBAR` / Geyer (1994) / Kong et al. (2003).
4. **Strengthen Independent Bridge Sampling baseline (`run_bench.py:301–349`):** Add a Student-$t$ or `warp3` proposal baseline alongside the Gaussian proposal so the Table 1 gain isn't solely attributable to Gaussian tail mismatch on a decoupled Rosenbrock.
5. **Disclose zero Tier C triggers in Table 1 (`main.typ:270`, `bench_summary.json:64`):** Explicitly note that all 225 edges across Table 1 routed to Tier A/B (`0` Tier C), motivating why Section 4.3 tests Tier C directly.
6. **Separate NUTS gradient evals from scalar log-prob evals (`main.typ:349`, `tab6_sota_posteriordb.typ`):** Report gradient evals and log-prob evals separately rather than summing them 1-to-1.

### Minor (Polish & Self-Containment)
1. **Add an Abstract** to `main.typ`.
2. **Fix the $|\rho|$ discrepancy:** Reconcile `0.80 to 0.86` (`main.typ:37`) with `0.79 to 0.84` (`main.typ:272`) and the actual range `0.79 to 0.83` (`bench_results.csv`).
3. **Define all symbols before use:** $P_{\mathbf{1}^\perp}$ (`main.typ:226`), $H_{kk}$ (`main.typ:200`), $s_1, s_2$ (`main.typ:152`), and $I_{ij}$ (`main.typ:47,132`).
4. **Fix raw ASCII math in tables:** Typeset $h_C$, $z_e^{\text{bi}}$, and $\to$ properly in `tab2`, `tab3`, and `tab6`.
5. **Reconcile Algorithm 1 with `ConditionalMixStudentT` (`main.typ:217–223`):** Mention how/when multimodal pseudo-priors are selected in Phase 1 (and expose `n_mix_components` in `plan_and_refine_fep_graph`).
6. **Fix minor rounding in `main.typ:349`:** Post-JIT FEP graph time is `1.03 s` (mean of `1.026 s` and `1.042 s`), and TVD reduction at $N=512$ (`main.typ:272`) is `18%` (`0.001475 -> 0.001210`), not `20%`.
