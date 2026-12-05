# Adversarial Peer Review (Reviewer #2): Jet-Sheaf Atlas

**Manuscript:** `papers/01-jet-sheaf-atlas/manuscript/main.typ`
**Code & Artifacts Audited:** `code/python/jet_sheaf_atlas.py`, `code/python/run_bench.py`, `code/python/run_sota_posteriordb.py`, `results/bench_summary.json`, `results/sota_posteriordb.json`, `results/tables/tab1_main_benchmark.typ`–`tab4_sota_posteriordb.typ`
**Overall Recommendation:** **Reject / Major Revision** (Strong core primitive in log-radius fourth-order jet collapse and clean two-phase unbiasedness, but undermined by a strawman multimodal Laplace baseline, an unacknowledged ablation reversal on Neal's funnel and Rosenbrock, un-warmed JIT timing contamination, missing mathematical conditions/definitions, and an over-claimed cellular sheaf framing.)

---

## Executive Summary

The paper proposes **Jet-Sheaf Atlas**, a normalizing-flow-free importance sampling engine combining (i) a smooth partition-of-unity (PoU) decomposition over locally discovered charts, (ii) fourth-order Taylor-mode AD (`jax.experimental.jet`) in unconstrained log-radius coordinates $s = \log r$ to fit a closed-form sinh-arcsinh (SAS) Student-$t$ radial proposal per ray with RQMC-ACG directions, and (iii) Meng-Wong bridge cocycles with a graph-Laplacian synchronization step and Phase 1 chart spawning/splitting.

The **log-radius fourth-order jet collapse** (`fit_ray_sas_t`) and the **strict two-phase plan/execute key separation** (`plan_atlas` $\to$ `FrozenAtlas` $\to$ `execute_frozen_atlas`) are genuinely clean, well-engineered ideas that deliver strong heavy-tail performance (93.1% ESS on 10D Student-$t$ with $\nu=2.5$). However, a close mathematical and empirical audit reveals **five major flaws** that prevent acceptance in its current form:

1. **Strawman multimodal baseline:** The headline claim of removing the $-\log M$ bias of `Flat Multi-Path Laplace` on separated GMMs rests on an artificially crippled Laplace estimator that uses $1/M$ extended-space weights instead of evaluating its own closed-form Gaussian mixture denominator $q_{\text{mix}}(\theta) = \frac{1}{M}\sum_j q_j(\theta)$—even though Jet-Sheaf PoU already pays the exact same $O(M d^2)$ quadratic-form cost to evaluate $\rho_k(\theta)$.
2. **Unacknowledged ablation failure on curved targets:** On the only two benchmarks where Cech-nerve synchronization, ridge-chain spawning, holonomy splitting, and ACG tilting actually activate (`neals_funnel_10d` and `rosenbrock_10d`), full `Jet-Sheaf (PoU)` **underperforms** the stripped-down `Jet-Sheaf (Iso PoU)` ablation on ESS and Pareto $\hat{k}$ (and on Neal's funnel, even underperforms `Single-Origin Jet (M=1)` while **tripling** nerve holonomy from $2.30$ to $7.72$). The prose selectively frames these numbers as improvements.
3. **Unmatched budgets, hidden planning latency, and JIT timing bugs:** Phase 0+1 discards thousands of target evaluations, 32 L-BFGS-B runs, and dense $d \times d$ `jax.hessian` calls. Table 1 and the abstract report only Phase 2 execution time (`0.07 s` on 100D Gaussian vs. `5.93 s` wall time), while `run_bench.py` fails to warm up `Jet-Sheaf (MIS)` and `Flat Multi-Path Laplace`, contaminating their `Exec (s)` with XLA compilation time. Moreover, the T4 GPU numbers in Section 4.3 have no backing script or JSON artifact in the repository.
4. **Mathematical gaps and imprecise claims:** The SAS curvature-matching claim (line 113) fails for $\epsilon \neq 0$; Theorem 1 only proves a per-ray bound without uniformity over $u \in S^{d-1}$; Theorem 2 proves single-draw i.i.d. Rao-Blackwell variance reduction, which does not automatically extend to the stratified + RQMC + antithetic estimator actually used in Phase 2; $v_{ij}$ in Eqs. (13)–(14) is never defined; and `_allocate_exact_ray_counts` produces non-power-of-2 Sobol counts while silently suppressing SciPy's balance warning.
5. **Over-claimed cellular sheaf machinery:** On 4 of the 6 main benchmarks (and 2 of 3 `posteriordb` models), the Cech nerve has **zero edges and zero triangles**; where it is non-empty, all restriction maps are the identity on $\mathbb{R}$, reducing the "sheaf Laplacian" to standard Tikhonov-regularized pairwise-difference least squares on a graph.

---

## 1. Mathematical Soundness Audit

### 1.1 Proposition 1 (PoU Decomposition & Extended-Space Unbiasedness, `main.typ:67–78`)
- **Status:** Mostly sound, minor measure-theoretic imprecision.
- **Details:**
  - The statement says "for every integrable test function $f$" without specifying the measure (must be $f \in L^1(\tilde p \, d\theta)$).
  - For general signed $f \in L^1(\tilde p \, d\theta)$, exchanging sum and integral uses **Fubini's theorem** (justified since $\sum_k \int \rho_k \tilde p |f| = \int \tilde p |f| < \infty$), not Tonelli's theorem (which applies to nonnegative integrands).
  - Proposition 1 assumes $q_k(\theta)$ has "full support on $\mathbb{R}^d$", whereas Eq. (3) parameterizes $\mathbb{R}^d \setminus \{\mu_k\}$. Because $\{\mu_k\}$ has Lebesgue measure zero, the integral is unaffected, but the statement should say "full support almost everywhere on $\mathbb{R}^d$".

### 1.2 Proposition 2 & Eq. (4)–(5) (ACG Density & Normalization, `main.typ:88–101`)
- **Status:** Exact. The polar change-of-variables derivation $t = \frac{1}{2} r^2 (u^T \Lambda_k^{-1} u)$ gives $q_{k,\text{ang}}(u) = \Omega_d^{-1} |\det \Lambda_k|^{-1/2} (u^T \Lambda_k^{-1} u)^{-d/2}$, matching `acg_log_density` (`jet_sheaf_atlas.py:63–77`).
- **Code discrepancy (minor):** `_generate_rqmc_normals_np` (`jet_sheaf_atlas.py:242`) clips Sobol uniforms to `[1e-12, 1 - 1e-12]`, truncating Gaussian marginals at $\pm 7.03$. Practically negligible ($O(d \cdot 10^{-12})$), though strictly speaking it perturbs the "exact marginal $\mathcal{N}(0, I_d)$" claim.

### 1.3 SAS-Student-$t$ Curvature Matching & Jet Evaluation (`main.typ:106–116`, `jet_sheaf_atlas.py:166–209`)
- **Status:** **Incorrect mathematical claim for $\epsilon \neq 0$** (does not break normalization/unbiasedness, but breaks the stated derivation).
- **Exact calculation:** From Eq. (11), letting $y = (s - s_{\text{loc}})/\tau$ and $\xi = \sinh(\delta \operatorname{arcsinh}(y) - \epsilon)$, at $\xi = 0$ we have $y_0 = \sinh(\epsilon/\delta)$ and $\xi'(y_0) = \delta / \cosh(\epsilon/\delta)$. Differentiating $\log q_{k,\text{rad}}(s \mid u)$ twice with respect to $s$ at $\xi = 0$ ($s = s^*$) yields:
  $$\left.\frac{\partial^2 \log q_{k,\text{rad}}(s \mid u)}{\partial s^2}\right|_{s = s^*} = -\frac{1}{\tau^2}\left(\frac{\delta^2}{\eta \cosh^2(\epsilon/\delta)} + \frac{1 - \sinh^2(\epsilon/\delta)}{\cosh^4(\epsilon/\delta)}\right).$$
  Only when **$\epsilon = 0$** does this reduce to $-\frac{1 + \delta^2/\eta}{\tau^2} = -\frac{\kappa_2}{\beta_{\text{infl}}^2}$. When $\epsilon \neq 0$, the curvature at $s^*$ does **not** match $-\kappa_2 / \beta_{\text{infl}}^2$ (in fact, at the allowed clamp $|\epsilon/\delta| = 0.90/0.90 = 1$, $\sinh(1) \approx 1.175 > 1$, so the $-\frac{1}{2}\log(1+y^2)$ term turns convex!). Furthermore, even for $\epsilon = 0$, the curvature is scaled by $\beta_{\text{infl}}^{-2}$, not $\beta_{\text{infl}}^{-1}$.
- **Code vs. notation mismatch:** In `fit_ray_sas_t` (`jet_sheaf_atlas.py:199`), `(h1, h2, h3, h4)` are evaluated at $s_1$ *before* the second Halley polish step produces `s_star`, whereas `main.typ:108` writes $h_2^*, h_3^*, h_4^*$ as if evaluated at $s^*(u)$. This is valid for exactness, but the text should accurately describe the 2-call procedure.

### 1.4 Theorem 1 (Heavy-Tail Dominance in Log-Radius Coordinates, `main.typ:118–133`)
- **Status:** **Incomplete for global finite variance** (proves only a per-ray bound, not uniform over $u \in S^{d-1}$).
- **Details:** The asymptotic tail check $q_{k,\text{rad}}(s \mid u) \asymp |s|^{-(\eta\delta + 1)}$ vs. $\exp(h_{k,u}(s)) = O(e^{-\nu s})$ ($s \to +\infty$) and $O(e^{ds})$ ($s \to -\infty$) is algebraically correct for fixed $u \in S^{d-1}$. However, a pointwise-in-$u$ bound $\sup_s \frac{\exp(h_{k,u}(s))}{q_{k,\text{rad}}(s \mid u)} = M(u) < \infty$ does **not** imply global uniform boundedness $\sup_{\theta \in \mathbb{R}^d} w_{\text{PoU}}(k, \theta) < \infty$ or finite global IS variance unless $M(u)$ is uniformly bounded over $u \in S^{d-1}$.
- **How to fix:** The code *already* enforces compact bounds $s^* \in [-10, 10]$, $\kappa_2 \in [\kappa_{\min}, 10^6]$, $\delta \in [0.90, 1.40]$, $\epsilon \in [-0.90, 0.90]$, and $c_u = \|L_k u\|_2 \ge \sigma_{\min}(L_k) > 0$, plus Proposition 2 gives $q_{k,\text{ang}}(u) \ge c_{\min} > 0$. Explicitly incorporating these uniform bounds into Theorem 1 turns the per-ray bound into a genuine global bound $\sup_{\theta \in \mathbb{R}^d} w_{\text{PoU}}(k, \theta) < \infty$.

### 1.5 Proposition 3 (Cocycle Identity & Sheaf Laplacian, `main.typ:139–163`)
- **Status:** Algebraically correct, **missing definition of $v_{ij}$**, and **over-claimed sheaf framing**.
- **Details:**
  - The Meng-Wong cocycle identity and the overflow-safe log-space implementation (`jet_sheaf_atlas.py:468–483`) match exactly.
  - The unary delta-method variance $v_k = \max(1/\text{ESS}_k - 1/N_0, 10^{-4})$ is mathematically sound for i.i.d. pilot draws (noting that pilot draws are actually antithetic/RQMC, so it is a heuristic variance proxy).
  - **Missing definition:** $v_{ij}$ appears in Eqs. (13) and (14) (`main.typ:143–146`) and in the proof of Proposition 3 (`main.typ:159–160`), yet is **never defined anywhere in the manuscript**. The code (`jet_sheaf_atlas.py:484–486`) computes $v_{ij} = \max(v_i + v_j, 10^{-4})$ with $v_i = \sum_n \bar w_{i,n}^2 (f_{i,n} - I_{ij})^2 / I_{ij}^2$. Because $h_{\text{nerve}}$ depends directly on $v_{ij}$, its formula must be stated in the paper.
  - **Sheaf framing:** Because every stalk is $\mathbb{R}$ and every restriction map is the identity $\mathrm{id}_{\mathbb{R}}$, $B^T W_E B$ is simply a weighted graph Laplacian (constant sheaf), and Eq. (13) is standard Tikhonov-regularized pairwise-difference least squares (a Gaussian MRF / Hodge-0 solver). Claiming cellular sheaf machinery here adds terminological weight without non-trivial sheaf structure (e.g., non-identity restriction maps or connection Laplacians).

### 1.6 Theorem 2 (Rao-Blackwellized Balance Heuristic, `main.typ:178–187`)
- **Status:** Correct for a single draw $(k, \theta) \sim Q$, **gap in connecting to the actual Phase 2 estimator**.
- **Details:** The law-of-total-variance proof for a single draw $(k, \theta) \sim Q$ is valid. However, Phase 2 (`execute_frozen_atlas`) does **not** draw i.i.d. from $Q$: it uses (a) deterministic stratified chart counts $R_k = \tilde\pi_k R_{\text{tot}}$, (b) RQMC Sobol rays within each chart, and (c) antithetic radial pairs sharing each ray. Single-draw Rao-Blackwellization under $Q$ does not automatically guarantee $\operatorname{Var}(\hat Z_{\text{MIS}}) \le \operatorname{Var}(\hat Z_{\text{PoU}})$ under stratified + correlated sampling (see Owen & Zhou 2000; Elvira et al. 2019). The paper must explicitly state that Theorem 2 applies to single-draw / i.i.d. variance under $Q$, not necessarily to the stratified RQMC estimator.

### 1.7 Proposition 4 (Zero Adaptive Bias) & Non-Power-of-2 Sobol Counts (`main.typ:189–196`, `jet_sheaf_atlas.py:238–251, 1150–1164`)
- **Status:** Unbiasedness proof is valid (up to the $10^{-12}$ Sobol clip), **but RQMC rate claim is undermined in code**.
- **Details:** Owen scrambling preserves $\text{Uniform}((0,1)^d)$ marginals for arbitrary $R_k$, so $\mathbb{E}[\hat Z \mid \mathcal{A}] = Z$ holds by linearity of expectation. However, `_allocate_exact_ray_counts` (`jet_sheaf_atlas.py:1150–1164`) produces arbitrary non-power-of-2 integers $R_k$ whenever $M > 1$ with unequal weights, and `_generate_rqmc_normals_np` (`jet_sheaf_atlas.py:238–239`) explicitly **suppresses SciPy's `UserWarning`** about Sobol balance properties requiring $R_k = 2^m$. Thus, the paper's claim of reducing angular variance "from $O(R^{-1/2})$ toward $O(R^{-1})$" (`main.typ:88`) is compromised on multi-chart targets whenever $R_k$ is not a power of 2.

---

## 2. Claims vs. Exact Numbers in Tables and JSONs

### 2.1 Critical Contradiction: Curved-Ridge Ablation Reversal (`main.typ:274` vs. `tab1` & `bench_summary.json`)

The manuscript (`main.typ:274`) claims:
> *"On `neals_funnel_10d`, pairing pilot-residual ridge-chain spawning ($2.4$ spawned charts/seed) and holonomy splitting ($1.0$ split/seed, $M = 6.0 \to 9.4$) with ACG tilting and RQMC rays **lifts PoU ESS to $5.5\% \pm 2.6\%$ and lowers Pareto $\hat{k}$ to $0.62 \pm 0.30$**..."*

Checking `bench_summary.json` (`lines 746–929`) and `tab1_main_benchmark.typ` (`lines 35–39`) reveals the **exact opposite** relative to the paired ablation `Jet-Sheaf (Iso PoU)` (which disables spawning, splitting, ACG, and RQMC) and even relative to `Single-Origin Jet (M=1)`:

| Method (`neals_funnel_10d`, 5 seeds) | $M$ | ESS (%) | $|\log \hat Z|$ err | SWD | Pareto $\hat{k}$ | Holonomy $h_{\text{nerve}}$ |
|---|---:|---:|---:|---:|---:|---:|
| **Jet-Sheaf (PoU)** [Full] | 9.4 | **5.5 ± 2.6** | **0.768 ± 0.280** | 10.71 ± 1.73 | **0.62 ± 0.30** | **7.72 ± 1.93** |
| **Jet-Sheaf (Iso PoU)** [Ablation] | 6.0 | **8.2 ± 5.9** | **0.580 ± 0.230** | 10.97 ± 0.37 | **0.56 ± 0.31** | **2.30 ± 1.05** |
| **Single-Origin Jet (M=1)** | 1.0 | **6.5 ± 2.8** | **0.722 ± 0.329** | 11.10 ± 0.34 | **0.53 ± 0.32** | 0.00 ± 0.00 |
| **Jet-Sheaf (MIS)** [Full] | 9.4 | 9.4 ± 3.3 | 0.611 ± 0.292 | 10.30 ± 1.43 | 0.45 ± 0.18 | 7.72 ± 1.93 |

- Full `Jet-Sheaf (PoU)` is **worse than `Iso PoU`** on ESS ($5.5\%$ vs. $8.2\%$), $|\log \hat Z|$ error ($0.768$ vs. $0.580$), and Pareto $\hat{k}$ ($0.62$ vs. $0.56$), and **worse than `Single-Origin Jet (M=1)`** on all three metrics!
- Even more strikingly, Phase 1 ridge-chain spawning + holonomy splitting **more than triples** the nerve holonomy on Neal's funnel: from $2.30 \pm 1.05$ (`Iso PoU`) to $7.72 \pm 1.93$ (full `PoU`/`MIS`)!
- On `rosenbrock_10d`, full `Jet-Sheaf (PoU)` likewise has **lower ESS** ($0.6\%$ vs. $1.0\%$), **higher SWD** ($1.66$ vs. $1.55$), and **higher Pareto $\hat{k}$** ($1.62$ vs. $1.40$) than `Iso PoU`, with only a statistically noisy reduction in $|\log \hat Z|$ error ($2.69 \pm 0.87$ vs. $3.20 \pm 0.95$).
- In `sota_posteriordb.json` (3 seeds `0..2`), `Jet-Sheaf (MIS)` on `neals_funnel_10d` yields $\hat{k} = 0.64 \pm 0.25$ and $|\log \hat Z| = 0.774 \pm 0.278$, showing that the headline "finite-variance regime ($\hat{k} = 0.45 < 0.5$)" is sensitive to seed selection (2 of the 5 seeds pulled the mean below 0.5).

### 2.2 Selective Latency Reporting & Missing GPU Artifacts
- **Abstract (`main.typ:11`) & Section 4.1 (`main.typ:258`):** Reports "`89.7%` ESS with `0.006` error on a 100D ill-conditioned Gaussian in `0.07` s." In `bench_summary.json:612, 648`, `0.07 s` is **Phase 2 execution time only** (`exec_time_sec = 0.069 s`), whereas total `wall_time_sec` is **`5.93 ± 0.47 s`** (85× slower due to Stage 0 L-BFGS-B + 100D `jax.hessian`!). Similarly, Rosenbrock `exec_time_sec` is `0.03 s` vs. `wall_time_sec = 3.01 ± 2.13 s`. Table 1 reports only `Exec (s)` and omits `Wall (s)` entirely.
- **Unbacked GPU throughput numbers (`main.typ:291`):** The NVIDIA T4 GPU benchmark paragraph reports exact ESS/s and wall times (`28,679 ESS/s`, `0.033 s`, etc.), yet there is **no GPU benchmark script and no GPU JSON/CSV file** anywhere in `papers/01-jet-sheaf-atlas/`. Every number in a quantitative paper must be backed by reproducible code and logged artifacts.

### 2.3 Other Numerical Cross-Checks
- All other reported means and SDs in `main.typ` match `tab1`–`tab4`, `bench_summary.json`, and `sota_posteriordb.json` to rounding precision.
- **Minor omission on `ill_cond_gaussian_100d` (`main.typ:258`):** The prose highlights Jet-Sheaf's `89.7%` ESS and `0.006` error without mentioning that `Flat Multi-Path Laplace` achieves **`100.0%` ESS, `0.000` error, and `0.23` SWD** (vs. Jet-Sheaf's `0.29`) on the same target.
- **Minor quirk in `tab4_sota_posteriordb.typ:10–11`:** On `student_t_10d` ($M=1$), `Jet-Sheaf (PoU)` and `Jet-Sheaf (MIS)` have identical draws/weights (`run_sota_posteriordb.py:150`), yet Table 4 reports SWD `0.85 ± 0.06` vs. `0.87 ± 0.09` because `run_sota_posteriordb.py:209` advances the same `rng_eval` during systematic resampling.
- **`tab3_cech_nerve.typ` provenance:** `Edges` (`12.4`, `35.0`) and `Tri.` (`16.0`, `79.4`) are present in `bench_results.csv` but omitted from `bench_summary.json` (`run_bench.py:446–458`).

---

## 3. Experimental Fairness & Caveats

1. **Strawman `Flat Multi-Path Laplace` baseline on separated mixtures (`run_bench.py:74–111`):**
   `_run_flat_multipath_laplace` computes extended-space $1/M$ weights $w(k, \theta) = \tilde p(\theta) / q_k(\theta)$, which deterministically yields $\log \hat Z \approx -\log M$ on well-separated mixtures (`1.386` for $M=4$, `2.079` for $M=8$). Yet evaluating the exact Gaussian mixture denominator $q_{\text{mix}}(\theta) = \frac{1}{M}\sum_{j=1}^M \mathcal{N}(\theta \mid \mu_j, \Sigma_j)$ costs the **exact same $O(M d^2)$ quadratic forms** that Jet-Sheaf PoU already computes for $\rho_k(\theta)$ (with zero extra target evaluations), and would achieve **100% ESS and $0.000$ $|\log \hat Z|$ error** on `gmm_4mode_10d`, `gmm_8mode_20d`, and `ill_cond_gaussian_100d`! Similarly, a simple **Student-$t$ Laplace Mixture IS** baseline ($q_{\text{mix}}(\theta) = \frac{1}{M}\sum_j t_\eta(\theta \mid \mu_j, \Sigma_j)$) is missing and would likely solve 4 of the 6 benchmarks at a fraction of the complexity.
2. **Unmatched target-evaluation budgets & initialization asymmetry:**
   - The paper claims a "matched Phase 2 budget of $N = 1,024$ exact draws" (`main.typ:221`), ignoring Phase 0+1 cost: up to 32 L-BFGS-B runs (up to 100 iterations each), dense `jax.hessian` calls at every candidate/spawned/split chart, 768 defensive $t_{1.5}$ probe evaluations, and up to 6 rounds of $32 \times M$ pilot rays (each doing 2 fourth-order jets + 4 target evaluations).
   - In `run_sota_posteriordb.py:242–249`, `BlackJAX Multi-Path Pathfinder` is given only **8 paths** with `init_scale=1.5` (on `gmm_4mode_10d`) or `1.0` (elsewhere), whereas Jet-Sheaf gets **32 L-BFGS-B starts** spanning $\sigma \in \{0, 2, 5\}$ (`jet_sheaf_atlas.py:798–804`). Giving Pathfinder 4× fewer starts and a narrower initialization explains much of its mode-TVD gap (`0.291`) on `gmm_4mode_10d`.
3. **JIT compilation bug contaminating `Exec (s)` (`run_bench.py:146–171`):**
   `_warmup_target` only compiles `use_balance_heuristic=False`. It never warms up `use_balance_heuristic=True` (`Jet-Sheaf MIS`) or `_run_flat_multipath_laplace`. Consequently, seed 0's XLA compilation time leaks into `exec_time_sec`, producing absurd SDs exceeding the means in Table 1: e.g., `Jet-Sheaf (MIS)` `0.58 ± 0.86 s` (4-mode), `0.80 ± 0.88 s` (8-mode), `0.46 ± 0.62 s` (Neal's funnel); `Flat Multi-Path Laplace` `0.43 ± 0.94 s` (Student-$t$), `0.38 ± 0.58 s` (100D Gaussian).
4. **Dormant Cech-nerve machinery on most benchmarks & bundled 4-in-1 ablation:**
   - Look at `tab3_cech_nerve.typ`: on 4 of 6 main targets (`student_t_10d`, `gmm_4mode_10d`, `gmm_8mode_20d`, `ill_cond_gaussian_100d`), **Spawns = 0, Splits = 0, Edges = 0, Triangles = 0**, and ACG tilting never triggers (pilot ESS > 65%). On 2 of 3 `posteriordb` models (`blr`, `low_dim_gauss_mix`), $M = 1$ (identical PoU and MIS metrics), so the atlas/sheaf machinery is completely inactive there too.
   - `Jet-Sheaf (Iso PoU)` turns off 4 features simultaneously (spawning, splitting, ACG, RQMC), making it impossible to attribute gains or regressions to individual components.
5. **Dense $d \times d$ Hessians contradict the Hessian-free narrative:**
   Section 2 (`main.typ:53`) touts Taylor-mode AD "without forming $d \times d$ Hessians", yet `discover_charts` and `_fit_bridge_cholesky` (`jet_sheaf_atlas.py:704, 838, 959`) explicitly compute dense $d \times d$ `jax.hessian` matrices and eigendecompositions. This creates an $O(d^3)$ wall-time bottleneck (already 5.93 s at $d = 100$) that is not acknowledged in Limitations.
6. **Hardcoded Stage 0 heuristics (`jet_sheaf_atlas.py:807, 844`):**
   L-BFGS-B is bounded to `[-15, 15]^d` and the defensive ridge probe is disabled for `dim > 30`. Any real posterior with unconstrained modes outside $[-15, 15]^d$ will falsely trigger `boundary_hit`, and curved ridges in $d > 30$ will never trigger the probe.
7. **Apples-to-oranges ESS in Table 4 & limited `posteriordb` scope:**
   Comparing global Kish IS ESS/$N$ (which ignores Phase 0+1 cost and RQMC correlation) against MCMC `min-ESS/$N$` (worst-case across all coordinates) favors IS; and 3 low-dimensional `posteriordb` models (5D–10D) over 3 seeds is a thin empirical base for SOTA claims—especially since NUTS decisively beats Jet-Sheaf on the only non-trivial curved `posteriordb` model (`eight_schools_noncentered`: `RMS z` 0.035 vs. 0.163, ESS 46.8% vs. 6.5%).

---

## 4. Presentation, Self-Containment, and Prose Quality

- **Overall prose:** Clear, crisp, and well-structured; equations and algorithms are generally easy to follow.
- **Self-containment gaps:**
  1. $v_{ij}$ in Eqs. (13)–(14) is never defined.
  2. Exact specifications of the 6 analytical targets (mode locations/weights of `gmm_8mode_20d`, exact Rosenbrock formula and why $\log Z = 0$, Neal's funnel scale $\sigma_v = 3$ explaining SWD $\approx 10$–$11$) are missing—add an Appendix table.
  3. Evaluation details are omitted: SWD uses 128 projections on *systematically resampled* draws (`run_bench.py:127–128`), and `RMS z` / `SD err` formulas for `posteriordb` are not written out.
  4. Key Stage 0 / Phase 1 hyperparameters (`n_starts=32`, `bounds=[-15, 15]^d`, `n_probe=768`, `kappa_min=0.25`, `s_clamped in [-10, 10]`, `max_step=(1.5, 0.5)`) are absent from the text.
- **Structural / editorial defects:**
  1. **Misplaced sentence (`main.typ:258`):** *"On separated mixtures where chart overlaps vanish, PoU and MIS produce identical weights to machine precision..."* sits at the end of the `ill_cond_gaussian_100d` paragraph instead of the separated-mixtures paragraph (`main.typ:251`).
  2. **Overloaded Table 4 (`tab4_sota_posteriordb.typ`):** Packing `SWD / RMS z`, `|log Z| / SD err`, and `k-hat / R-hat` into shared columns across analytical and `posteriordb` rows is confusing; split Table 4 into two clean sub-tables (or panels).
  3. **Negative Pareto $\hat{k}$ values (`-1.79`, `-1.27`):** Add a brief note explaining that negative $\hat{k}$ indicates bounded/light-tailed importance weights (favorable in PSIS) so non-specialist readers are not confused.
  4. **Contributions list (`main.typ:39–43`):** Proposition 1 is omitted from the parenthetical citations in the contributions list, whereas Proposition 4 is cited twice.

---

## 5. Ranked Action Items

### Must-Fix (Blocking Acceptance)

1. **Add closed-form Gaussian Mixture IS and Student-$t$ Mixture IS baselines (`run_bench.py`, `tab1`, `tab2`, `main.typ:221–252`).**
   Evaluate $q_{\text{mix}}(\theta) = \frac{1}{M}\sum_j q_j(\theta)$ (Gaussian and Student-$t_\eta$) on the same Stage 0 charts. Reframe the flat $1/M$ Laplace comparison honestly: $1/M$ extended-space IS is a Pathfinder resampling artifact, not the best Laplace mixture evidence estimator.
2. **Reconcile and honestly explain the `neals_funnel_10d` & `rosenbrock_10d` ablation reversal (`main.typ:11, 274–276`, `tab1`, `tab3`).**
   Remove the misleading "lifts PoU ESS to 5.5% and lowers $\hat{k}$ to 0.62" phrasing. Explicitly report that `Iso PoU` outperforms full `Jet-Sheaf (PoU)` on ESS, $|\log \hat Z|$ error, $\hat{k}$, and holonomy on Neal's funnel (where holonomy triples from $2.30 \to 7.72$), and diagnose *why* (e.g., aggressive spawning + PoU splitting increases overlap variance unless Rao-Blackwellized with MIS). Also add component-wise ablations (spawning-only, splitting-only, ACG-only, RQMC-only) on Neal's funnel and Rosenbrock.
3. **Fix JIT warmup bug and report total wall time + total target evaluations (`run_bench.py:146–171`, `tab1`, `main.typ:11, 258, 295`).**
   Warm up both `use_balance_heuristic=True` and `_run_flat_multipath_laplace` in `_warmup_target`. Add `Wall (s)` and total target evaluation counts (Phase 0 + Phase 1 + Phase 2) to Table 1, and qualify the `0.07 s` abstract claim as Phase 2 only (noting `5.93 s` end-to-end).
4. **Fix mathematical errors and gaps (`main.typ:108–133, 143–160, 178–196`).**
   - Correct the SAS curvature-matching claim (`main.typ:113`) to state it holds at $\epsilon = 0$ (up to $\beta_{\text{infl}}^{-2}$) and is an approximation for $\epsilon \neq 0$, and clarify that $(h_1,\dots,h_4)$ are evaluated at $s_1$ before the final Halley polish.
   - Strengthen Theorem 1 (`main.typ:118–133`) to prove a **global** uniform bound over $(s, u) \in \mathbb{R} \times S^{d-1}$ using the compact parameter clamps and Proposition 2.
   - Define $v_{ij}$ explicitly before Eqs. (13)–(14) (`main.typ:143–146`).
   - Clarify in Theorem 2 (`main.typ:178–187`) that the variance inequality is proved for single-draw i.i.d. sampling from $Q$, not directly for the stratified + RQMC + antithetic estimator.
5. **Either archive reproducible GPU benchmark code/JSON or remove the T4 GPU paragraph (`main.typ:291`).**
   Unbacked hardware throughput numbers cannot remain in the manuscript without a reproducible script and logged results.

### Should-Fix (Substantially Strengthens Paper)

6. **Match initialization/path budgets for BlackJAX Multi-Path Pathfinder (`run_sota_posteriordb.py:242–249, 388–395`).**
   Test Pathfinder with matched 32 paths and matched initialization scale (or report both 8-path default and 32-path matched) so the multimodal comparison is fair.
7. **Tone down cellular sheaf claims and discuss dense Hessian scalability (`main.typ:53, 163, 293–297`).**
   Acknowledge that Eq. (13) is a constant-sheaf / weighted graph Laplacian synchronization solver, and explicitly discuss the $O(d^3)$ `jax.hessian` bottleneck in Stage 0 / Phase 1 (and potential L-BFGS / Hessian-vector-product replacements) in Section 5.
8. **Address non-power-of-2 Sobol ray counts (`jet_sheaf_atlas.py:238–241, 1150–1164`, `main.typ:88`).**
   Either round $R_k$ to powers of 2 (or use randomized Halton/rank-1 lattice rules that do not require $2^m$ points) or explicitly note that non-power-of-2 stratified allocations forfeit full $O(R^{-1})$ Sobol balance.
9. **Remove or generalize the hardcoded `[-15, 15]^d` L-BFGS-B bounds and `dim <= 30` cutoff (`jet_sheaf_atlas.py:807, 844`), or document them as limitations.**
10. **Expand `posteriordb` evaluation (more seeds, more models including $d > 10$, and note $M = 1$ on `blr` and `low_dim_gauss_mix`).**
    Split Table 4 into separate Analytical and `posteriordb` tables for readability, and fix `rng_eval` reuse (`run_sota_posteriordb.py:200–209`) so identical $M=1$ PoU/MIS draws report identical SWD.

### Minor (Polish & Self-Containment)

11. **Move misplaced sentence** on separated mixtures from the 100D Gaussian paragraph (`main.typ:258`) to the multimodal paragraph (`main.typ:251`).
12. **Add an Appendix** specifying exact analytical target densities/parameters, `RMS z` / `SD err` definitions, systematic resampling + 128-projection SWD protocol, and all Stage 0 / Phase 1 hyperparameters.
13. **Mention `Flat Multi-Path Laplace` achieving 100% ESS / 0.000 error** on `ill_cond_gaussian_100d` (`main.typ:258`) for balanced reporting.
14. **Fix Proposition 1 wording** (`main.typ:67–78`): specify $f \in L^1(\tilde p \, d\theta)$, cite Fubini (not Tonelli) for signed $f$, and note measure-zero exclusion of $\{\mu_k\}$.
15. **Add `n_nerve_edges` and `n_nerve_triangles` to `bench_summary.json`** (`run_bench.py:446–458`) so Table 3 is fully reproducible from the summary JSON; briefly explain negative Pareto $\hat{k}$ values in Table 1's caption; and cite Proposition 1 in the contributions list (`main.typ:39–43`).
