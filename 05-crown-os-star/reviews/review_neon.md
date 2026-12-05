# Adversarial Review of Paper 5: *CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling*

**Reviewer:** Reviewer #2 (Adversarial / NeurIPS–ICML–JMLR Standard)  
**Target Manuscript:** `papers/05-crown-os-star/manuscript/main.typ`  
**Audited Artifacts:** `results/tables/table_{scaling,model_zoo,prewhitening,sota_posteriordb}.typ`, `results/bench_summary.json`, `results/sota_posteriordb.json`, `results/{bench_results,convergence_results}.csv`, `code/python/{crown_os_star,run_bench,run_sota_posteriordb}.py`

---

## Overall Assessment

**Recommendation:** **Major Revision / Weak Reject (borderline accept once Must-Fix items are resolved).**

The core idea of this paper—connecting neural-network backward linear bound propagation (CROWN / $\alpha$-CROWN) over `jaxpr` computation graphs to piecewise-tilted OS\* exact rejection sampling with analytically absorbed Gaussian tilts and disjoint exterior tail slabs—is clean, timely, and well-engineered. The closed-form tilted Gaussian integration, two-sided $\alpha$-CROWN tangent optimization, affine-fused forward IBP, and deterministic certified evidence enclosures $[\log L_{\text{tot}}, \log U_{\text{tot}}]$ form a genuinely appealing framework for moderate-dimensional exact inference.

However, as currently written, the paper suffers from **serious flaws that would prevent acceptance at NeurIPS/ICML/JMLR**:
1. **Direct numerical contradictions and arithmetic errors** between the prose and the underlying JSON/CSV outputs (most visibly, citing the exact analytical $\log Z$ of the 4D 2-Mode GMM as `-3.2852` four times while the JSON/CSV and Section 4.5 use `-3.2527`, plus an unsubstantiated `-266.54` ablation figure).
2. **Confounded ablations and cherry-picked reporting** (conflating orthogonal pre-whitening $Q$ with $\alpha$-CROWN in Table 1; hiding that `CROWN-OS* (Rotated Q)` beats `alpha-CROWN-OS* (Rotated Q)` in acceptance at 4D and in draws/s at all dimensions in Table 3; hiding that `alpha-CROWN-OS*` has lower draws/s than `CROWN-OS*` and `Unrefined CROWN-OS*` across Table 1; and omitting that 7D BNN upper envelopes barely beat naive prior rejection sampling).
3. **An apples-to-oranges comparison on `posteriordb` `blr`** (giving $\alpha$-CROWN-OS\* an exact analytical QR reparameterization and empirical grid-searched $M_{\text{global}}$ while running NUTS and SMC on raw unstandardized coordinates) and an **artificially weak-data 16D scaling regime** ($N=24$ observations in 16D, where even $K=1$ unrefined CROWN already gets 5.11% acceptance).
4. **Subtle soundness and exactness bugs in the codebase** (two bugs in Robert's tail sampler when `lo < 1` or `a0 >= -5`, unpadded intermediate forward IBP operations, a `1e-9` violation tolerance that is $1000\times$ looser than `SOUND_EPS = 1e-12`, and a false claim that $\log \hat{Z}$ is unbiased).

Every one of these issues is fixable, and fixing them will turn this into a much stronger, genuinely trustworthy paper.

---

## 1. Mathematical Soundness (Theorems, Proofs, Relaxations, and Code Audit)

### 1.1 False Statistical Claim: "Unbiased $\log \hat{Z}$"
- **Location:** `main.typ:288` (*"$\alpha$-CROWN-OS\*'s unbiased $\log \hat{Z}$"*); `code/python/crown_os_star.py:1731, 1738` (`log_z_hat_unbiased`).
- **Issue:** While $\hat{Z} = U_{\text{tot}} \hat{p}_{\text{acc}}$ is an unbiased estimator of $Z$, $\log \hat{Z} = \log U_{\text{tot}} + \log \hat{p}_{\text{acc}}$ is **strictly negatively biased** for $\log Z$ by Jensen's inequality ($\mathbb{E}[\log \hat{Z}] < \log Z$ whenever $\operatorname{Var}(\hat{p}_{\text{acc}}) > 0$). Calling $\log \hat{Z}$ "unbiased" is mathematically false.

### 1.2 Exactness Bugs in Robert Tail Sampling (`crown_os_star.py`)
- **Location:** `crown_os_star.py:798-818` (`_robert_pos_tail`), `1542-1565` (`_robert_tail_batch_np`), `1615-1617` (`_sample_exact_tail_slabs_batch_np`).
- **Bug 1 (wrong acceptance ratio when `lo < 1`):** Both Robert routines set `lam = max(lo, 1.0)` and accept with `log_acc = -0.5 * (z - lo)**2`. For proposal $g(z) \propto \exp(-\lambda(z - \text{lo}))$ and target $p(z) \propto \exp(-z^2/2)$, the exact density ratio is $\exp(-\frac{1}{2}(z - \lambda)^2)$ (which equals $\exp(-\frac{1}{2}(z - \text{lo})^2)$ only when $\lambda = \text{lo}$, i.e., $\text{lo} \ge 1$). If ever called with $\text{lo} < 1$, the sampler draws from the wrong distribution.
- **Bug 2 (broken left-tail exterior sampling when `a0 >= -5`):** In `_sample_exact_tail_slabs_batch_np:1615-1617`, left-tail exterior draws pass `lo_arr = -1e6, hi_arr = a0[j]` to `_robert_tail_batch_np`, which checks `neg = b_np < -5.0`. If a user sets `box_radius_sigma <= 5.0` or passes custom `L0_override` with `a0[j] >= -5.0`, `neg` is `False`, so the function attempts to sample from `[-1e6, a0[j]]` with `lo = -1e6`, completely breaking exactness. (This was masked in the paper's experiments only because `box_radius_sigma` was 5.5, 6.0, or 6.5.)
- **Minor exactness note:** Exterior slabs truncate $(-\infty, a_0]$ and $[b_0, \infty)$ to $[-10^6, a_0]$ and $[b_0, 10^6]$ (`crown_os_star.py:884, 887, 1615-1616`). While $10^6\sigma$ is negligible in `float64`, the code does not literally implement $(-\infty, L_{0,j^*})$ as proved in Proposition 1 (`main.typ:73`).

### 1.3 Soundness Gaps Between Theory (Exact Reals) and Implementation (`float64`)
- **Unpadded intermediate forward IBP:** `main.typ:108` states that `float64` and outward intercept padding guard against IEEE-754 rounding. However, in `crown_os_star.py:209-294`, `_forward_ibp_eqn` applies **zero outward padding** to non-affine forward IBP operations (`add`, `sub`, `mul`, `div`, `dot_general`, `exp`, `log`, `log1p`, `sqrt`, `tanh`, `integer_pow`). Only affine-fused nodes (`line 429`) and the final `c_ibp` (`line 439`) are padded. An inward-rounded intermediate interval $[l^{(t)}, u^{(t)}]$ violates the hypothesis of Theorem 1 (`main.typ:96`).
- **Loose violation check tolerance:** `sample_exact_os_star` (`crown_os_star.py:1726`) checks `log_true_o > log_env_o + 1e-9`—a tolerance $1000\times$ larger than `SOUND_EPS = 1e-12`. Any violation in $(0, 10^{-9}]$ is silently reported as "0 soundness violations".
- **Silent domain/primitive hazards:** `_forward_ibp_eqn` for `div` (`line 253-260`) assumes a non-zero-crossing denominator without checking `l2 <= 0 <= u2`. Unary `log`, `log1p`, `sqrt` (`lines 588-599`) lack domain checks (e.g., `sqrt'(0) = inf` produces `NaN`). Any 2-input `custom_jvp_call` is blindly treated as `logaddexp` in forward IBP (`lines 279-281`).
- **Heuristic grid-searched $M_{\text{global}}$ on `posteriordb` `blr`:** In `run_sota_posteriordb.py:211-212`, `m_global` is computed via a finite grid search `np.linspace(-5.0, 5.0, 400001)` plus `1e-4`, NOT analytically or via certified optimization. Thus the `posteriordb` `blr` upper bound and exactness claim are **not deterministically certified** as claimed in `main.typ:290`.

### 1.4 Gaps and Overclaiming in Theorems 1–3
- **Theorem 2 (`main.typ:120-129`) omits `sign = -1`:** The theorem is proved only for $s = +1$ (upper bounds), yet the paper's headline enclosure improvements on GMM, Student-$t$, and BNNs rely heavily on `sign = -1` lower-bound $\alpha$-CROWN (`main.typ:131, 248-250`). Also, Part 2 unnecessarily restricts $\alpha^{(t)}$ to "projected gradient updates" (the code uses Adam, and the proof holds for *any* finite set of $\alpha^{(t)} \in \mathbb{R}^{n_\alpha}$).
- **Incomplete proof for crossing `tanh`:** Neither Theorem 1 (`main.typ:95-106`) nor Theorem 2 (`main.typ:127`) proves that the 20-step bisection root $t_U$ + `{l, u, t_U}` maximization (or the secant branch when $\tanh'(u) \ge \text{sec}$) is globally sound on crossing intervals $l < 0 < u$. Because `tanh` is non-convex/non-concave across zero, this needs a brief explicit proof (using convexity on $[l, 0]$, concavity on $[0, u]$, and monotonicity of $\tanh'$ on $[0, u]$).
- **Theorem 3 (`main.typ:152-160`) is overclaimed:** Algorithm 1 (`main.typ:203-211`) performs **offline** partition construction followed by **static** piecewise rejection sampling—not online adaptive OS\* where rejected draws trigger refinement. For a frozen partition $\mathcal{P}_K$, Theorem 3 is simply the 3-line textbook proof of static rejection sampling. Even for online OS\*, Dymetman et al. (2012) already established exactness without nested envelopes. Theorem 3 should be demoted to a Proposition or Remark attributing the core property to OS\* while clarifying the static two-phase protocol.

---

## 2. Claims vs. Exact Numbers in Tables, JSONs, and CSVs

### 2.1 Direct Numerical Contradiction on 4D 2-Mode GMM $\log Z$
- **Manuscript (`main.typ:238, 245, 248, 261`):** Claims four times that exact analytical $\log Z = \mathbf{-3.2852}$.
- **Manuscript (`main.typ:288`):** Claims exact $\log Z = \mathbf{-3.25}$, and further claims SMC differs by *"0.24 nats on 2-Mode GMM ($-3.05$ vs. exact $-3.25$)"*—even though $-3.05 - (-3.25) = \mathbf{0.20}$ nats! (The `0.24` came from comparing SMC's `-3.054` against $\alpha$-CROWN-OS\*'s stochastic `log_z_hat = -3.298`, NOT against exact `-3.2527`.)
- **Ground Truth (`sota_posteriordb.json:157`, `bench_results.csv`, `convergence_results.csv`):** The actual analytical `log_z_true` is **`-3.252657624401728`** (`-3.2527`). All four occurrences of `-3.2852` and the `0.24 nats` arithmetic error must be fixed.

### 2.2 Unsubstantiated Ablation Number in Prose
- **Location:** `main.typ:233` (*"in 12D, $\log L_{\text{tot}}$ improves from $-266.54$ (unfused $X(Qz)$) to $-68.85$ (affine-fused)"*).
- **Issue:** The number `-266.54` does not appear in any table, figure, JSON, CSV, or benchmark script (`run_bench.py`). Either include an explicit affine-fusion ablation in the benchmark script and tables, or remove the unverified claim.

### 2.3 Confounded Ablation in Table 1 & Cherry-Picked Reading of Table 3
- **Table 1 (`table_scaling.typ`, `run_bench.py:433-458`):** `alpha-CROWN-OS*` uses `use_prewhitening=True`, `split_rule="variance"`, `alpha_top_m=24`, and affine fusion, whereas `CROWN-OS*` uses `use_prewhitening=False` (axis-aligned). Thus Table 1 **cannot attribute its 2.1x–2.8x acceptance gains to $\alpha$-CROWN**—they are confounded with orthogonal rotation $Q$!
- **Table 3 (`table_prewhitening.typ`, `main.typ:277`):** When both methods use `Rotated Q`:
  - **4D:** `alpha-CROWN-OS* (Rotated Q)` has **lower acceptance** (`13.96%` vs `14.62%`) and **lower throughput** (`170.4` vs `279.0 draws/s`) than `CROWN-OS* (Rotated Q)`.
  - **6D:** `2.22%` vs `2.20%` acceptance (virtually identical), `26.9` vs `37.3 draws/s` (slower).
  - **8D:** `0.73%` vs `0.68%` acceptance (+0.05%), `8.5` vs `12.4 draws/s` (slower).
  - Yet `main.typ:277` highlights the comparison against *Axis-Aligned* `CROWN-OS*` and omits that `Rotated Q` drives almost all the acceptance gain, while $\alpha$-CROWN's true win is **tightening the evidence enclosure width** (`4.28 -> 3.62`, `18.48 -> 9.79`, `37.91 -> 22.19` nats).

### 2.4 Ignored Throughput (`Draws/s`) and Fabricated Snapshot Build Times
- **Table 1 (`table_scaling.typ`):** Across **4D through 16D**, `Unrefined CROWN-OS*` ($K=1$) achieves **higher `Draws/s`** than `alpha-CROWN-OS*` at every single dimension (e.g., `1280.6` vs `87.5` in 10D; `365.3` vs `224.2` in 16D), and standard `CROWN-OS*` achieves higher `Draws/s` than `alpha-CROWN-OS*` at 2D, 4D, 8D, 10D, 12D, and 16D ($K=128$ and $K=512$). The prose completely ignores the `Draws/s` column!
- **Fabricated build times (`run_bench.py:364, 408, 518, 534, 550`):** Build time `t_build` for `Unrefined CROWN-OS*` ($K=1$) and for intermediate snapshots (e.g., 16D at $K=128$) is **not measured**—it is linearly interpolated as `t_build * (K' / max_boxes)`. Because XLA compilation and dyadic $\alpha$-CROWN refreshes are non-linear in $K$, this corrupts `Draws/s` in Table 1. Furthermore, `total_time` excludes `compute_certified_evidence_bounds` time (`run_bench.py:263`).

### 2.5 Omitted Negative/Degenerate Findings in Table 2 (`table_model_zoo.typ`)
- **7D ReLU BNN:** `alpha-CROWN-OS*` has **lower acceptance** (`0.06%`) than `CROWN-OS*` (`0.10%`), `IBP-OS*` (`0.10%`), and `Unrefined CROWN-OS*` (`0.08%`). The text (`main.typ:250`) silently omits this acceptance rate. (With 4,096 proposals, 0.06%–0.10% is only 2–4 accepted draws, so the acceptance estimate is pure Monte Carlo noise.)
- **7D tanh BNN:** `log U_tot = 0.00` (`-0.0031` in JSON) for *all* methods, meaning 256 boxes barely beat **naive prior rejection sampling** (`Unrefined CROWN-OS*` gets `0.95%` vs `alpha-CROWN-OS*` `1.04%`). The gain on 7D BNNs is almost entirely in the *lower* evidence bound $\log L_{\text{tot}}$, not in sampling efficiency.
- **4D 2-Mode GMM ($K=128$):** `CROWN-OS*` and `IBP-OS*` produce **identical** rows (`25.42%`, `[-35.3, -1.89]`, `33.4`), because CROWN-IBP selection falls back to IBP on every box. This is a fascinating diagnostic that the prose fails to mention or explain.
- **Unexplained 8.60% vs 8.54% discrepancy:** `main.typ:250` reports `8.60%` for 4D Student-$t$ ($K=512$, 3 seeds × 4,096 proposals) while `main.typ:261` reports `8.54%` (1 seed × 2,048 proposals from `convergence_results.csv`), without explaining the protocol difference.

---

## 3. Honest Scope vs. A\* Sampling, OS\*, BlackJAX NUTS, and SMC

1. **Apples-to-Oranges `posteriordb` `blr` Comparison (`main.typ:281, 290`, Table 4):**
   - $\alpha$-CROWN-OS\* is given an **exact analytical QR reparameterization** ($\beta = \hat{\beta}_{\text{OLS}} + \sigma R^{-1} u$, $s = \log \sigma$, custom Gaussian base $\mathcal{N}(\mu_s, 0.40^2)$ centered at the exact OLS residual variance!), effectively solving the 5D linear regression analytically and leaving a nearly 1D problem in $\log \sigma$.
   - BlackJAX NUTS and SMC are run on the **raw, unstandardized `blr` coordinates** where $\beta$ has posterior scale $\sim 10^{-3}$ vs prior scale $10$ (causing isotropic-base SMC to fail catastrophically with $z = 213.3\sigma$ and $\log \hat{Z} = -453.00$).
   - **Fix required:** Either evaluate NUTS and SMC on the *same* QR-standardized target (to show fair throughput vs. exactness), or also report $\alpha$-CROWN-OS\* on the unstandardized target, and clearly distinguish the contribution of analytical reparameterization from $\alpha$-CROWN-OS\*.

2. **Artificially Weak-Data 16D Scaling Regime (`run_bench.py:54, 68`, `main.typ:219`):**
   - Experiment 1 fixes $N = 24$ observations across all $d \in \{2, \dots, 16\}$ with $X$ scaled by $1/\sqrt{d}$. At $d=16$, $N/d = 1.5$, so the posterior is barely concentrated relative to the $\mathcal{N}(0, I_{16})$ prior: even $K=1$ `Unrefined CROWN-OS*` gets **5.11%** acceptance in 16D (and `CROWN-OS*` only moves from 5.11% to 5.96% at $K=512$)!
   - Claiming "16D exact Bayesian logistic regression" without testing a concentrated data regime (e.g., $N = 10d$ or $N = 200$) will draw immediate pushback from NeurIPS/ICML reviewers.

3. **Missing Baselines & Misleading SMC Column in Table 4:**
   - **Naive prior rejection sampling** ($o(x) \le M_{\text{global}}$, zero build time) is missing; on 7D BNNs it would match `alpha-CROWN-OS*`'s acceptance rate at orders-of-magnitude higher draws/s.
   - **No empirical comparison to A\* sampling** (or lazy single-draw A\* vs. amortized multi-draw OS\*).
   - **Table 4 (`table_sota_posteriordb.typ`):** Reporting SMC's raw particle count (`512`) in the `ESS / n` column alongside NUTS's minimum chain ESS and $\alpha$-CROWN-OS\*'s exact i.i.d. draws is misleading—compute and report actual SMC ESS (or leave ESS as `--` and report $N_{\text{particles}}$ separately).
   - **Gaussian-prior restriction:** The Limitations section (`main.typ:292-299`) should explicitly state that both closed-form tilting and orthogonal pre-whitening $Q \in O(d)$ require a factorized Gaussian base distribution (unlike NUTS/SMC or general OS\*).

---

## 4. Presentation, Self-Containment, and Prose

- **Missing reproducibility details:** `main.typ` omits the exact 2-Mode GMM centers $c_1, c_2$ (`c1[:2] = [1.8, -1.4]`, `c2[:2] = [-1.8, 1.4]`, random `c1[2:] = -c2[2:] ~ U[-0.4, 0.4]`), BNN prior $\sigma_0 = 0.6$, observation noise $\sigma_{\text{obs}} = 0.8$, box radii ($R = 5.5, 6.0, 6.5$), Adam learning rate (`0.8` in benchmarks vs `0.6` default in library) and momentum (`beta1=0.8, beta2=0.99`), and the definition of `Draws/s`.
- **Count mismatch:** `main.typ:12, 215, 298, 302` says *"Across all four experiments, we evaluate 249 runs totaling 890,880 proposals"*, but Section 4 has **five** subsections (Section 4.5 adds 6 `alpha-CROWN-OS*` runs / 24,576 proposals not counted in `bench_summary.json`).
- **Abstract length:** `main.typ:12` is >400 words and packed with raw numbers; it should be tightened to ~200 words focused on the core method, main results, and honest scope.
- **Minor notation/code mismatch:** `main.typ:168` claims $w_{\text{eff}, j} = \sqrt{\operatorname{Var}_{\tilde{q}_k}(x_j)(u_{k,j} - l_{k,j})}$ vanishes as $\operatorname{Var} \to 0$, whereas `crown_os_star.py:1199` clamps the variance floor at `1e-12`.

---

## 5. Ranked Action Items

### Must-Fix (Blocking for Acceptance)
1. **Fix the 4D 2-Mode GMM $\log Z$ contradiction and arithmetic error** (`main.typ:238, 245, 248, 261, 288`): Replace `-3.2852` with the true `-3.2527` (`-3.2526576...` from `sota_posteriordb.json:157` and `bench_results.csv`), and fix `"0.24 nats (-3.05 vs. exact -3.25)"` to `"0.20 nats (-3.05 vs. exact -3.25)"` (or explicitly state that `-3.05` is being compared to $\alpha$-CROWN-OS\*'s `-3.30`).
2. **Fix the apples-to-oranges `posteriordb` `blr` comparison and heuristic $M_{\text{global}}$** (`main.typ:281, 290`, `run_sota_posteriordb.py:211-212, 484-534`): Run BlackJAX NUTS and SMC on the *same* QR-standardized `blr` target (or clearly separate raw vs. QR-standardized results for all methods), and replace the finite grid search for `m_global` on `[-5, 5]` with a certified analytical upper bound on $g(s)$ (e.g., bounding the concave/convex terms analytically or via certified interval optimization).
3. **De-confound Experiment 1 and report Table 3 / Table 1 / Table 2 honestly** (`main.typ:219-278`, `run_bench.py:433-469`):
   - Add `CROWN-OS* (Rotated Q)` to Table 1 (or clearly separate the contribution of $Q$ from $\alpha$-CROWN).
   - Acknowledge in Section 4.4 (`main.typ:277`) that `CROWN-OS* (Rotated Q)` matches or beats `alpha-CROWN-OS* (Rotated Q)` in acceptance at 4D and in `Draws/s` at 4D–8D, while $\alpha$-CROWN's main win is enclosure width.
   - Discuss the `Draws/s` column in Table 1 (explaining build-time amortization vs. 4,096-proposal overhead) and stop using linearly interpolated `t_build` (`run_bench.py:364, 408, 518, 534, 550`)—measure actual wall-clock build time for $K=1$ and $K=128$.
   - Explicitly note the 7D ReLU BNN acceptance (`0.06%` vs `0.10%`), the 7D tanh BNN `log U_tot = 0.00` (matching prior rejection sampling), and why `CROWN-OS*` equals `IBP-OS*` on 4D GMM at $K=128$.
4. **Fix the mathematical/statistical errors** (`main.typ:120-129, 288`, `crown_os_star.py:798-818, 1542-1565, 1615-1617, 1738`):
   - Do NOT call $\log \hat{Z}$ "unbiased" (`main.typ:288`, `crown_os_star.py:1738`); state that $\hat{Z}$ is unbiased and $\log \hat{Z}$ is a consistent (Jensen-biased) plug-in estimator.
   - Fix both Robert tail-sampling bugs (`log_acc = -0.5 * (z - lam)**2`, and handle left-tail exterior slabs explicitly without relying on `b_np < -5.0`).
   - Extend Theorem 2 to cover `sign = -1` (lower bounds) and add the brief missing soundness proof for crossing `tanh`.
   - Remove or substantiate the unverified `-266.54` unfused 12D lower-bound claim (`main.typ:233`).

### Should-Fix (Strongly Recommended for Top-Venue Quality)
5. **Tighten floating-point soundness guarantees** (`crown_os_star.py:209-294, 1726`, `main.typ:108, 298`): Add outward `SOUND_EPS` padding to all non-affine forward IBP operations, tighten the runtime violation check from `1e-9` to `1e-11` or `0.0` (with explicit reporting of `max(o(x) - log_env(x))`), add domain guards for `div`, `log`, `log1p`, `sqrt`, and temper "certified" to "empirically verified in `float64` with outward padding" until directed rounding is implemented.
6. **Stress-test 16D scaling in a non-prior-dominated regime** (`main.typ:219, 294`, `run_bench.py:54`): Include a concentrated-data scaling experiment (e.g., $N = 10d$ instead of fixed $N = 24$) so the reader sees how acceptance scales when the posterior is genuinely concentrated relative to the prior.
7. **Recalibrate Theorem 3 and OS\* vs. A\* framing** (`main.typ:150-160`): Demote Theorem 3 to a Proposition/Remark, clarify that Algorithm 1 is offline adaptive partitioning + static rejection sampling (not online adaptive OS\*), and discuss the A\* lazy single-draw vs. OS\* amortized multi-draw trade-off.
8. **Fix SMC ESS reporting and add naive prior rejection baseline** (`table_sota_posteriordb.typ`, `table_model_zoo.typ`): Report actual SMC ESS instead of raw particle count `512` in Table 4, and add naive prior rejection sampling (`M_global = 0`) to Table 2 so 7D BNN sampling efficiency is contextualized honestly.

### Minor
9. **Add missing reproducibility parameters** (`main.typ:131, 219, 238-241, 285`): Document GMM centers $c_1, c_2$, BNN $\sigma_0 = 0.6$ and $\sigma_{\text{obs}} = 0.8$, box radii $R$, Adam `lr = 0.8` / `beta1 = 0.8` / `beta2 = 0.99`, single-seed protocol for Table 4, and the exact definition of `Draws/s`.
10. **Clarify run counts and Section 4.3 vs. 4.2 discrepancy** (`main.typ:215, 250, 261`): Reconcile "four experiments / 249 runs" with Section 4.5 (5 subsections total), and note why Student-$t$ ($K=512$) is `8.60%` in Table 2 (3 seeds × 4,096) vs. `8.54%` in Section 4.3 (1 seed × 2,048).
11. **Tighten the abstract** (`main.typ:12`) from ~420 words to ~200–250 words, and note the `1e-12` variance floor in `eq:var-split` (`main.typ:168`, `crown_os_star.py:1199`) and the Gaussian-base limitation in Section 5 (`main.typ:292-299`).
