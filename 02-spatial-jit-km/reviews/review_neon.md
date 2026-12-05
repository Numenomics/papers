# Adversarial Review: *Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC*

**Reviewer Role:** Reviewer #2 (NeurIPS / ICML / SIAM SISC)  
**Target Manuscript:** `papers/02-spatial-jit-km/manuscript/main.typ`  
**Audited Artifacts:** `results/tables/table{1..4}_*.typ`, `results/bench_summary.json`, `results/sota_posteriordb.json`, `results/bench_results.csv`, `code/python/spatial_jit_km_hmc.py`, `code/python/run_bench.py`, `code/python/run_sota_posteriordb.py`  
**Recommendation:** **Reject (Major Revision Required)**

---

## Executive Summary

The paper proposes a genuinely interesting geometric MCMC construction: a reversible 3-tier cascade (`bf16`-force/`fp64`-state leapfrog $\to$ `fp64` leapfrog $\to$ `fp64` shifted Krylov-Magnus exponential integration around a stochastic midpoint anchor) governed by nested, flip-symmetric curvature guards. **Theorem 1 (Recursive Nested Closure)** is clean, correct in exact arithmetic, and a neat observation that eliminates reverse-check overhead on Tier 1 and reduces Tier-2 reverse checks to lower-tier exclusion.

However, a thorough audit of the proofs, implementation, and experimental tables uncovers **multiple fatal flaws** that invalidate the paper's core empirical claims and compromise its mathematical rigor:

1. **The `bf16` fast path is not actually computed in `bf16`**, and the 1-HVP curvature proxy (Eq. 3) is mathematically ill-defined as written ($\nabla g_{\mathrm{bf16}} = 0$ a.e.), functioning in code only via JAX's straight-through JVP through an `fp64`-cast log-density.
2. **The 3-tier architecture is never actually demonstrated working together**: on all five standard targets, Tier-3 Krylov-Magnus is triggered only $0\%$–$5\%$ of the time and **Pure `bf16`-Force HMC beats the proposed method by $1.7\times$–$4.6\times$ in ESS/1kG and $7\times$–$11\times$ in wall time**; on the sixth target (`extreme_stiff_oscillator_12d`), Tiers 1 and 2 are triggered $0\%$ of the time, AND the stiff modes are **purely Gaussian, constant-Hessian, and completely decoupled from the nonlinearity**, making the target trivially solvable by dense-mass-matrix NUTS or global Exponential HMC.
3. **Severe benchmark and accounting biases** inflate the reported speedups: `0.25x` `bf16` weighting on simulated `fp64` arithmetic, `1.0x` gradient cost charged for forward-over-reverse HVPs (ignoring the $2\text{--}3\times$ HVP cost), `dh_max = 0.45` given to the DR/Adaptive baseline vs. `0.9` for the proposed method, exact-sample initialization + hardcoded overrides for the proposed method vs. cold `init_scale=0.5` for BlackJAX NUTS on the $\kappa=10^6$ oscillator, and severely under-converged chains (`Min-ESS` of $4.8$–$12.7$).
4. **Unreproducible and arithmetically inconsistent T4 GPU claims** (`0.44` s and `7.2` ESS/s on the oscillator implies `Min-ESS` $\approx 3.2$, contradicting Table 4's `356.6`), plus a clamping bug in the permutation test that artificially produces `p = 1.000`.

---

## 1. Mathematical Soundness & Theory Audit

### 1.1 Proposition 1 (`main.typ:93–107`): Non-differentiability and IEEE-754 Overclaim
- **Statement error (`main.typ:96–97`):** Writing $\det \nabla \Phi_{\mathrm{fast}}(z) \equiv 1$ while immediately stating that $g_{\mathrm{bf16}}$ is "piecewise-constant and non-differentiable almost everywhere" is a formal contradiction: $\nabla \Phi_{\mathrm{fast}}$ does not exist on the quantization boundaries. The proposition should state that $\Phi_{\mathrm{fast}}$ is **Lebesgue measure-preserving** (and $\det \nabla \Phi_{\mathrm{fast}}(z) = 1$ Lebesgue-a.e.).
- **Proof overclaim (`main.typ:102`):** The proof claims $(K_t)^{-1} = K_{-t}$ *"holds identically in `fp64` arithmetic."* This is false in IEEE-754 floating-point arithmetic: `(p - t * g) + t * g != p` whenever rounding or cancellation occurs. It holds identically in exact real arithmetic (with a quantized force oracle) and up to `fp64` machine precision in IEEE-754.

### 1.2 Eq. (3) (`main.typ:115–118`): Mathematically Ill-Defined $\nabla g_{\mathrm{bf16}}(q)$
- Line 116 defines $\tilde{H}(q) u(q) = s \odot (\nabla g_{\mathrm{bf16}}(q)(s \odot u(q)))$ via a forward-mode JVP. Because $g_{\mathrm{bf16}}$ is piecewise-constant, its mathematical Jacobian $\nabla g_{\mathrm{bf16}}(q)$ is **identically zero almost everywhere** and undefined on jump boundaries.
- In `spatial_jit_km_hmc.py:247`, `jax.jvp(grad_u_bf16, (q,), (v,))` only yields a nonzero vector because JAX's JVP rule for `astype` uses a straight-through cast of the tangent, **and** because `make_bf16_log_prob` (`run_bench.py:191–192`) casts `q16` straight back to `fp64` (`raw_lp(jnp.astype(q16, jnp.float64))`) before differentiating.
- **Fix:** Redefine $\tilde{H}(q) u(q)$ explicitly as the `bf16`-quantized directional HVP of the smooth potential $U$ evaluated at $\mathrm{cast}_{\mathrm{bf16}}(q)$.
- **Missing limitation:** A single gradient-aligned Rayleigh quotient $|u(q)^\top \tilde{H}(q) u(q)|$ has a structural blind spot whenever $\nabla U(q)$ is nearly orthogonal to the stiff eigenspace (e.g., near a mode/saddle or on a stiff hyperplane where stiff coordinates are near zero). This should be acknowledged.

### 1.3 Theorem 1 (`main.typ:130–146`) & Algorithm 1 (`main.typ:218–229`)
- **Theorem 1 is mathematically sound** in exact arithmetic. One minor theoretical caveat to note: in `fp64`, $F \circ \Phi_k \circ F \circ \Phi_k(z) = z + O(\epsilon_{\mathrm{mach}})$, which can flip indicator predicates $A_k$ on an $O(\epsilon_{\mathrm{mach}})$-measure boundary layer.
- **Pseudocode bug in Algorithm 1 (`main.typ:221–223`):** Steps 2–4 are written as:
  - Step 2: `If sigma_0 <= tau_1, run Phi_1... If finite, sigma_curv(q_1) <= tau_1, and |H_1 - H_0| <= Delta H_1, accept...`
  - Step 3: `Else if sigma_0 <= tau_2, run Phi_2...`
  - Step 4: `Else: ...`
  As written, `Else if` attaches to `If sigma_0 <= tau_1` rather than to Tier-1 admission (`z in F_1`), which would drop states with $\sigma_0 \le \tau_1$ that fail $|H_1 - H_0| \le \Delta H_1$ or $\sigma_{\mathrm{curv}}(q_1) > \tau_1$. The code (`spatial_jit_km_hmc.py:573–663`) dispatches correctly on `fast_admitted` and `mid_admitted`, so Algorithm 1 must be rewritten with explicit `admitted` flags.

### 1.4 Theorem 2 (`main.typ:182–212`): Skew-Detailed Balance, Missing Ergodicity, and Implementation Mismatches
- **Standard vs. skew-detailed balance (`main.typ:185, 211`):** The persistent-momentum Horowitz bounce (`accept -> (q', p')`, `reject -> (q, -p)`) composed with OU refreshment satisfies **skew-detailed balance** (modified detailed balance under $F$) and leaves $\pi(z)$ invariant; it does *not* satisfy standard detailed balance $\pi(z) K(z, z') = \pi(z') K(z', z)$. State this precisely.
- **No irreducibility / ergodicity discussion:** Line 209 notes that *"zero probability mass cross[es] between $\mathcal{F}_1$, $\mathcal{F}_2$, and $\mathcal{S}$."* The paper never explains how the chain transitions between spatial regions $Q_1 = \{q : \sigma_{\mathrm{curv}}(q) \le \tau_1\}$, $Q_2 \setminus Q_1$, and $Q_2^c$, nor proves irreducibility. Because $Q_1$ transitions rely exclusively on OU momentum refreshment creating states $(q, p) \in \mathcal{F}_1^c$ with $q \in Q_1$ (near $\partial Q_1$ or with high energy error), narrow transition strips cause the high bounce rates ($15\%$–$50\%$) seen in the stress and sensitivity tests. This mechanism and the ergodicity requirement must be discussed explicitly.
- **Code-vs-proof mismatch on `omegas <= 1e-3` (`spatial_jit_km_hmc.py:482–495`):** In `krylov_magnus_integrate`, `exact_shifted_osc` treats modes with $0 < \omega_j \le 10^{-3}$ as free drift ($\omega_j = 0$, lines 486–488), whereas `residual_force` (line 495) uses unmasked `w2 = omegas**2`. Thus $\tilde{H}_0 + \tilde{R} \equiv \tilde{H}$ (claimed in `main.typ:191`) is violated by $O(10^{-6})$ in code. (Exact MH still preserves $\pi$, so detailed balance holds, but the code contradicts the proof's identity.)
- **MGS vs. CGS mislabeling (`main.typ:54, 170, 224` vs. `spatial_jit_km_hmc.py:419–421`):** Lines 420–421 (`proj = Q_c @ w; w = w - proj @ Q_c`) implement **Classical Gram-Schmidt (CGS)** reorthogonalization, not Modified Gram-Schmidt (MGS). Also, Theorem 2's unit-Jacobian proof (line 197) relies on exact orthonormality $W_m W_m^\top = I$ on active modes; if numerical loss of orthogonality occurs, `exact_shifted_osc` is no longer strictly volume-preserving.

---

## 2. Claims vs. Exact Numbers & Experimental Integrity

### 2.1 Simulated `bf16` Arithmetic Invalidates Mixed-Precision Claims
- `run_bench.py:187–194` implements `make_bf16_log_prob` as `raw_lp(jnp.astype(q16, jnp.float64))`. Every intermediate operation of the log-density and its gradient runs in **`fp64`**, not `bf16`! Only the input $q$ and output gradient $g$ are rounded to `bf16`.
- Real `bf16` evaluation of exponential funnels (`exp(-v)`) and $10^{-3}$-scale oscillators suffers intermediate overflow/underflow/rounding that this wrapper completely hides. Charging a `0.25x` hardware cost weight for `bf16` when the code executes `fp64` arithmetic is scientifically indefensible.

### 2.2 Pure `bf16`-Force HMC Crushes 3-Tier KM-MP on All Five Standard Targets
Look at `table1_main_bench.typ` (lines 10–29):

| Target | 3-Tier KM-MP ESS/1kG | Pure `bf16` HMC ESS/1kG | Pure `bf16` Advantage | 3-Tier KM Usage (`S%`) |
|---|---:|---:|---:|---:|
| Neal's Funnel (10D) | `2.25 ± 0.53` | **`7.21 ± 2.87`** | **3.20x** (better SWD & ESS) | `1%` |
| Stiff Quartic Funnel (12D) | `2.06 ± 0.75` | **`9.56 ± 5.69`** | **4.64x** (higher ESS) | `5%` |
| Rosenbrock (10D) | `1.24 ± 0.27` | **`3.46 ± 1.33`** | **2.79x** (higher ESS) | `0%` |
| Eight Schools (10D) | `192.92 ± 30.48` | **`325.16 ± 17.41`** | **1.69x** | `0%` |
| Ill-Cond. Gaussian (100D) | `1.16 ± 0.04` | **`2.37 ± 0.09`** | **2.04x** (better SWD) | `0%` |
| Extreme-Stiff Osc. (12D) | **`12.29 ± 2.50`** | `2.02 ± 0.00` | 0.16x | **`100%`** (`0%` Fast, `0%` Mid) |

- **Misleading Limitation text (`main.typ:359`):** The Discussion claims Pure `bf16` HMC stays faster only *"on globally well-conditioned or moderately conditioned smooth posteriors (such as non-centered Eight Schools or a $\kappa = 10^4$ Gaussian)."* In fact, Pure `bf16` HMC dominates on **all five** standard targets—including Neal's Funnel, Stiff Quartic Funnel, and Rosenbrock—and beats 3-Tier KM-MP by $7\times$–$11\times$ in CPU wall time.
- **The 3-tier cascade is never jointly exercised:** On 5/6 targets, Krylov-Magnus runs $0\%$–$5\%$ of the time; on the 6th target, Fast and Mid tiers run $0\%$ of the time. No benchmark in the paper actually demonstrates a multiscale posterior where smooth bulk (`bf16` LF), moderate curvature (`fp64` LF), and extreme local stiffness (`fp64` KM) all contribute meaningfully.

### 2.3 The $\kappa = 10^6$ "Nonlinear Oscillator" Has Constant, Decoupled Gaussian Stiff Modes
- Inspect `make_extreme_stiff_oscillator_12d()` (`run_bench.py:164–169`):
  ```python
  z = theta @ R
  u3 = z[3] - 0.35 * (z[4] ** 2 - 1.0)
  u5 = z[5] - 0.25 * (z[6] ** 2 - 1.0)
  ```
  The three stiff modes `z[0], z[1], z[2]` (scales `1e-3, 2e-3, 5e-3`) are **purely Gaussian and completely decoupled** from the nonlinear shear on `z[3..6]`. Their Hessian is **globally constant** across $\mathbb{R}^{12}$.
- Consequently: (i) evaluating the Lanczos Hessian at a noisy random anchor $a$ ($\sigma_a = 1.5$) incurs **zero Hessian mismatch** on the stiff modes, artificially inflating KM-MP's acceptance rate; and (ii) **global Exponential HMC** (Chao et al., 2015) or **NUTS with dense mass-matrix adaptation** (trivial in 12D) would solve this target directly without local Krylov-Magnus! A genuine test of *local* Krylov-Magnus requires spatially rotating/varying stiff curvature (e.g., coupling the stiff modes nonlinearly to the smooth coordinates).

### 2.4 Gradient-Cost Accounting Biases (`spatial_jit_km_hmc.py:1138–1155`)
1. **Curvature proxy HVP undercounted:** `position_curvature_proxy` (`spatial_jit_km_hmc.py:241–247`) evaluates `grad_u_bf16(q)` **and** `jax.jvp(grad_u_bf16, (q,), (v,))` (a full forward-over-reverse HVP, costing $\sim 2\text{--}3\times$ a gradient, plus the separate primal grad call), yet `bf16_grads_per_step` charges only **`1.0` `bf16` grad** (`0.25` `fp64`-equiv).
2. **Lanczos HVPs undercounted:** `fp64_grads_per_step` charges `1.0` `fp64` grad per Lanczos HVP (`m_eff`), when a forward-over-reverse HVP costs $\sim 2\text{--}3\times$ a gradient evaluation.
3. **Baseline gradient reuse ignored:** Standard `fp64` HMC is charged `n_leapfrog + 1 = 5` grads/step instead of `4` (caching the previous endpoint gradient).

### 2.5 Unfair Experimental Setup & Under-Converged Diagnostics
- **Unfair `dh_max` for DR/Adaptive baseline (`run_bench.py:1011` vs. `1079`):** Spatial-JIT KM-MP gets `dh_max = 0.9`, while `dr_adaptive_hmc` gets `dh_max = 0.45` (half as permissive!), artificially inflating its fallback rate and gradient cost.
- **Unfair initialization & overrides vs. BlackJAX NUTS (`run_sota_posteriordb.py:98–121` vs. `196–204`):** On `extreme_stiff_oscillator_12d`, KM-MP is initialized from **exact analytical draws**, given **exact analytical diagonal variances**, and given **hand-tuned overrides** (`tau_stiff=50`, `tau_mid=200`, `h_stiff=0.20`, `anchor_sigma=1.5`). BlackJAX NUTS is initialized from cold `N(0, 0.5^2 I)` ($500\times$ the stiff scale!) and must adapt from scratch.
- **Undisclosed per-target tuning (`run_bench.py:998–1000`):** `ill_cond_gaussian_100d` secretly uses `min(base_h * 1.5, 0.22)` and `q_0.80` instead of the reported `1.25 * base_h` and `q_0.90` (`main.typ:119, 247`).
- **Severely under-converged chains (`table1_main_bench.typ`):** Four of five standard targets have `Min-ESS` between **`4.8` and `12.7`** across 4 chains (barely 1–3 effective draws per chain!), yielding massive variance (`2.06 ± 0.75`, `2.69 ± 1.38`). And the "long `fp64` HMC reference" for Eight Schools (`main.typ:242`) is only `400` steps (`run_bench.py:590`), identical to the benchmark length!
- **Single-seed Table 4 & omitted wall time (`sota_posteriordb.json`):** Table 4 is a single seed (no uncertainty), omits CPU wall time (where KM-MP is slower than BlackJAX NUTS on **all 5 targets**: e.g., `5.68s vs 4.97s`, `8.12s vs 7.33s`), and omits that NUTS achieves nearly $2\times$ better SWD on Stiff Quartic Funnel (`0.084` vs. `0.158`).
- **Rounding-artifact ratios (`main.typ:349`):** On `extreme_stiff_oscillator_12d`, the exact ratio in `sota_posteriordb.json` is `14.857 / 0.06143 = 241.8x`, not `248x` (which comes from dividing rounded `14.86 / 0.06`). Similarly, Stiff Quartic Funnel is `25.2x`, not `25.5x`.
- **Unreproducible & contradictory T4 GPU paragraph (`main.typ:348`):** No script or JSON in `results/` backs these numbers; NUTS and KM-MP are run for different step counts (`200+200` vs `480`); and `0.44 s` at `7.2 ESS/s` implies `Min-ESS = 3.17` on the oscillator (contradicting Table 4's `356.6`!).
- **Clamping bug in permutation test (`run_bench.py:623`) & weak negative control (`table2_stress_test.typ`):** Clamping the unbiased energy-distance U-statistic at `0.0` before computing the permutation p-value forces `p = 1.000` whenever the unclamped statistic is negative. Moreover, in Table 2, the "Broken Guard" **PASSES** the invariance test on both Neal's Funnel (`p = 0.095`) and Rosenbrock (`p = 1.000`), and is omitted on the oscillator—weakening the empirical verification claim.
- **Mischaracterized sensitivity plateau (`main.typ:333` vs. `bench_summary.json:974–1062`):** At `tau_quantile = 80, mult = 1.0`, `boundary_bounce_rate = 49.6%`, `accept_rate = 0.461`, and `SWD = 0.762`; at `p95`, doubling `anchor_sigma` cuts `ESS/1kG` by $3\times$ (`3.32 -> 1.14`). That is not a "smooth rise into a broad plateau."

---

## 3. Positioning vs. WALNUTS, DR-HMC, and BlackJAX NUTS

1. **The "DR / Adaptive Leapfrog" baseline is neither WALNUTS nor DR-HMC:** `execute_dr_adaptive_hmc` (`run_bench.py:291–385`) is a custom 2-level fixed-trajectory (`4` vs `16` steps) bounce-guard sampler. Real **WALNUTS** (Bou-Rabee et al., 2025/2026) adapts dyadic micro-steps per macro-step inside a dynamic U-turn tree; real **DR-HMC** (Modi et al., 2024) uses the exact delayed-rejection acceptance probability without hard boundary bounces. Claiming to beat WALNUTS/DR-HMC by `2.5x–123x` based on this toy baseline (handicapped with half the `dh_max`) is unacceptable.
2. **Dense mass-matrix NUTS & global Exponential HMC are missing:** Because `extreme_stiff_oscillator_12d` has a globally constant stiff subspace in 12D, BlackJAX NUTS with dense mass-matrix adaptation (and Chao et al.'s Exponential HMC) must be included—or the target must be redesigned with *spatially varying* stiff curvature.
3. **Fixed-length HMC vs. NUTS:** Comparing fixed 4-step HMC against dynamic-tree NUTS is apples-to-oranges unless both total gradient evaluations and wall-clock ESS/s are reported transparently.

---

## 4. Presentation, Self-Containment, and Prose

- **Missing hyperparameters:** `n_fast = 4`, `n_stiff = 4`, $\Delta H_1 = \Delta H_2 = 0.9$, $R = 3\sqrt{d}$, $\omega_{\min} = 10^{-3}$, $h_{\mathrm{stiff}} = 0.6 h_{\mathrm{fast}}$, Phase-1 dual-averaging iterations/targets, and the exact pass/fail thresholds of `gate_t2_exact_start_invariance` (`max_swd`, `max_mean_diff`) are all omitted from the manuscript.
- **Inconsistent uncertainty reporting:** Fig. 1 caption (`main.typ:259`) reports `mean ± SE` while Table 1 (`main.typ:264`) reports `mean ± SD` for the same 3-seed data; `Wall (ms)` in Table 1 silently drops seed 0 (averaging only 2 seeds) without stating $n=2$.
- **Formatting polish:** Table 2 header uses plain text `tau1/tau2` instead of math `$\tau_1/\tau_2$`; duplicate WALNUTS citations (`@bou-rabee2026walnuts @bourabee2025walnuts`, `main.typ:39`); Introduction (`main.typ:34`) highlights *centered* Eight Schools while Table 1 evaluates *non-centered* Eight Schools (`main.typ:242`).

---

## 5. Ranked Action Items

### Must-Fix (Blockers for Acceptance)
1. **Implement genuine `bf16` force evaluation (or drop the `bf16` speedup claim):** Replace `make_bf16_log_prob` (`run_bench.py:187–194`) with true `bfloat16` log-density evaluation, or honestly frame it as I/O-quantized `fp64` and remove the unsubstantiated `0.25x` cost discount.
2. **Fix Eq. (3) and Proposition 1 mathematically (`main.typ:93–118`):** Replace $\det \nabla \Phi_{\mathrm{fast}} \equiv 1$ with Lebesgue measure preservation (a.e. unit Jacobian), remove the false IEEE-754 "identically" claim in the proof, and define $\tilde{H}(q) u(q)$ as the quantized HVP of smooth $U$ rather than $\nabla g_{\mathrm{bf16}}(q)$.
3. **Redesign the $\kappa = 10^6$ target to have *spatially varying* nonlinear stiffness** (`run_bench.py:142–184`) and include a genuinely multiscale target where all 3 tiers (`F_1`, `F_2`, `S`) are simultaneously active (e.g., $20\%$–$60\%$ each) AND where 3-Tier KM-MP beats Pure `bf16` HMC.
4. **Fix all benchmark unfairnesses and accounting bugs:**
   - Charge realistic HVP costs ($\ge 2\times$ grad) for both `position_curvature_proxy` and Lanczos HVPs (`spatial_jit_km_hmc.py:1138–1155`), and report raw `fp64` + `bf16` + HVP counts separately alongside wall time.
   - Give `dr_adaptive_hmc` the same `dh_max = 0.9` as KM-MP (`run_bench.py:1079`), and either implement real DR-HMC / WALNUTS or rename the baseline accurately to "2-Level Reversible Sub-Stepping HMC."
   - Remove exact-init / exact-variance / hardcoded overrides for KM-MP vs. NUTS in `run_sota_posteriordb.py:98–121`, add dense-mass-matrix NUTS, and run $\ge 3$ seeds.
   - Increase `n_steps` (e.g., $\ge 2000$–$4000$) so `Min-ESS` exceeds 100 on all targets, and use a genuinely long reference chain for Eight Schools (`run_bench.py:590`).
5. **Fix or remove the unreproduced T4 GPU paragraph (`main.typ:348`):** Either add a reproducible script + JSON with matched step counts and resolve the `7.2 ESS/s` vs `356.6 Min-ESS` contradiction, or delete the paragraph.
6. **Fix Algorithm 1 control flow (`main.typ:221–223`)** so Tier-1 failures with $\sigma_0 \le \tau_1$ fall through to Tier 2 and Tier-2 failures fall through to Tier 3.
7. **Fix the permutation test clamping bug (`run_bench.py:623`)** by permuting the unclamped energy-distance U-statistic.

### Should-Fix
8. **Add an ergodicity / irreducibility discussion** after Theorem 2 (`main.typ:212`) explaining how OU refreshment enables cross-boundary transitions between $Q_1$, $Q_2 \setminus Q_1$, and $Q_2^c$, and fix "exact detailed balance" $\to$ "skew-detailed balance / $\pi$-invariance" (`main.typ:185, 211`).
9. **Fix `w2` masking in `krylov_magnus_integrate` (`spatial_jit_km_hmc.py:482–495`)** (`w2 = jnp.where(pos, omegas**2, 0.0)`) so $\tilde{H}_0 + \tilde{R} \equiv \tilde{H}$ holds identically in code, and rename "MGS-Lanczos" to "CGS-reorthogonalized Lanczos" (`main.typ:54, 170, 224`).
10. **Correct the Discussion (`main.typ:359`) and Sensitivity (`main.typ:333`) prose:** Explicitly acknowledge that Pure `bf16` HMC beats 3-Tier KM-MP on all 5 standard targets, report the 49.6% bounce rate at `p80` and 3x drop at `2.0x` anchor width, and report NUTS's superior SWD (`0.084` vs `0.158`) on Stiff Quartic Funnel (`main.typ:349`).
11. **Disclose all hyperparameters and per-target overrides** (`n_fast`, `n_stiff`, $\Delta H_k$, $R$, $\omega_{\min}$, `ill_cond_gaussian_100d` overrides, and `gate_t2` thresholds) in a dedicated table or appendix.

### Minor
12. **Fix exact ratios (`main.typ:349`):** Change `248x` $\to$ `242x` and `25.5x` $\to$ `25.2x` (computed from unrounded JSON values).
13. **Standardize SD vs. SE** across Fig. 1 and Table 1, note $n=2$ post-JIT seeds for `Wall (ms)` in Table 1, and add CPU `wall_s` to Table 4.
14. **Typst/citation cleanup:** Math-format `$\tau_1/\tau_2$` in `table2_stress_test.typ:8`, deduplicate WALNUTS BibTeX citations (`main.typ:39`), and clarify centered vs. non-centered Eight Schools between Section 1 and Section 3.
