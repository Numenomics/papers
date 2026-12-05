# Adversarial Peer Review — Paper 4: *Lévy-Curl Transport*

**Target Manuscript:** `papers/04-levy-curl-transport/manuscript/main.typ`  
**Audited Artifacts:** `results/tables/{ablation_main,multimodal_tvd,sota_posteriordb}.typ`, `results/bench_summary.json`, `results/bench_results.csv`, `results/sota_posteriordb.json`, `code/python/levy_curl_transport.py`, `code/python/run_bench.py`, `code/python/run_sota_posteriordb.py`  
**Reviewer Persona:** ICML / ICLR / NeurIPS Reviewer #2 (Adversarial, Rigorous, Constructive)  
**Overall Recommendation:** **Reject / Major Revision** (Strong core engineering idea, but currently blocked by a mathematically false Theorem 2, a confounded non-factorial ablation, XLA compile-time contamination in reported timings, false-confidence interpretation of terminal Pareto $\hat{k}$ under near-every-step cloning, an unverified GPU claim, and a single-seed/unfair external comparison.)

---

## Executive Summary

The paper proposes **Adaptive Lévy-Curl Transport**, a finite-$K$ Feynman–Kac importance-sampling bridge combining Chambers–Mallows–Stuck (CMS) normal-scale $\alpha_k$-stable subordination, a low-rank skew-symmetric curl gauge, Fisher–Rao $\beta_k$ re-spacing, adaptive Student-$t$ base calibration, antithetic noise coupling, and frozen proportional partial resampling ("partial WFR cloning"). The strict two-phase freeze (`plan_key` $\perp$ `exec_key`) and the augmented-space exactness of discrete Girsanov–Jarzynski weights (Theorem 1) and finite-$N$ unbiasedness under partial cloning + antithetic coupling (Theorem 3) are clean, practical, and genuinely sound (modulo minor measure-theoretic fixes).

However, as written, the paper has **six deal-breaking flaws** that would trigger a decisive reject at ICML/ICLR/NeurIPS:

1. **Theorem 2 is mathematically false as stated:** It claims a *pathwise* identity $\log G_k = \Delta t_k(\partial_t \log \tilde{\gamma}_t + \nabla \cdot v_t + v_t^\top \nabla \log \tilde{\gamma}_t) + O(\Delta t_k^{3/2})$, while the proof quietly takes a conditional expectation $\mathbb{E}[\Delta x \Delta x^\top \mid \tau_k]$ (the pathwise fluctuation is $O(\Delta t_k)$, not $O(\Delta t_k^{3/2})$), misstates the remainder order for $\alpha < 2$ (where $\Delta t_k^2 \|\Delta x\| / \sigma_k^2 = O(\Delta t_k^{2 - 1/\alpha})$ with $2 - 1/\alpha < 3/2$), and ignores that score taming ($\kappa_{\text{tame}} = 0.35$) breaks $\nabla \cdot (\tilde{J}_k \tilde{s}_k) = 0$ in the implemented algorithm.
2. **Terminal Pareto $\hat{k}$ and ESS exhibit severe false confidence under near-every-step cloning:** Adaptive Lévy-Curl + WFR clones on **20–23 out of 23 steps** on `gmm_4mode_10d`, `rosenbrock_10d`, and `neals_funnel_10d`, resetting weight dispersion right before termination. Consequently, terminal $\hat{k} < 0.70$ and high terminal ESS mask catastrophic evidence errors (`rosenbrock_10d`: $\log Z$ bias $-3.16$ nats, RMSE $3.359$, yet $\hat{k} = 0.49$; `neals_funnel_10d`: $\log Z$ RMSE $1.827$—*worst of all 5 variants*—yet $\hat{k} = 0.44$ and ESS $46.5\%$). Moreover, per-seed `bench_results.csv` shows `neals_funnel_10d` seed 2 actually fails with $\hat{k} = 0.90 > 0.70$.
3. **The "5-variant factorial ablation" is heavily confounded and lacks the crucial `Adaptive Gaussian + WFR` control:** Seven mechanisms change simultaneously between Variant 4 (`Fixed Lévy-Curl + WFR`) and Variant 5 (`Adaptive Lévy-Curl + WFR`). Because `Lévy Only` and `Lévy + Curl` actually *underperform* `Gaussian Bridge` on `student_t_10d` and `gmm_4mode_10d`, the experiments do not establish that Lévy subordination or curl gauges—rather than adaptive base calibration, Fisher–Rao $\beta_k$, antithetic coupling, and proportional WFR—drive the gains.
4. **Wall-clock timings in Table 2 are contaminated by cold JAX/XLA compilation:** `Gaussian Bridge` runs first on every target in `run_bench.py`, absorbing $\sim$14–16 s of XLA JIT compilation on seed 0 (seeds 1–3 take $0.73$–$1.16$ s). Table 2 reports `4.42 s` and `5.15 s` for Gaussian Bridge vs. `0.92 s` and `1.00 s` for Adaptive Lévy-Curl, creating a spurious $5\times$ speedup illusion when post-JIT Gaussian Bridge is actually equal or faster.
5. **External comparison (Table 3) is single-seed ($n=1$), unfair to BlackJAX SMC, and contains an unverifiable GPU throughput paragraph:** `sota_posteriordb.json` uses only `seed = 0` (undisclosed in the text/caption), compares a gradient-based $N=1024$ sampler against a gradient-free RWMH BlackJAX SMC with half the particles ($N=512$), and Section 5.2 (line 354) cites T4 GPU ESS/s numbers that do not exist in any artifact and appear to divide raw $N=512$ by time for SMC while reporting IS-ESS for Lévy-Curl.
6. **Implementation–equation mismatches:** The curvature loss in `levy_curl_transport.py` (line 624) subtracts `dmu_ws[1:] - dmu_ws[:-1]` across particle slots *without* tracking ancestor permutations after WFR cloning (invalidating the trajectory-curvature interpretation whenever WFR is active), and Eq. (4)/Eq. (7) mismatch the code's use of $\tilde{s}_{k-1}$ vs. $\tilde{s}_k$.

---

## 1. Mathematical Soundness Audit

### 1.1 Theorem 1 (*Zero Finite-$K$ Discretization Bias*, `main.typ` L175–L196)
- **Verdict:** **Substantially sound**, with two technical gaps to tighten.
- **Gap 1 (Integrability condition for Fubini, L176–L179):** The statement says "for every integrable test function $f: \mathbb{R}^d \to \mathbb{R}$" without specifying the measure. It must specify $f \in L^1(\tilde{p})$ (i.e., $\int_{\mathbb{R}^d} |f(x)| \tilde{p}(x)\,dx < \infty$) so that Tonelli on $|f|$ justifies Fubini on $f$. Also note explicitly that $\tilde{p}(x) = \exp(\ell(x)) > 0$ and $p_0(x) > 0$ everywhere so no division by zero occurs in $G_k$.
- **Gap 2 (Implementation deviation via log-density clipping, `levy_curl_transport.py` L341–L350):** `_safe_target_vg` replaces $\ell(x)$ with `jnp.clip(lp, -1e6, 1e6)` and sets non-finite values to `-1e6`. Strictly speaking, $\exp(\text{clip}(\ell(x), -10^6, 10^6))$ is not integrable on $\mathbb{R}^d$ (bounded below by $e^{-10^6}$ at infinity). While harmless in float64 inside a moderate radius, on targets like Rosenbrock or Neal's funnel where large Lévy jumps can hit $\ell(x) < -10^6$, the exactness guarantee applies to the clipped potential, not the true $\tilde{p}$. Mention this numerical safeguard transparently.

### 1.2 Theorem 2 (*Pathwise Liouville Cancellation and Exact Curl-Gauge Invariance*, `main.typ` L198–L230)
- **Verdict:** **FALSE AS STATED — Must be rewritten and re-proved.**
- **Error A (Pathwise vs. Conditional Expectation, L201 & L223):**
  The theorem asserts the *pathwise* equation:
  $$\log G_k = \Delta t_k (\partial_t \log \tilde{\gamma}_t + \nabla \cdot v_t + v_t^\top \nabla \log \tilde{\gamma}_t) + O(\Delta t_k^{3/2}).$$
  Yet the proof (L223) substitutes $\mathbb{E}[\Delta x \Delta x^\top \mid \tau_k] = \sigma_k^2 C_k + O(\Delta t_k^2)$ into the cross term $+\frac{\Delta t_k}{\sigma_k^2}\Delta x^\top A_k (\nabla v_t) \Delta x$ to obtain $+\Delta t_k (\nabla \cdot v_t)$. Pathwise, writing $\Delta x = \sigma_k L_k \epsilon_k + \Delta \mu_k^+$, this term equals
  $$\Delta t_k \, \epsilon_k^\top L_k^{-1} (\nabla v_t) L_k \epsilon_k + O(\Delta t_k \|\Delta x\|) = \Delta t_k (\nabla \cdot v_t) + \underbrace{\Delta t_k \left(\epsilon_k^\top L_k^{-1}(\nabla v_t) L_k \epsilon_k - \nabla \cdot v_t\right)}_{= O_p(\Delta t_k), \text{ NOT } O(\Delta t_k^{3/2})}.$$
  Thus, Eq. (L201) **cannot hold pathwise**—only the score-displacement cancellation $\pm \frac{1}{2}\Delta x^\top(s_{k-1} + s_k)$ is pathwise, while the Liouville divergence identity holds only in **conditional expectation** $\mathbb{E}[\log G_k \mid x_{k-1}, \tau_k]$ (or with an explicit zero-mean $O(\Delta t_k)$ martingale fluctuation term).
- **Error B (Incorrect remainder order for $\alpha \in (1, 2)$, L199–L202):**
  With $\sigma_k^2 = 2 (\Delta t_k)^{2/\alpha} \tau_k$ and $\|\Delta x\| = O(\Delta t_k^{1/\alpha})$, expanding the quadratic norm difference $\frac{\|L_k^{-1}\Delta \mu_k^+\|_2^2 - \|L_k^{-1}\Delta \mu_k^-\|_2^2}{2\sigma_k^2}$ produces the term
  $$\frac{\Delta t_k^2}{2\sigma_k^2}\left(\|L_k^{-1} v^+\|_2^2 - \|L_k^{-1} v^-\|_2^2\right) = O\!\left(\frac{\Delta t_k^2 \cdot \Delta t_k^{1/\alpha}}{\Delta t_k^{2/\alpha}}\right) = O(\Delta t_k^{2 - 1/\alpha}).$$
  For $\alpha < 2$, $2 - 1/\alpha < 3/2$ (e.g., at $\alpha = 1.45$, $2 - 1/\alpha \approx 1.31$). Even in conditional expectation, the proof must explicitly track $\mathbb{E}[\cdot \mid x_{k-1}, \tau_k]$ for all three terms in the expansion of $\|L_k^{-1}\Delta\mu_k^+\|^2 - \|L_k^{-1}\Delta\mu_k^-\|^2$ and state that the asymptotic holds for *fixed* $\tau_k > 0$ (it is not uniform in $\tau_k$, since $\mathbb{E}[\tau_k] = \infty$ for uncapped $\alpha < 2$).
- **Error C (Overclaiming zero Liouville error under score taming, L11, L42, L203–L209, L359):**
  Theorem 2 proves $\nabla \cdot (\tilde{J}_k s_k) = 0$ only for the **untamed** score ($\kappa_{\text{tame}} = 0$). However, the implemented curl field uses the state-dependently tamed score $\tilde{s}_k(x) = \psi_k(x) s_k(x)$ with $\kappa_{\text{tame}} = 0.35$. While $(\tilde{J}_k \tilde{s}_k)^\top s_k = \psi_k(x) s_k^\top \tilde{J}_k s_k \equiv 0$ still holds identically, the divergence does **not** vanish:
  $$\nabla \cdot (\tilde{J}_k \tilde{s}_k(x)) = (\nabla \psi_k(x))^\top (\tilde{J}_k s_k(x)) \neq 0.$$
  Abstract (L11), Introduction (L42), and Conclusion (L359) claim "zero first-order Liouville marginal error" for the implemented tamed field without qualifying that this holds only in the untamed regime ($\kappa_{\text{tame}} = 0$, or in the core where $\kappa_{\text{tame}}(\eta_k + \Delta t_k)\|L_k^\top s_k\| \ll 1$).
- **Error D (Forward/backward score index mismatch between Eq. (4)/(7) and code):**
  Eq. (4) (L105) defines $w_\phi^{\text{curl}}(x, t_k) := \tilde{J}_k \tilde{s}_k(x; \sigma_k^2)$ and Eq. (7) (L128) uses $w_\phi^{\text{curl}}(x, t_k)$ in $\Delta \mu_k^+$, whereas `levy_curl_transport.py` (L453–L486) evaluates $w_\phi^{\text{curl}}$ with $\tilde{s}_{k-1}(x_{k-1})$ in the forward step and $\tilde{s}_k(x_k)$ in the backward step. Align the notation in Eq. (4)/(7) and note the $O(\Delta t_k \Delta \beta_k)$ shift in Theorem 2.

### 1.3 Theorem 3 (*Finite-$N$ Unbiasedness Under Partial WFR Cloning and Antithetic Coupling*, `main.typ` L232–L260)
- **Verdict:** **Core proof is sound and genuinely nice**, with two minor technical fixes needed.
- **Fix 1 ("Bounded measurable" $\to$ "Nonnegative measurable", L244 & L255):** The proof assumes $f$ is *bounded* measurable (L244), then applies backward induction starting from $f_K \equiv 1$ with $f_{k-1}(x) = \mathbb{E}[G_k(x, x_k, \tau_k) f_k(x_k) \mid x]$. However, $f_{k-1}(x)$ is **not bounded** in general (e.g., on heavy-tailed targets or mismatched bases); it is **nonnegative** measurable. Replace "bounded measurable" with "nonnegative measurable" and invoke Tonelli's theorem.
- **Fix 2 (Explicitly track the prefix $Z_{k-1}^+ = \exp(\sum_{j=1}^{k-1} \Delta \log \hat{Z}_j)$ in the induction):** Since $Z_{k-1}^+$ is $\mathcal{F}_{k-1}^+$-measurable, it factors cleanly out of $\mathbb{E}[\cdot \mid \mathcal{F}_{k-1}^+]$; writing this explicitly makes the backward induction completely airtight.

### 1.4 Additional Mathematical / Algorithmic Discrepancies
- **Broken curvature loss under WFR cloning (`levy_curl_transport.py` L624 vs. `main.typ` Eq. (10) L268–L270):**
  1. In `main.typ` L270, the authors rightly switch $\mathcal{L}_{\text{LV}}$ to per-step variance when WFR is active because it is "invariant to ancestor permutations." Yet on the very next line (`levy_curl_transport.py` L624), `curv_loss = jnp.mean(jnp.sum((dmu_ws[1:] - dmu_ws[:-1]) ** 2, axis=-1))` subtracts step $k+1$ and step $k$ **along the raw particle index** without tracking ancestor indices! Whenever cloning occurs at step $k$, particle slot $i$ at step $k+1$ is a *different trajectory* from slot $i$ at step $k$, so `curv_loss` penalizes differences between unrelated particles.
  2. Eq. (10) writes $\|L_k^{-1}(\Delta \mu_{k+1}^+ - \Delta \mu_k^+)\|_2^2$, whereas the code computes $\|L_{k+1}^{-1} \Delta \mu_{k+1}^+ - L_k^{-1} \Delta \mu_k^+\|_2^2$, and omits the $L_2$ regularization term `reg_loss` (L625–L629).
- **Circular notation in Eq. (9) (L165):** $\lambda_k = \lambda_{\max}(\dots)^{0.75} \mathbf{1}[\lambda_k \ge 0.05]$ defines $\lambda_k$ in terms of itself. Define $\tilde{\lambda}_k$ first, then $\lambda_k = \tilde{\lambda}_k \mathbf{1}[\tilde{\lambda}_k \ge 0.05]$.
- **CMS characteristic function verification (L91–L95):** Verified as exact—for the CMS formula with $U \sim \text{Unif}(0,\pi)$, $E \sim \text{Exp}(1)$, $\mathbb{E}[e^{-\lambda \tau}] = \exp(-\lambda^{\alpha/2})$, so $\sigma_k^2 = 2(\Delta t_k)^{2/\alpha_k}\tau_k$ yields $\exp(-\Delta t_k \|C_k^{1/2}\omega\|_2^{\alpha_k})$ and recovers $\sigma_k^2 = 2\Delta t_k$ at $\alpha_k = 2$.

---

## 2. Claims vs. Exact Numbers & Experimental Integrity Audit

### 2.1 False-Confidence Pathology of Terminal Pareto $\hat{k}$ and ESS
- The headline claim (Abstract L11, Section 5.2 L335, Conclusion L359) is that Adaptive Lévy-Curl + WFR is "the only variant with reliable Pareto $\hat{k} < 0.70$ on all five targets ($0.29$ to $0.61$)."
- **Contradiction #1 (Per-seed failure hidden by 4-seed mean):** In `bench_results.csv` L100, on `neals_funnel_10d`, seed 2 has **`pareto_khat = 0.8984` ($> 0.70$)**, while seed 1 has `-0.1219` (yielding `0.44 ± 0.43`). Table 1 omits SDs for $\hat{k}$, concealing this failure.
- **Contradiction #2 (Terminal $\hat{k}$ and ESS are invalidated by near-every-step cloning):** In `bench_results.csv`, Adaptive Lévy-Curl + WFR executes partial WFR cloning on **20–23 out of 23 steps** on `gmm_4mode_10d`, `rosenbrock_10d`, and `neals_funnel_10d`. Cloning multiplies $\log w_k$ by $(1 - \lambda_k)$ at almost every step, pushing accumulated path-weight variance into ancestral collapse and $\sum_k \Delta \log \hat{Z}_k$ while leaving artificially flat terminal weights $w_K$. The data prove this false confidence directly:
  - `rosenbrock_10d`: Terminal $\hat{k} = 0.49$ ("reliable") and ESS $= 20.1\%$, yet $\log Z$ bias is **`-3.159` nats** (`RMSE = 3.359`, i.e., $Z$ off by $>23\times$)!
  - `neals_funnel_10d`: Terminal $\hat{k} = 0.44$ ("reliable") and ESS $= 46.5\%$ (highest of all variants), yet $\log Z$ RMSE is **`1.827`** (bias `-1.612`)—the **WORST** of all five variants (worse than Gaussian Bridge `1.044`, Lévy Only `0.796`, Lévy + Curl `0.859`, and Fixed `1.142`)!
  - `eight_schools_noncentered` (Table 3): Terminal $\hat{k} = -0.16$ ("perfect"), yet posterior moment error is `RMS z = 0.720` and `SD err = 0.409` (over $2\times$ worse than BlackJAX SMC).
- **Fix:** Terminal PSIS $\hat{k}$ cannot be cited as a global reliability certificate when cloning occurs on 20+/23 steps. Report **genealogical diversity** (fraction of unique ancestors from $t=0$), **max step-wise $\hat{k}$**, and explicitly discuss why terminal $\hat{k}$ under-reports path-space degeneracy under frequent resampling.

### 2.2 XLA JIT Compilation Contamination in Wall-Clock Timings
- In `run_bench.py` (L213–L242), `Gaussian Bridge` is always executed first on each target without XLA warmup. Inspecting `bench_results.csv`:
  - `student_t_mix_10d`, `gaussian_bridge`: seed 0 = **`15.09 s`**, seeds 1–3 = `0.88, 0.92, 0.78 s` (post-JIT mean **`0.86 s`**).
  - `gmm_4mode_10d`, `gaussian_bridge`: seed 0 = **`17.57 s`**, seeds 1–3 = `1.16, 0.93, 0.95 s` (post-JIT mean **`1.01 s`**).
- Subsequent variants reuse the compiled XLA graph (because `use_gaussian_base`, `curl_scale`, etc. are traced JAX arrays). Thus Table 2 (`multimodal_tvd.typ` L10, L15) reports `4.42 s` and `5.15 s` for Gaussian Bridge vs. `0.92 s` and `1.00 s` for Adaptive Lévy-Curl—a **purely artifactual $5\times$ speedup** caused by cold JIT on seed 0. (Similarly, in `sota_posteriordb.json`, Adaptive Lévy-Curl runs first and takes `6.11`–`10.65 s` on CPU, and wall-clock times are omitted from Table 3.)

### 2.3 Confounded "Factorial" Ablation & Selective Reporting
- **Not a factorial ablation:** Between `Fixed Lévy-Curl + WFR` and `Adaptive Lévy-Curl + WFR`, **seven** changes occur simultaneously (`use_adaptive_base`, adaptive $\nu_0$, adaptive $\tau_{\max}$, `use_dynamic_alpha`, `use_adaptive_beta`, `use_antithetic`, `use_proportional_wfr`, plus `wfr_ess_thresh` $0.50 \to 0.65$ and `wfr_max_strength` $0.50 \to 0.75$).
- **Missing decisive control (`Adaptive Gaussian Bridge + WFR`):** Notice in Table 1 that adding raw Lévy noise (`Lévy Only`) and curl (`Lévy + Curl`) *hurts* performance compared to `Gaussian Bridge` on `student_t_10d` (RMSE `0.125` $\to$ `0.239` / `0.219`) and catastrophically on `gmm_4mode_10d` (RMSE `0.553` $\to$ `6.565` / `7.559`, TVD `0.141` $\to$ `0.641` / `0.601`). Without an **`Adaptive Gaussian Bridge + WFR`** control (same adaptive base, Fisher–Rao $\beta_k$, antithetic coupling, and proportional WFR, with $\alpha_k \equiv 2$ and no curl), it is impossible to verify that Lévy subordination or curl gauges contribute positively over an equally well-engineered Gaussian SMC bridge.
- **Selective omission of regressions on `student_t_mix_10d`:** Section 5.2 (L336) highlights `student_t_mix_10d` $\log Z$ RMSE (`0.144`) and ESS (`20.7%`) while omitting that Adaptive Lévy-Curl + WFR has the **worst SWD (`4.69 ± 3.51`, due to seed 1 = `9.94`)** and **worst Mode TVD (`0.144 ± 0.050` vs. Gaussian Bridge `0.087 ± 0.030`)** of all five variants!
- **Minor arithmetic rounding discrepancies:**
  - L336: "$12.8\times$ Gaussian" on `gmm_4mode_10d` uses rounded table values (`38.4 / 3.0`), whereas exact JSON (`0.38441 / 0.03049`) is `12.61×`.
  - L336: "$2.8\times$ Gaussian" on `student_t_mix_10d` (`0.2067 / 0.07521 = 2.75×`).

### 2.4 Single-Seed Table 3 & Unverifiable GPU Throughput Claim
- **Undisclosed $n = 1$ in Table 3:** `sota_posteriordb.json` (L7–L9) runs only **`seeds = [0]`**. Neither Section 5.3 nor the Table 3 caption discloses this. Worse, seed 0 happens to be unusually favorable for Adaptive Lévy-Curl on `student_t_mix_10d` (SWD `2.77` vs. 4-seed mean `4.69`; $|\log \hat{Z}| = 0.046$ vs. 4-seed RMSE `0.144`) and `gmm_4mode_10d` (TVD `0.059` vs. 4-seed mean `0.098`; SWD `0.25` vs. `0.40`).
- **Unverifiable & inconsistent GPU throughput paragraph (L354):**
  - No script, JSON, or CSV in the repository backs the NVIDIA T4 GPU numbers (`539.5` ESS/s, `19,257` ESS/s, `124.4` ESS/s, etc.).
  - Arithmetic check reveals two red flags: (a) for Adaptive Lévy-Curl on `student_t_10d`, $539.5 \times 1.23 \approx 664$ ESS (and $19257 \times 0.034 \approx 655$ ESS), whereas `bench_summary.json` reports mean ESS $= 40.3\% \times 1024 = 413$ (max $472$ across all 4 seeds)—indicating a different $N$, float32, or different config; (b) for BlackJAX SMC, $124.4 \times 4.12 = 512.5$ and $117.1 \times 4.37 = 511.7$, proving the authors divided raw $N_{\text{SMC}} = 512$ by wall time (assuming 100% ESS for post-resampling SMC particles!), which is an invalid apples-to-oranges comparison against IS-ESS.

---

## 3. Positioning vs. Competitors (DLPM / CMCD / NETS / SCLD / LLMC / BlackJAX SMC)

1. **Strawman "CMCD baseline" (L296, Table 1):** Labeling the internal `gaussian_bridge` (8 planning iterations $\times$ 4 Adam steps = 32 gradient steps on a 24-unit MLP, no resampling) as `"Gaussian Bridge (CMCD baseline)"` misrepresents CMCD (Vargas et al., 2024), which trains substantially deeper networks for hundreds/thousands of iterations. Furthermore, **no actual external neural transport baseline** (CMCD, SCLD, NETS, RDSMC, SLIPS) is run experimentally. Either run at least one faithful external controlled-diffusion baseline (e.g., SCLD or CMCD/NETS) or drop the "(CMCD baseline)" label and accurately call it "Internal Gaussian Bridge Baseline."
2. **Unfair BlackJAX SMC baseline (`run_sota_posteriordb.py` L198–L205, `main.typ` L343):**
   - BlackJAX SMC is configured with **$N = 512$ particles** (half of Lévy-Curl's $N = 1024$) and **5 random-walk Metropolis (RWMH) steps** per temperature—a **gradient-free** kernel—while Adaptive Lévy-Curl uses **$51{,}200$ target gradient evaluations** ($25{,}600$ in Phase 1 + $25{,}600$ in Phase 2).
   - Comparing a gradient-based $N=1024$ sampler against a gradient-free RWMH SMC sampler with $N=512$ (which takes only 4–13 temperatures) is not a credible SOTA comparison. At minimum, match $N=1024$, use a gradient-based mutation kernel (MALA or HMC) in BlackJAX SMC, and report total target log-density/gradient evaluations (NFE/NGE) for all methods.
3. **Fair & honest positioning vs. DLPM and LLMC (L36, Table `tab:competitors`):** The paper does a commendable job explicitly crediting DLPM (Shariatian et al., 2025) for normal-scale $\alpha$-stable subordination in discrete-time generative diffusion and distinguishing LLMC (Behme & Lütke Schwienhorst, 2026) as asymptotic jump MCMC. Minor nit: LLMC is described in Table `tab:competitors` (L63) as strictly "Compound Poisson"—soften to "Jump / compound-Poisson SDE" if appropriate.
4. **Missing classical citations for reused components:**
   - **Fisher–Rao / thermodynamic-length annealing** (L157–L161): Cite Gelman & Meng (1998) and Syed et al. (2022, *Non-reversible parallel tempering*) for equalizing $\Delta \beta_k \sqrt{\operatorname{Var}_{\gamma_k}(\Delta E)}$.
   - **Partial / tempered SMC resampling** (L110–L117): Cite prior partial/tempered resampling literature in SMC (e.g., Liu & Chen 1998; Chopin & Papaspiliopoulos 2020) and clarify the exact mathematical link between Eq. (5) and the continuous-time WFR birth–death PDE—currently "WFR" reads mostly as rebranding of tempered SMC resampling.
   - **Skew-symmetric curl matrices in ML sampling** (L74): Cite Ma, Chen & Fox (2015, *A Complete Recipe for Stochastic Gradient MCMC*) alongside Hwang/Lelièvre/Duncan.

---

## 4. Presentation, Self-Containment, and Prose

1. **Duplicate list numbering & count mismatch (L350–L355):** L350 says *"Three findings stand out from this comparison:"*, followed by **four** items numbered `1.`, `2.`, `3.`, `3.` (L352–L355).
2. **Undefined "Matrix-SL" jargon (L169, L278, L296–L297):** The term "Matrix-SL" is used repeatedly without ever being defined or cited. Either expand and define it self-containedly (with the exact Huber-damped covariance and eigen-boost equations from `_adapt_all_covs`, `levy_curl_transport.py` L644–L676) or rename it to "anisotropic covariance control."
3. **Missing implementation details needed for reproducibility:** The manuscript omits:
   - Drift MLP architecture (1 hidden layer, 24 units, `tanh`, `x_white` clipped to `[-20, 20]`), `0.5 * tanh(U_k)` / `0.5 * tanh(V_k)` / `tanh(alpha_s)` parameterizations, Adam hyperparameters (`lr=2e-2`, $\beta_1=0.9, \beta_2=0.99$, grad clip `[-5, 5]`), `lambda_curv=1e-2`, $L_2$ decay `1e-4`, `tame_kappa=0.35`, and `tau_min=1e-4`.
   - Exact mathematical definitions of `RMS z`, `SD err`, and the five analytical benchmark densities (including mode weights `[0.15, 0.25, 0.35, 0.25]` and Rosenbrock/funnel formulas).
4. **Heavy notation overloading:**
   - $\gamma_k$: unnormalized bridge density $\tilde{\gamma}_k$ (L80), CMS stability index $\gamma_k = \alpha_k / 2$ (L89), and eigen-boost exponent $\gamma_k^{\text{boost}}$ (L95).
   - $\tau$: subordinator draw $\tau_k$, cap $\tau_{\max}$, tail diagnostic $\tau_{\text{tail}}$, and ESS threshold $\tau_{\text{ESS}}$.
   - $L_k$: backward transition kernel $L_{k-1}(x_{k-1} \mid x_k, \tau_k)$ (L124) AND Cholesky factor $L_k$ of $C_k = L_k L_k^\top$ (L95, L133).
   - $\Lambda_k$: covariance eigenvalues (L95) AND cumulative Fisher–Rao length (L161).
   - $\kappa$: taming strength $\kappa_{\text{tame}}$ (L99) AND PRNG keys $\kappa_{\text{plan}}, \kappa_{\text{exec}}$ (L259).
5. **High-dimensional scalability blind spot:** All experiments are in $d \le 10$ ($d \in \{5, 6, 10\}$). The dense $O(K d^3)$ eigendecomposition/Cholesky adaptation of $C_k = L_k L_k^\top$ and the $O(d^2)$ storage per step will bottleneck at $d \ge 100$. Add a brief complexity and scalability discussion (or a $d=50/100$ diagonal/low-rank test).

---

## 5. Ranked Actionable Checklist

### Must-Fix (Blocking Acceptance)
1. **Fix Theorem 2 (`main.typ` L198–L230, Abstract L11, Intro L42, Conclusion L359):**
   - Restate Eq. (L201) as a **conditional expectation** $\mathbb{E}[\log G_k \mid x_{k-1}, \tau_k]$ (or include the explicit $O_p(\Delta t_k)$ zero-mean quadratic fluctuation $\Delta t_k(\epsilon_k^\top L_k^{-1}(\nabla v_t)L_k \epsilon_k - \nabla \cdot v_t)$) for fixed $\tau_k > 0$.
   - Correct the remainder order for $\alpha \in (1, 2)$ (track $O(\Delta t_k^{2 - 1/\alpha})$ pathwise / $O(\Delta t_k^2)$ in expectation).
   - Explicitly qualify that $\nabla \cdot (\tilde{J}_k s_k) = 0$ holds in the untamed regime ($\kappa_{\text{tame}} = 0$), whereas taming ($\kappa_{\text{tame}} > 0$) preserves orthogonality $(\tilde{J}_k \tilde{s}_k)^\top s_k = 0$ but introduces a nonzero divergence $(\nabla \psi_k)^\top (\tilde{J}_k s_k)$.
   - Reconcile $\tilde{s}_{k-1}$ vs. $\tilde{s}_k$ between Eq. (4)/(7) and `levy_curl_transport.py` L453–L486.
2. **Add the `Adaptive Gaussian Bridge + WFR` control and de-confound the ablation (`run_bench.py`, Section 5.1–5.2, Table 1):**
   - Add an `Adaptive Gaussian + WFR` variant (same adaptive base, Fisher–Rao $\beta_k$, antithetic coupling, and proportional WFR, with $\alpha_k \equiv 2$ and no curl) plus at least a leave-one-out ablation of curl gauge and dynamic $\alpha_k$ from Variant 5. Rename "factorial ablation" to "ablation study" unless a full factorial design is run.
3. **Fix wall-clock timing contamination (`run_bench.py`, Table 2 `multimodal_tvd.typ`):**
   - Add an explicit XLA warmup call before timing every `(target, method)` pair (or exclude seed 0 compile time and report compile time separately). Re-generate Table 2 and update all timing claims.
4. **Address the terminal Pareto $\hat{k}$ / ESS false-confidence pathology (`main.typ` L11, L335–L339, Table 1):**
   - Report per-seed ranges or SDs for $\hat{k}$ (disclosing that `neals_funnel_10d` seed 2 has $\hat{k} = 0.90 > 0.70$).
   - Add genealogical diversity (unique ancestors from $t=0$) and step-wise $\hat{k}$, and explicitly discuss why terminal $\hat{k} < 0.70$ does not prevent $-3.16$ nat (`rosenbrock_10d`) or $-1.61$ nat (`neals_funnel_10d`) evidence bias when cloning occurs on 20–23/23 steps.
   - Report SWD and Mode TVD honestly for `student_t_mix_10d` in Section 5.2 L336.
5. **Fix Table 3 (`run_sota_posteriordb.py`, `main.typ` L341–L355):**
   - Run multiple seeds (at least 4 seeds, matching Table 1) and report mean $\pm$ SD.
   - Upgrade BlackJAX SMC to matched $N=1024$ with a gradient-based mutation kernel (MALA/HMC), and report total target log-density/gradient evaluations (NFE/NGE).
   - Either back the T4 GPU throughput paragraph (L354) with a reproducible script/JSON and consistent ESS definition (never dividing raw $N=512$ by time for SMC), or remove the paragraph.
6. **Fix the ancestor-permutation bug in `curv_loss` (`levy_curl_transport.py` L624) and align Eq. (10) (`main.typ` L268):**
   - Either pass ancestor indices through the trace to align `dmu_ws[k+1]` with `dmu_ws[k, anc_k]`, or document/disable cross-step curvature when WFR cloning is active. Match the $L_k^{-1}$ vs. $L_{k+1}^{-1}$ indexing and include `reg_loss` in Eq. (10).

### Should-Fix (Strongly Improves Rigor & Acceptance Odds)
7. **Tighten Theorems 1 & 3 (`main.typ` L175–L194, L232–L256):** Specify $f \in L^1(\tilde{p})$ in Theorem 1; replace "bounded measurable" with "nonnegative measurable" and explicitly carry $Z_{k-1}^+$ in Theorem 3's backward induction; note the `_safe_target_vg` `[-1e6, 1e6]` clipping safeguard.
8. **Remove the misleading "(CMCD baseline)" label (`main.typ` L296, `bench_summary.json`):** Unless a faithful CMCD/SCLD/NETS implementation is actually run, call Variant 1 "Gaussian Bridge (baseline)" rather than implying it represents published CMCD performance.
9. **Add missing literature citations:** Cite Gelman & Meng (1998) / Syed et al. (2022) for thermodynamic-length $\beta_k$ scheduling, Ma et al. (2015) for skew-symmetric curl matrices, and Chopin & Papaspiliopoulos (2020) / Liu & Chen (1998) for partial/tempered SMC resampling.
10. **Make the manuscript self-contained (Appendix or Section 4):** Define "Matrix-SL" explicitly with its equations, list all MLP/Adam/taming/Huber/clipping hyperparameters in a compact table, define `RMS z`, `SD err`, and the exact 5 analytical target densities, and discuss $O(K d^3)$ scaling limitations for $d > 10$.

### Minor (Polish & Clarity)
11. **Fix duplicate numbering (`main.typ` L350–L355):** Change "Three findings" to "Four findings" (or merge/remove the GPU bullet) and fix the duplicate `3.` numbering.
12. **Fix circular notation in Eq. (9) (`main.typ` L165):** Define $\tilde{\lambda}_k$ before thresholding with $\mathbf{1}[\tilde{\lambda}_k \ge 0.05]$.
13. **De-overload symbols throughout Section 3:** Disambiguate $\gamma_k$ (density vs. $\alpha_k/2$ vs. eigen-boost), $L_k$ (backward kernel vs. Cholesky factor — e.g., use $B_{k-1}$ for backward kernel), $\Lambda_k$ (eigenvalues vs. thermodynamic length), $\tau$ (subordinator vs. tail ratio vs. ESS threshold), and $\kappa$ (taming vs. PRNG key).
14. **Visual polish in Table 3 (`sota_posteriordb.typ`):** Insert a horizontal rule between the 4 analytical targets and the 3 `posteriordb` models so the overloaded column headers (`SWD / RMS z`, `TVD / SD err`, `|err| / log Z`) are visually separated.
15. **Tighten minor rounding in text (`main.typ` L336):** Update `$12.8\times$` to `$12.6\times$` (from exact `0.38441 / 0.03049`) on `gmm_4mode_10d`.
