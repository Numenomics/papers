# Theory, Foundations & Reviewer Preemption Notes — Paper 15 (`15-cascade`)

These notes map the theoretical claims in `manuscript/main.typ` and `manuscript/coupled.typ` to primary literature in `theory_and_reviewer_preemption.bib` and document likely reviewer objections alongside pre-emptive responses.

---

## 1. Unbiasedness of Feynman–Kac / SMC Evidence vs. Adaptive Schedule Bias

### Theoretical Foundations
- **Frozen-schedule unbiasedness:** Del Moral (2004, *Feynman–Kac Formulae*) and Chopin & Papaspiliopoulos (2020, Ch. 9–10) establish that the product of average incremental weights $\hat{Z}_t = \prod_{s=1}^t \eta_{s-1}(G_s)$ in a deterministic-schedule Feynman–Kac particle system satisfies $\mathbb{E}[\hat{Z}_t \eta_t(f)] = \gamma_t(f)$ under unbiased resampling (correct expected offspring counts) and $\pi_t$-invariant Markov kernels $K_t$. This directly underpins Cascade's two-stage architecture (`main.typ`, §"Evidence under a frozen schedule") and Annealed Importance Sampling (Neal 2001) / SMC Samplers (Del Moral, Doucet & Jasra 2006).
- **Adaptive tempering and resampling bias:** When the temperature ladder $\{\beta_t\}$ (e.g., via conditional effective sample size, CESS; Zhou, Johansen & Aston 2016) or resampling times (Del Moral, Doucet & Jasra 2012) are chosen *adaptively on the same particle stream*, the stopping/tempering times become data-dependent. Exact finite-$N$ unbiasedness of $\hat{Z}_T$ is lost in general, leaving only asymptotic consistency / CLT guarantees under regularity conditions (Beskos, Jasra, Kantas & Thiéry 2016; Del Moral, Doucet & Jasra 2012).
- **Defensive proposals & support coverage:** Cascade's finite-state proposition requires $\gamma(x) = 0$ wherever $q_p(x) = 0$ and a defensive tail component (`main.typ`, §"From the reference distribution to the posterior"). Hesterberg (1995) and Owen & Zhou (2000) formalize defensive mixture importance sampling to bound weight variance and prevent catastrophic support misses.

### Likely Reviewer Objections & Preemption
1. **Objection:** *"Adaptive SMC with CESS-based tempering is already known to be consistent (Beskos et al. 2016); why freeze the schedule and pay for a separate production stream?"*
   - **Preemption:** Consistency is asymptotic in particle count $N$, whereas Cascade targets budgeted finite-$N$ regimes where exact unbiasedness ($\mathbb{E}[\mathbf{1}_{P \in A} \hat{Z}] = \mathbb{P}(P \in A) Z$) is needed to combine or audit route-selected evidence. Freezing the pilot-chosen schedule on an independent production stream restores exact finite-sample Feynman–Kac unbiasedness (Del Moral 2004; Chopin & Papaspiliopoulos 2020) without needing $N \to \infty$ asymptotics.
2. **Objection:** *"Does the discrete Lean 4 proof carry over to continuous targets and independence Metropolis?"*
   - **Preemption:** `main.typ` explicitly scopes the Lean 4 proof to finite state spaces and notes that continuous extensions require verifying the conditional sampling law and floating-point error. For independence Metropolis on continuous spaces, Tierney (1994) and Mengersen & Tweedie (1996) show uniform ergodicity holds iff $q(x)/\pi(x)$ is bounded below—explaining why defensive tails (Hesterberg 1995; Owen & Zhou 2000) are structurally necessary.

---

## 2. Optional Stopping, Post-Selection Reporting Bias, and Sequential Stopping Rules

### Theoretical Foundations
- **Asymptotic validity of sequential stopping:** Glynn & Whitt (1992) prove that sequential stopping rules for stochastic simulations are asymptotically valid (as target tolerance $\epsilon \to 0$) only when a Functional CLT holds and the variance/scaling matrix estimator is strongly consistent.
- **Fixed-width MCMC stopping:** Jones, Haran, Caffo & Neath (2006) and Flegal, Haran & Jones (2008) specialize this to MCMC via batch means and regenerative simulation, requiring geometric ergodicity and moment conditions.
- **Post-selection / censoring bias:** `main.typ` highlights two distinct failure modes: (i) reusing pilot weights to both select a route and report $\hat{Z}$, and (ii) conditioning on completion/diagnostic pass under a hard wall-clock budget ("an estimate that takes values zero and two with equal probability has mean one; keeping only positive results gives two"). Neither fixed-width asymptotics (Glynn & Whitt 1992) nor frozen schedules eliminate censoring bias when failed or timed-out runs are dropped from averages.

### Likely Reviewer Objections & Preemption
1. **Objection:** *"If the stopping rule uses $\hat{R} \le 1.01$ and ESS thresholds, isn't that just a standard sequential stopping rule?"*
   - **Preemption:** Cite Glynn & Whitt (1992) and Jones et al. (2006) to distinguish *asymptotic* validity as $\epsilon \to 0$ (which requires strong consistency of the variance estimator and unbounded budget) from *budgeted* execution under a 30s timeout. In `main.typ` (§"Stopping rules and Gaussian elimination"), tightening the stopping rule from $\hat{R} \le 1.0198$ to $\hat{R} \le 1.01$ increased passes from 1 to 19 on near-miss models, but also increased worst relative standard deviation error on completed funnel seeds—demonstrating that passing a diagnostic screen under a fixed budget does not guarantee tail or variance accuracy.
2. **Objection:** *"Why report incomplete runs (40/72) rather than comparing only on converged runs?"*
   - **Preemption:** Dropping timeouts or non-convergent runs induces post-selection reporting bias (`main.typ`, §"What can a pilot decide?"). Retaining all scheduled seeds and reporting completion rates alongside diagnostic screens prevents survivorship bias.

---

## 3. Nested $\widehat{R}$ for Many Short Chains

### Theoretical Foundations
- **Classical vs. rank-normalized $\widehat{R}$:** Gelman & Rubin (1992) introduced the potential scale reduction factor comparing between- and within-chain variance; Vehtari et al. (2021) improved it with rank-normalization, folding, and splitting to detect non-stationarity and heavy-tailed non-convergence.
- **Many-short-chains regime:** Margossian et al. (2025) introduced nested $\widehat{R}$ for parallel/GPU-style regimes with many short chains grouped into superchains, showing that standard $\widehat{R}$ is noisy or unreliable when individual chains are short, and deriving the threshold relationship to effective sample size and number of chain groups ($\sqrt{1 + 4/\text{ESS}}$ / group-count scaling).

### Likely Reviewer Objections & Preemption
1. **Objection:** *"Why did Cascade's original stopping threshold $\sqrt{1+1/25} \approx 1.0198$ fail the $\hat{R} \le 1.01$ screen even when runs finished?"*
   - **Preemption:** As `main.typ` (§"Stopping rules and Gaussian elimination") notes, with 4 chain groups and target ESS $= 100$, the nested-$\widehat{R}$ bound from Margossian et al. (2025) permits $\approx 1.0198$, whereas the benchmark screen enforces split/rank-normalized $\widehat{R} \le 1.01$ (Vehtari et al. 2021). Reporting $\max(\text{nested }\widehat{R}, \text{split }\widehat{R})$ reconciles both regimes, and `main.typ` explicitly shows the cost/accuracy trade-off of enforcing both $\le 1.01$.

---

## 4. Rao–Blackwellization & Exact Marginalization of Gaussian Latents in Funnels

### Theoretical Foundations
- **Hierarchical funnel geometry:** Neal (2003) introduced the 10D funnel ($v \sim \mathcal{N}(0, 9)$, $x_j \mid v \sim \mathcal{N}(0, e^v)$) as a canonical pathology where step-size adaptation fails across the neck and mouth. Papaspiliopoulos, Roberts & Sköld (2007) formalized centered vs. noncentered (and partially noncentered) parametrizations, proving how likelihood informativeness governs convergence rates.
- **Rao–Blackwellization / exact marginalization:** Casella & Robert (1996) established variance reduction via Rao–Blackwellization (conditioning/marginalizing out auxiliary or conditionally tractable variables). Integrating out $x_j \mid v$ analytically reduces the 10D funnel to $v \sim \mathcal{N}(0,9)$ followed by exact conditional reconstruction $x_j = \exp(v/2) z_j$.

### Likely Reviewer Objections & Preemption
1. **Objection:** *"Analytic Gaussian elimination on Neal's funnel is a textbook trick and doesn't generalize to black-box log-density/gradient oracles."*
   - **Preemption:** `main.typ` explicitly frames this as a structural contrast: the archived black-box suite supplies only $(\log \gamma, \nabla \log \gamma)$ and therefore *bypasses* structural reduction, whereas a compiled model can exploit conditional Gaussianity (Casella & Robert 1996; Papaspiliopoulos et al. 2007). Moreover, `main.typ` (§"Stopping rules and Gaussian elimination") candidly reports that even after eliminating all 640 divergences on the funnel, only 1 of 3 seeds passed the $\hat{R} \le 1.01$ screen—preventing overclaiming.

---

## 5. Negative Association & Antithetic Coupling Breakdown under Metropolis Acceptance

### Theoretical Foundations
- **Orthogonal & antithetic coupling:** Choromanski et al. (2019) unify orthogonal Monte Carlo methods (Haar/orthogonal frames reducing variance of linear/kernel estimators). Craiu & Meng (2005) and Frigessi, Gåsemyr & Rue (2000) study multiprocess antithetic coupling in MCMC.
- **Negative association and non-monotone breakdown:** Joag-Dev & Proschan (1983) proved that negative association (NA) is preserved under *nondecreasing* (monotone) coordinatewise functions, which guarantees variance reduction for linear averages $\frac{1}{n}\sum_i h^T Z_i$. In `coupled.typ`, the centered random frame $Q$ induces nonpositive correlation $\rho \le 0$ between unit directions $U_i, U_j$, yielding $\mathrm{Var}(\frac{1}{n}\sum_i h^T Z_i) \le \|h\|^2 / n$ *before* acceptance.
- **Why Metropolis breaks the guarantee:** The independence Metropolis acceptance indicator $\mathbf{1}\{U \le \pi(y)q(x)/(\pi(x)q(y))\}$ is a *nonlinear, non-monotone* function of the proposal $y$ (and depends on the distinct incumbent states $x_i$). Because NA is not preserved under non-monotone maps (Joag-Dev & Proschan 1983), and because marginal stationarity of each row does *not* imply product stationarity or negative covariance across rows (Frigessi et al. 2000; Craiu & Meng 2005), coupling can *increase* variance—as `coupled.typ` proves both via an explicit 2-state/1D counterexample and empirically on the third Student-$t_3$ mixture replicate ($e_{\text{norm}}$ rising from $1.65$ to $5.44$), evaluated via three-scale MMD (Gretton et al. 2012).

### Likely Reviewer Objections & Preemption
1. **Objection:** *"If the coupled final move preserves the marginal stationary distribution and improves 6 cases in the table, why not claim it as a general variance-reduction method?"*
   - **Preemption:** `coupled.typ` explicitly preempts this: (a) the variance bound holds only for linear functionals of Gaussian innovations *before* Metropolis correction; (b) the 1D counterexample demonstrates strictly positive covariance (higher variance than independent moves) after Metropolis acceptance; (c) on the Student-$t_3$ mixture, error worsens from $1.65$ to $5.44$; and (d) frame coupling and component-strata permutation were varied together, so the empirical ablation cannot isolate the frame's contribution.
