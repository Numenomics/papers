# Fuzzing Bayesian Samplers with Invertible Pushforward ASTs: Silent Failures, Init Traps, and What Actually Broke

Standard Bayesian convergence diagnostics, rank-normalized split-$\hat{R}$ and PSIS Pareto $\hat{k}$, share a classic blind spot. If all your Markov chains start inside the same basin of a multimodal posterior, split-$\hat{R}$ happily reports $\hat{R} \approx 1.00$ while missing an entire mode. If a Laplace or variational proposal never visits an isolated mode or heavy tail, $\hat{k}$ only inspects the importance weights on the support you *did* sample and can stay below $0.50$.

We call this an **algorithmic silent failure**: a sampler emits clean diagnostics ($\hat{R} \le 1.05$ with zero divergences, or $\hat{k} \le 0.50$) while its posterior approximation is badly wrong ($e_{\text{true}} \ge 0.25$).

To hunt for these failures automatically, we built **Bayes-AFL**, a greybox fuzzer that mutates invertible normalizing-flow-style ASTs instead of probabilistic program source code. Here is what the harness gets right, what actually broke when we ran it against BlackJAX and NumPyro, and how we fixed the worst prototype bugs in numenomics's Rust port.

---

## The Fun Part: An Invertible Pushforward AST + Mode-TVD

Building an evolutionary fuzzer for Bayesian inference hits an obvious wall: if you need $10^5$ reference MCMC draws to score every mutated target, your fuzzing loop crawls.

Bayes-AFL sidesteps reference MCMC by mutating a typed **pushforward diffeomorphism AST** $P = (B, (T_1, \dots, T_K), c)$ in $D \in [2, 12]$:
- **Base mixture $B$:** 1 to 5 diagonal Gaussian or Student-$t$ ($\nu \ge 2.5$) components.
- **Smooth $C^\infty$ warps $T_k$:** five core warps (`FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch`, `OrthogonalMix`) plus three Stan-like hierarchical primitives (`PartiallyCenteredGroupFunnel`, `LocalGlobalHorseshoeWarp`, `CorrelatedLogisticSkewBlock`).

Every primitive except `PlanarPinch` has a closed-form inverse (`PlanarPinch` inverts its 1D projection via 8 Newton steps to $< 2 \times 10^{-15}$ error). That gives us three things for free:
1. Fast i.i.d. reference draws ($z \sim B$, $\theta = T(z)$).
2. Analytical log-densities and VJP gradients (matching central differences to $4.52 \times 10^{-9}$ and `jax.grad` to $1.04 \times 10^{-12}$).
3. **Latent-space Mode-TVD:** Instead of nearest-centroid mode assignment in warped space (which breaks when warps bend modes around each other), we pull weighted solver draws back to latent space $z_n = T^{-1}(\theta_n)$ and compute soft Bayes responsibilities against the base mixture.

We pair this with a Red Hygiene gate (which, because mutations clip to bounds first, passed 100% of candidates and went untested as a filter) and an **Oracle Solvability Gate** ($\tau_{\text{orc}} = 0.35$) so the fuzzer cannot cheat by inventing universally unsolvable traps.

---

## What the Experiments Actually Showed (No Sugarcoating)

### 1. Coverage guidance did not beat Random AST ($p \approx 0.25$)
Across three 32-iteration 3D CPU campaigns (96 evaluations each):
- **Seeded Bayes-AFL:** 18/96 solvable silent failures (per-seed: `11, 4, 3`; 15/96 if you require $e_{\text{true}} < 0.25$ from a solver family distinct from the failing stage).
- **Random AST (unguided):** 6/96 solvable silent failures (per-seed: `3, 1, 2`), while visiting more raw bitmap tuples ($26.7 \pm 2.1$ vs. $20.7 \pm 3.1$).

Two caveats make this a non-result for coverage guidance: first, Bayes-AFL starts from two curated seeds $S_0$ (one of which is a displaced bimodal mixture, and all 18 guided hits have $M \ge 2$), whereas Random AST draws 45% unimodal bases without $S_0$. Second, with 3 seeds and 11/18 hits landing in seed 0, a Welch $t$-test gives $p \approx 0.25$.

### 2. Most cross-library silent failures came from init traps & separated mixtures, not warps
When we froze 10 shrunk 3D counterexamples into `results/panel_programs.json` and inspected them:
- **7 of 10 panel targets have no nonlinear warp at all** (4 `Identity`, 3 `OrthogonalMix` only), and the 10 cases span only 6 distinct base mixture geometries.
- Across 115 cross-library runs in BlackJAX 1.7.1 and NumPyro 0.22.0, **6/50 fuzzed 3D panel runs failed silently** (4/5 configurations). On `ce_0` and `ce_1`—which are the *exact same unblinded density* under different rotations—BlackJAX NUTS (diag) flips from a flagged pass ($\hat{R} = 1.53$) to a silent failure ($\hat{R} = 1.006$, $e_{\text{true}} = 0.581$). Why? All NUTS chains start from $\mathcal{N}(0, I)$, while blinding shifts by $1.5\,\mathcal{N}(0, I)$ from an origin-centered majority mode, trapping every chain in one basin.
- The other 65 cross-library runs (14/20 silent on Oracle-Solvable Red-Team, 6/15 on Hierarchical Latent-Class, 21/30 on Stress Red-Team) were **hand-written suites**, not fuzzer-discovered—and neither the Stress suite (0/30 accuracy passes, no oracle gate) nor `stan_horseshoe_lc_5d` ($e = 0.544$ under 1,024-particle SMC) has a solvability witness.
- Meanwhile, Raw-IS Multi-Path Pathfinder (which bypasses PSIS) fits $\hat{k}$ to floating-point rounding noise whenever weights are uniform ($\text{ESS}/N = 1.000$), producing arbitrary values from `0.00` to `8.52` that decide whether `ce_1` and `rt_0` are labeled silent or flagged.

### 3. Greedy shrinking didn't preserve silence
In Python, shrinking was a single greedy backward pass capped at 3–4 checks that accepted `silent_fail or e_true >= 0.80 * orig_e` on one run and never re-tested silence. In the 4D–5D hierarchical campaign (9/72 solvable silent failures), shrinking four candidates (`hce_0`–`hce_3`) cut deformation intensity by 48.9%, yet blinded re-evaluation produced **0/12 silent failures** across BayesSort Gen-1, BlackJAX NUTS, and BayesSort Gen-3.

### 4. Hardening BayesSort to Gen-3 worked on the panel, at 2× cost and 40% false-alarm rate
Adding a Phase-0 multi-start mode probe, spectral inverse-Hessian, chord valley test, and centered-prior SMC in Gen-3 cut panel silent failures from 3/10 (Gen-1/Gen-2) to **0/10** (10/10 accuracy passes) at 34,232 mean evaluations ($1.9\times$ standalone Tempered SMC), but flagged 4/10 accurate runs ($\hat{k} > 0.50$). On Tier B (its in-sample calibration set), Gen-3 hit 6/6 strict passes at 24,066 mean evals vs. 17,968 for standalone SMC (also 6/6 strict). Under direct 8D fuzzing (24 evals/gen), Gen-3 still committed 4/24 solvable silent failures (matching Gen-1).

---

## How `numenomics` Fixed the Fuzzer in Rust

When we ported Bayes-AFL to Rust (`crates/numenomics-algo/src/bayes_afl.rs`), we fixed three structural flaws from the Python prototype:

1. **Full Zeller `ddmin` on diffeomorphism layers (`shrink_failing_program`):** Instead of a 3-check greedy pass, the Rust port runs true subset/complement partition refinement (`n_chunks` doubling when complements fail to reproduce) and explicitly checks dropping the last remaining layer.
2. **Mixture-component pruning:** After layer minimization, it prunes redundant mixture components when $K > 1$, re-normalizes weights, checks grammar bounds, and then tests `0.5` and `0.75` warp-intensity scaling—reverting to the original program if Red Hygiene fails.
3. **Non-vacuous `checks_run > 0` guards:** If every candidate fails hygiene (`checks_run == 0`), the Rust runner refuses to report a pass (`passed = checks_run > 0 && findings.is_empty()`) and returns an explicit `"inconclusive: 0 of N candidates passed hygiene (checks_run=0)"` refusal.

---

## Concrete Next Steps

If you want to push this line of work from a useful testing harness to a rigorous benchmark:
- **Stein-audited targets (`#50`):** Use kernelized Stein discrepancy / score-based audits so targets without closed-form pushforward inverses can still be checked for mode and tail collapse.
- **Statistical `ddmin`:** Replace single-run failure predicates inside `shrink_failing_program` with replicate-seeded confirmation so minimized counterexamples preserve silent-failure probability.
- **Stronger oracles (`#06`/`#22`):** Enforce $\tau_{\text{orc}} < \tau_{\text{err}}$ from a solver family distinct from the target under test, and run matched-$S_0$, 20+ seed ablations alongside overdispersed NUTS initialization sweeps.
