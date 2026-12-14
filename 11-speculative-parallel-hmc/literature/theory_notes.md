# Theory, Foundations & Reviewer Preemption Notes — Paper 11

Concise theoretical framing and anticipated reviewer objections for *Speculative Parallel-in-Time HMC on a T4 GPU* (`manuscript/main.typ`). All citations below are verified in [`theory_and_reviewer_preemption.bib`](./theory_and_reviewer_preemption.bib).

---

## 1. Why Not Parareal / Parallel-in-Time ODE Integration for Leapfrog?

**Anticipated objection:** *"Why parallelize across MCMC transitions speculatively instead of using Parareal or Picard-in-time integration along each HMC leapfrog trajectory?"*

**Preemption:**
1. **Hyperbolic/oscillatory instability:** Parareal (`lions2001parareal`) achieves superlinear convergence on diffusive/parabolic problems over bounded intervals, but exhibits poor convergence or instability on purely hyperbolic and oscillatory systems whose eigenvalues lie on the imaginary axis (`gander2007analysis`; `gander2008nonlinear`). Hamiltonian dynamics in HMC is purely oscillatory.
2. **Symplecticity and time-reversibility:** Exact Metropolis-Hastings invariance in HMC requires the proposal map (leapfrog + momentum flip) to be a volume-preserving involution (`hairer2006geometric`). Standard Parareal breaks both symplecticity and time-reversibility; restoring them requires specialized symmetric/projection variants (`dai2013symmetric`) that add synchronization and still require iterative coarse/fine sweeps.
3. **Wrong bottleneck in frozen-surrogate HMC:** With a frozen Laplace potential $\tilde{U}(q)$, leapfrog takes $L_{\text{draft}} = 12\text{--}16$ steps with *zero* target gradients. The expensive operation is evaluating $\log \pi(q)$ on the $N = 10^5\text{--}10^6$ dataset at trajectory endpoints—an inherently discrete Markov chain over transitions, not an ODE trajectory bottleneck.

---

## 2. Exact Serial-Equivalence vs. Unadjusted / Fixed-Point Truncation Bias

**Anticipated objection:** *"Why pay for exact Metropolis verification and discard speculative branches? Why not run unadjusted surrogate dynamics or fixed-iteration Picard updates (as in parallel diffusion sampling)?"*

**Preemption:**
1. **Unadjusted / fixed-point truncation bias:** Unadjusted or noisy-kernel approximations (`durmus2019high`; `alquier2016noisy`) and finite-iteration Picard fixed-point solvers (`shih2023parallel`) introduce a non-vanishing asymptotic bias bounded by kernel perturbation theory (`rudolf2018perturbation`). Even small surrogate errors accumulate into stationary-distribution bias.
2. **Exact serial equivalence (in real arithmetic):** Speculative prefetching (`brockwell2006parallel`; `strid2010efficient`; `angelino2014accelerating`) preserves the exact transition kernel by coupling transition-indexed random draws $(p_{b+j}, u_{b+j})$ and committing only the verified prefix up to the first disagreement. As noted in `main.typ`, the Lean 4 proof establishes exact trace/final-state equivalence for the reject-assuming delayed-acceptance schedule under deterministic step functions.
3. **One-stage frozen test vs. two-stage delayed acceptance:** Freezing $\tilde{U}(q)$ once (rather than state-dependent stiffness, which yielded $z = -18.64$) preserves involution. Testing the endpoint directly with $\min(1, xy)$ weakly dominates two-stage delayed acceptance (`christen2005markov`; `banterle2019accelerating`) with acceptance $\min(1, x)\min(1, y)$ in Peskun order (`peskun1973optimum`).
4. **Floating-point replay divergence (`float32`):** IEEE 754 floating-point addition is non-associative, and GPU `gemv` ($B=1$) vs. `gemm` ($B>1$) reductions sum terms in different orders (`goldberg1991what`; `higham2002accuracy`; `whitehead2011precision`). On $N = 10^5\text{--}10^6$ rows where $|\log \tilde{p}| \approx 10^5$, a 1-ULP difference ($\approx 8\times 10^{-3}$ nats, up to $0.03\text{--}0.06$ on OSF) can flip a borderline Metropolis test, causing downstream trajectory divergence (12–136 flags on suite targets, 132–168 on OSF). Grouping $(- \Delta H) = (\ell_{\text{prop}} - \ell_{\text{curr}}) + (K_0 - K_1)$ prevents large log-densities from erasing small kinetic differences, though it cannot eliminate reduction-order ULP differences in `float32`.

---

## 3. GPU Roofline, Arithmetic Intensity & Memory/PCIe Bottlenecks

**Anticipated objection:** *"How can evaluating $B = 8$ or $B = 31$ proposals—most of which may be discarded—be faster than $B = 1$?"*

**Preemption:**
1. **Memory-bandwidth bound at $B=1$ vs. batching on the Roofline:** Under the Roofline model (`williams2009roofline`), a single-proposal log-density evaluation $X w$ ($B = 1$) is a BLAS-2 `gemv` with operational intensity $O(1)$ FLOP/byte, saturating T4 GDDR6 memory bandwidth (`jia2019dissecting`) well below the FP32 compute ridge point. Batching $B$ proposals into $X W^\top$ converts `gemv` into BLAS-3 `gemm`, increasing operational intensity by $\sim B\times$ so $B = 31$ takes only $1.25\times$ as long as $B = 8$ on OSF (4.176 ms vs. 3.341 ms) and $1.97\text{--}3.62\times$ as long as $B = 1$ on the four large suite targets.
2. **Data locality on-device:** Keeping the $N \times d$ design matrix resident in GPU GDDR6 (e.g., 276.5 MB on OSF) avoids host–device PCIe transfer bottlenecks (`gregg2011where`), which would otherwise dwarf per-batch millisecond kernel times.
3. **When batching loses:** When the target is tiny (e.g., Eight Schools or small neural network controls) or cheap enough that kernel launch/dispatch and loop bookkeeping dominate (Poisson GLMM), speculative overhead exceeds the Roofline batching gain (tree $0.52\times\text{--}0.91\times$, linear $0.08\times\text{--}0.76\times$).

---

## 4. Amdahl/Gustafson Tradeoffs vs. Running Many Short Parallel Chains

**Anticipated objection:** *"Why not just run $B$ independent chains in parallel on the GPU instead of speculatively accelerating one chain?"*

**Preemption:**
1. **Amdahl's Law on sequential burn-in/warmup:** Running $C$ independent chains scales aggregate post-warmup sample throughput (Gustafson-style problem-size scaling, `gustafson1988reevaluating`), but cannot reduce the wall-clock latency of a single chain's sequential warmup/burn-in (`amdahl1967validity`; `hill2008amdahl`). Every chain must still pay sequential warmup steps before reaching the typical set.
2. **Limits of many short chains:** While nested $\widehat{R}$ (`margossian2025nested`) enables diagnostics for many short chains when warmup is fast, speculative parallel-in-time execution targets *single-chain latency*—and as `main.typ` explicitly scopes, aggregate throughput with $C$ concurrent chains (e.g., 31 HMC chains $\approx 5{,}700$ transitions/s or $\sim 2{,}000$ bulk ESS/s vs. the tree's measured $2{,}571$ bulk ESS/s on logistic regression) is a distinct regime that should be benchmarked separately.
3. **Crossover between linear lookahead and full trees:** When agreement $q$ is high ($\hat{q}_{\text{post}} = 0.9679$ on OSF), linear lookahead ($K = 8$) commits $7.11$ transitions per batch for $3.38\times$ speedup; when $q$ degrades (stress test $\hat{q}_{\text{full}} \to 0$), linear collapses $7.8\times$ while the $D = 5$ binary tree guarantees $D = 5$ transitions per batch at $\sim 5{,}400$ steps/s.
