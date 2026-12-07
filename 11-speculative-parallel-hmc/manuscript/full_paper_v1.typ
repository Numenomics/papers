#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Speculative Parallel-in-Time Hamiltonian Monte Carlo",
  subtitle: "Batched Surrogate Verification, Binary-Tree Coupling, and GPU Scaling",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Hamiltonian Monte Carlo (HMC) and NUTS advance sequentially across transitions and leapfrog steps, underutilizing GPU parallelism during single-chain sampling. We study Speculative Parallel-in-Time Exact-Target HMC, which pairs a frozen Phase-1 Laplace quadratic surrogate with static GPU-compiled prefetching verification kernels. In Phase 2, time-reversible surrogate leapfrog proposals require no target gradients, and one batched scalar log-density call verifies multiple speculative states simultaneously. We compare Linear-Lookahead ($K$ sequential coupled steps verified in one batch) against Binary-Tree ($2^D - 1$ branches of a depth-$D$ accept/reject tree drafted in parallel). In exact real arithmetic, one-stage surrogate HMC preserves the target distribution and dominates Delayed-Acceptance HMC in Peskun ordering (Lemma 1), and both schedules couple pathwise to sequential surrogate HMC (Theorem 1). We also derive the prefix-survival step identity (Theorem 2), a conditional GPU cost model (Proposition 1), and a counterexample showing that state-dependent surrogate selection breaks invariance without a reverse-map correction (Proposition 2). Across 7 multi-chain benchmarks on an NVIDIA Tesla T4 GPU running `float32` with sequential chains, a frozen surrogate kernel (`Serial Surrogate HMC`) runs 5.86x to 8.50x faster than tuned unbatched BlackJAX HMC and 19.68x to 56.42x faster than NUTS on four large-$N$ targets. On warm kernels, speculative scheduling adds up to 1.58x for Binary-Tree ($D = 5$) on $N = 100,000$ logistic regression (0.36x to 15.7x Bulk-ESS/s vs. unbatched HMC across the three converged 6-suite targets) and 3.38x for Linear-Lookahead ($K = 8$) on $N = 1,152,000$ meta-regression (23.3x Bulk-ESS/s vs. NUTS). Cold XLA compilation reverses the scheduling gain at short horizons, and `float32` reduction-order rounding induces occasional threshold flips that decorrelate GPU trajectories.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "speculative execution",
    "parallel-in-time MCMC",
    "GPU acceleration",
    "prefetching MCMC",
    "delayed acceptance",
    "exact Bayesian inference",
  ),
  bib-path: "/11-speculative-parallel-hmc/manuscript/references.bib",
)

#show table: set text(size: 7.8pt)
#show table: set par(justify: false)

= Introduction

Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc @betancourt2017conceptual and its adaptive variant, the No-U-Turn Sampler (NUTS) @hoffman2014no @carpenter2017stan, are standard tools for Bayesian inference. Yet their runtime on GPUs faces a hardware mismatch. Evaluating the log-posterior and its gradient on a dataset of size $N = 10^5$ requires reading tens of megabytes of design matrices from device memory for a single matrix-vector product. Under the Roofline model @williams2009roofline, a single-point evaluation leaves floating-point units idle while waiting on memory transfers and kernel launch overhead. In standalone JAX @bradbury2018jax microbenchmarks on our large-$N$ targets, evaluating a batched block of $B = 31$ or $B = 63$ parameter vectors takes 1.97 to 4.15 times as long as $B = 1$, yielding 8.6x to 21.4x higher per-evaluation throughput. As our $N = 8$ control demonstrates, however, standalone timing ratios combine fixed dispatch overhead (0.094 ms at $B = 1$ on $N = 8$) with memory-bandwidth amortization at large $N$.

Accelerator libraries such as `tfp.mcmc` @lao2020tfpmcmc, ChEES-HMC @hoffman2021adaptive, and BlackJAX @cabezas2024blackjax vectorize across many independent chains. Multi-chain vectorization raises post-warmup throughput, and vmapped exact HMC at batch width $C = B$ is a strong alternative when many chains are desired; we do not benchmark batched-chain exact HMC here, instead running all chains sequentially. Vectorizing across chains cannot reduce single-chain latency: each chain still advances serially through warmup, burn-in, and mixing trajectories, bounded by serial memory round-trips when $L$ sequential gradient calls are required.

We address this sequential bottleneck by combining frozen quadratic Laplace surrogate proposals @rasmussen2003gaussian @zhang2017hamiltonian with speculative prefetching MCMC @brockwell2006parallel @strid2010efficient @angelino2014accelerating on GPUs, analogous to speculative decoding and tree verification in language models @leviathan2023fast @chen2023accelerating @miao2024specinfer. All empirical benchmarks in this paper use a quadratic Laplace surrogate; we restrict our empirical claims to this surrogate class and note that for a quadratic surrogate, precomputing the $L$-step affine map $A^L$ or running an independence Metropolis-Hastings sampler on the Laplace fit are natural alternatives that we do not benchmark. Our two-phase architecture separates inference into planning and execution. In Phase 1 (planning), we fit and freeze a Laplace quadratic potential $tilde(U)(q)$. In Phase 2 (execution), we generate proposals with a time-reversible, volume-preserving leapfrog integrator driven only by $nabla tilde(U)$, eliminating target gradient evaluations during sampling. Composing this symplectic flow with the momentum flip $cal(I)(q, p) = (q, -p)$ produces a volume-preserving involution regardless of approximation error in $tilde(U)$, so under full momentum refreshment a single Metropolis-Hastings step using scalar $log pi(q)$ leaves $pi(q)$ invariant in real arithmetic.

Evaluating $log pi$ across multiple speculative states in one GEMM-batched GPU call converts sequential verification into matrix-matrix operations. Building on Strid's approximate-path prefetcher and level-specific draws @strid2010efficient, Brockwell's fixed-depth binary prefetch tree @brockwell2006parallel, and Angelino et al.'s deterministic replay @angelino2014accelerating, we compare two GPU-compiled schedules:

1. *Speculative Linear-Lookahead HMC* (`jax.lax.while_loop`) drafts $K$ sequential surrogate-HMC transitions using surrogate Metropolis-Hastings decisions coupled via common random numbers, evaluates all $K$ target log-densities in one GPU batch, and commits every transition up to and including the first mismatch between surrogate and target decisions.
2. *Speculative Binary-Tree HMC* (static `jax.lax.scan`) drafts the complete depth-$D$ binary accept/reject tree ($2^D - 1$ proposals) level-by-level in parallel across sibling nodes using level-shared momentum draws, evaluates all $2^D - 1$ target log-densities in one GPU batch, and walks the root-to-leaf Metropolis-Hastings path. Because both accept and reject branches are pre-evaluated, Binary-Tree deterministically commits $D$ transitions per full GPU batch ($T mod D$ on a partial terminal batch), independent of acceptance rate or surrogate error.

We integrate these mechanisms into GPU-compiled surrogate-HMC kernels and map their performance and failure boundaries:
- *Invariance, Peskun Ordering, and Real-Arithmetic Coupling (Lemma 1 & Theorem 1).* We verify that frozen one-stage Surrogate-Proposal HMC preserves $pi$ in real arithmetic with zero integration gradients and dominates two-stage Delayed-Acceptance HMC @christen2005markov @banterle2019accelerating in Peskun ordering @peskun1973optimum. We prove in real arithmetic that both schedules couple pathwise to sequential Surrogate-Proposal HMC, and quantify `float32` deviations on GPU.
- *Prefix Survival and Conditional GPU Cost Model (Theorem 2 & Proposition 1).* We derive the expected committed steps $EE[tau_"lin" (K)] = 1 + sum_(j=1)^(K-1) S_j$ under the embedded batch-start law (Theorem 2), and formulate a conditional ergodic GPU cost model with break-even and tree-versus-linear crossover conditions (Proposition 1), evaluating cost transfer conditional on held-out agreement.
- *State-Dependent Surrogate Counterexample (Proposition 2).* We give a closed-form counterexample showing that state-dependent surrogate selection without a reverse-map correction induces unequal probability flux and breaks $pi$-invariance, illustrated empirically on GPU (an 18.6-sigma bias).
- *Two-Factor GPU Decomposition across 7 Benchmarks.* On an NVIDIA Tesla T4 GPU with 4 sequential chains, dispersed starts, in-kernel PRNG, tuned BlackJAX HMC and NUTS configurations, and rank-split $Rhat$ and bulk/tail ESS @vehtari2021rank, we separate switching to the frozen surrogate kernel (`Serial Surr` vs. `HMC`/`NUTS`) from speculative scheduling (`Tree`/`Linear` vs. `Serial Surr`). On the 6-benchmark suite, Binary-Tree ($D = 5$) reaches up to 1.58x scheduling gain over `Serial Surr` (`logreg_100k_d128`); on a seventh, million-row meta-regression (`osf`, $N = 1,152,000$), high surrogate agreement (96.45%) reverses the ranking, giving Linear-Lookahead ($K = 8$) a 3.38x scheduling gain (112.76x over NUTS) versus 2.05x for Binary-Tree ($D = 5$).

= Related Work and Novelty Boundaries

== Prefetching and Parallel-in-Time MCMC

Brockwell @brockwell2006parallel introduced prefetching for Metropolis-Hastings by constructing a deterministic depth-$D$ binary tree of future accept and reject states across parallel processors so that one sequential chain advances $D$ steps per evaluation round. Byrd, Jarvis, and Bhalerao @byrd2008reducing @byrd2010speculative engineered multithreaded speculative chain execution on shared-memory multiprocessors. Strid @strid2010efficient (Sections 3.1--3.3 and Appendix A) introduced two ideas used here: (i) attaching proposal increments and acceptance uniforms to tree levels so unreached draws can be reused on the next tour, and (ii) approximate-path ("most-likely-path") prefetching, which rolls a cheap approximate chain forward and evaluates the target at the predicted trajectory in parallel. Predictive-probability prefetching @strid2010efficient @angelino2014accelerating allocates nodes by predicted acceptance and interpolates between the two extreme schedules (Linear and full Binary-Tree) compared here; evaluating such adaptive tree topologies on GPU remains open. Angelino et al. @angelino2014accelerating formulated parallel predictive prefetching by viewing each MCMC transition as a deterministic map of state and external randomness, using subsampled data approximations to predict accept/reject outcomes and replay the serial path across CPU worker threads.

A separate line of parallel single-chain research replaces prefetch trees with multi-proposal kernels @calderhead2014general @schwedes2021rao @glattholtz2022parallel, or couples pairs of chains until coalescence @jacob2020unbiased. In numerical ODE integration, Lions, Maday, and Turinici @lions2001parareal introduced the Parareal predictor-corrector scheme for parallel-in-time integration across sub-intervals, which could parallelize target-gradient HMC trajectories at the cost of multiple batched gradient sweeps per transition (unbenchmarked here).

== Surrogate HMC, Delayed Acceptance, and Speculative Decoding

Using cheap approximations to reduce likelihood and gradient evaluations dates to Rasmussen @rasmussen2003gaussian, who paired Gaussian process surrogates with HMC using Metropolis corrections, and Christen and Fox @christen2005markov, who formulated two-stage Delayed-Acceptance Metropolis-Hastings (extended to multi-stage tall-data filtering by Banterle et al. @banterle2019accelerating). Subsequent surrogate-HMC methods replaced target gradients with kernel exponential families @strathmann2015gradient, random-basis surrogates @zhang2017hamiltonian, or neural gradient surrogates @li2019neural, while tall-data subsampling methods @bardenet2017markov @quiroz2019speeding traded invariance for bounded pseudo-marginal bias using control variates.

In autoregressive sequence generation, Leviathan, Kalman, and Matias @leviathan2023fast and Chen et al. @chen2023accelerating formalized speculative decoding, where a fast draft model proposes $K$ sequential tokens verified in one parallel forward pass of a memory-bound target transformer. Miao et al. @miao2024specinfer extended speculative decoding in SpecInfer to tree-structured parallel verification.

*Novelty boundaries.* Our framework builds on established components: deterministic full binary prefetch trees @brockwell2006parallel, level-specific random draws and approximate-path prefetching @strid2010efficient, deterministic transition replay with surrogates @angelino2014accelerating, Metropolis-corrected surrogate Hamiltonian dynamics @rasmussen2003gaussian @zhang2017hamiltonian, and one-stage versus two-stage acceptance ordering @christen2005markov @banterle2019accelerating. Our additions to prior work are:
1. *Frozen quadratic surrogate-Hamiltonian drafting inside prefetching.* Classical prefetching @brockwell2006parallel @strid2010efficient @angelino2014accelerating focused on random-walk Metropolis or target-gradient proposals on multi-core CPUs. Combining prefetching with a frozen reversible Laplace leapfrog advances $L_"draft"$ Hamiltonian steps per node while requiring only batched scalar $log pi$ evaluations during verification.
2. *GPU-compiled GEMM-batched kernels with in-kernel counter-based PRNG.* Unlike asynchronous CPU worker pools, our JAX kernels generate step-indexed `(p, u)` draws via `fold_in` inside the compiled loop ($O(D d)$ or $O(K d)$ momentum scalars per batch, while Binary-Tree stores $O(2^D d)$ proposals), draft tree levels in parallel via `jax.vmap`, and verify proposals through one batched `log_prob_batch` matrix-matrix call ($X W^top$). Only Binary-Tree is fully static (`jax.lax.scan`); Linear-Lookahead uses `jax.lax.while_loop`.
3. *Two-factor empirical decomposition.* By benchmarking identical-kernel `Serial Surrogate HMC` alongside `Linear-Lookahead`, `Binary-Tree`, `Delayed-Acceptance`, tuned unbatched `HMC`, and `NUTS` on a common PRNG and setup accounting basis, we separate how much acceleration comes from the tested surrogate kernel configuration versus parallel-in-time speculative scheduling.
4. *Cost-model evaluation and boundary mapping.* We measure batch-weighted post-warmup prefix survival $S_j$, evaluate baseline compiled-kernel batch-cost transfer conditional on measured held-out agreement, and map small-$N$, non-convex, and million-row regimes.

= Mathematical Formulation and Theoretical Analysis

Let $pi(q) prop exp(-U(q))$ be a target probability density on $RR^d$ with potential $U(q) = -log ptilde(q)$, where $ptilde(q)$ is the unnormalized target density. Augment the state with an auxiliary momentum $p in RR^d$ distributed as $Normal(0, M)$ with symmetric positive-definite mass matrix $M$ (diagonal in our GPU benchmarks, $M = diag(m_1, dots, m_d)$), defining the joint Hamiltonian and kinetic energy:
$
  H(q, p) = U(q) + K_"kin" (p), quad K_"kin" (p) = 1/2 p^top M^(-1) p.
$ <eq:exact-hamiltonian>
Let $tilde(U) : RR^d -> RR$ be a fixed, twice continuously differentiable surrogate potential with surrogate Hamiltonian $tilde(H)(q, p) = tilde(U)(q) + K_"kin" (p)$ and cheap gradient $nabla tilde(U)(q)$.

== Surrogate-Proposal HMC vs. Parareal HMC

Two distinct routes exist for parallelizing HMC in time with a surrogate $tilde(U)$. The first route, *Parareal HMC*, uses $tilde(U)$ as a coarse propagator inside Lions-Maday-Turinici predictor-corrector sweeps @lions2001parareal to integrate the $L$-step Hamiltonian trajectory of $U$ in $S_"par" < L$ parallel `vmap(val_and_grad)` sweeps. Although trajectory-exact to tolerance, Parareal HMC still evaluates target gradients at every sweep and requires $S_"par" dot t_"vg" (L) / t_"vg" (1) < L$ to break even in wall-clock time; we do not benchmark Parareal HMC here.

The second route, *Surrogate-Proposal HMC* (our focus), integrates proposals exclusively under the frozen surrogate potential $tilde(U)$ and reserves the target solely for batched scalar $log ptilde(q)$ verification. Let $tilde(Phi)_(L, epsilon) : RR^(2d) -> RR^(2d)$ denote $L$ steps of the Störmer-Verlet leapfrog integrator @leimkuhler2004simulating applied to $tilde(H)$ with step size $epsilon > 0$:
$
  p_(l + 1/2) = p_l - epsilon / 2 nabla tilde(U)(q_l), quad
  q_(l + 1) = q_l + epsilon M^(-1) p_(l + 1/2), quad
  p_(l + 1) = p_(l + 1/2) - epsilon / 2 nabla tilde(U)(q_(l + 1)),
$ <eq:surr-leapfrog>
for $l = 0, dots, L - 1$, and let $cal(I)(q, p) = (q, -p)$ be the momentum negation operator. Given $(q, p)$, a single Surrogate-Proposal HMC transition proposes $(q', p') = cal(I)(tilde(Phi)_(L, epsilon)(q, p))$ and accepts with Metropolis-Hastings probability
$
  alpha(q, p; q', p') = min(1, exp(H(q, p) - H(q', p'))) = min(1, exp((log ptilde(q') - K_"kin" (p')) - (log ptilde(q) - K_"kin" (p)))).
$ <eq:exact-mh>

#lemma(title: "Detailed Balance and Peskun Ordering over Delayed Acceptance")[
  For any fixed $C^2$ surrogate potential $tilde(U) : RR^d -> RR$, any step size $epsilon > 0$, and any integer $L >= 1$, with full independent momentum refreshment $p tilde Normal(0, M)$ at every transition:
  1. The one-stage Surrogate-Proposal HMC kernel $P_"1-stage"$ using @eq:surr-leapfrog and @eq:exact-mh evaluates zero target gradients $nabla U$ during trajectory integration and satisfies detailed balance with respect to $pi(q) dif q$.
  2. Let $P_"DA"$ be the two-stage Delayed-Acceptance HMC kernel @christen2005markov @banterle2019accelerating using the same proposal map $tilde(Phi)_(L, epsilon)$ with Stage-1 surrogate screen $alpha_1 = min(1, exp(-Delta tilde(H)))$ and Stage-2 target correction $alpha_2 = min(1, exp(-(Delta H - Delta tilde(H))))$, where $Delta H = H(q', p') - H(q, p)$ and $Delta tilde(H) = tilde(H)(q', p') - tilde(H)(q, p)$. Then $P_"DA"$ also preserves $pi$, and $P_"1-stage"$ dominates $P_"DA"$ in Peskun ordering: for every measurable $A$ with $q in.not A$, $P_"1-stage"(q, A) >= P_"DA"(q, A)$, so the asymptotic variance satisfies $v(f, P_"1-stage") <= v(f, P_"DA")$ for every $f in L^2(pi)$. Equality holds pointwise when $tilde(U) = U + c$; strict dominance on off-diagonal transitions requires opposing signs of $Delta tilde(H)$ and $Delta H - Delta tilde(H)$ on a set of positive proposal measure.
]

#proof[
  *Part 1.* Each kick and drift shear in @eq:surr-leapfrog has triangular Jacobian with unit diagonal, so the symplectic leapfrog $tilde(Phi)_(L, epsilon)$ is volume-preserving ($|det D tilde(Phi)_(L, epsilon)| = 1$). Because the half-kick, drift, half-kick composition is symmetric, $cal(I) compose tilde(Phi)_(L, epsilon) compose cal(I) = tilde(Phi)_(L, epsilon)^(-1)$, making the composition with the momentum flip $Psi := cal(I) compose tilde(Phi)_(L, epsilon)$ a volume-preserving involution ($Psi compose Psi = "id"$, $|det D Psi| = 1$) regardless of approximation error in $tilde(U)$. Denote $z = (q, p)$, $z' = Psi(z)$, and joint density $Pi(z) prop exp(-H(z))$. By the change-of-variables formula for involutions @tierney1998note @neal2011mcmc, for any measurable sets $A, B subset RR^(2d)$,
  $
    integral_A Pi(z) alpha(z, Psi(z)) ind_B (Psi(z)) dif z
    &= integral_(A inter Psi(B)) min(Pi(z), Pi(Psi(z))) dif z \
    &= integral_(B inter Psi(A)) min(Pi(Psi(w)), Pi(w)) |det D Psi(w)| dif w
    = integral_B Pi(w) alpha(w, Psi(w)) ind_A (Psi(w)) dif w,
  $
  while the rejection term contributes symmetric diagonal mass. Since full independent momentum refreshment $p tilde Normal(0, M)$ leaves $Pi(q, p) = pi(q) Normal(p; 0, M)$ invariant and $K_"kin" (-p) = K_"kin" (p)$ (so discarding the terminal momentum without an explicit sign flip is harmless, whereas a persistent-momentum variant would require an extended-state flip update), integrating the joint balance identity over both momenta yields $pi$-reversibility of $P_"1-stage"$, and @eq:exact-mh uses only scalar evaluations of $log ptilde$.

  *Part 2.* For any real numbers $a = Delta tilde(H)$ and $b = Delta H$, let $x = exp(-a) > 0$ and $y = exp(-(b - a)) > 0$, so $x y = exp(-b)$. The effective acceptance probability of $P_"DA"$ on proposal $(z, z')$ under independent Stage-1/Stage-2 screens is
  $
    alpha_"DA"(z, z') = alpha_1(z, z') alpha_2(z, z') = min(1, x) min(1, y) = min(1, x, y, x y).
  $
  Detailed balance of $P_"DA"$ follows from $Pi(z) alpha_"DA"(z, z') = Pi(z') min(1, x^(-1)) min(1, y^(-1)) = Pi(z') alpha_"DA"(z', z)$. Moreover, $min(1, x, y, x y) <= min(1, x y) = alpha(z, z')$ pointwise for all $x, y > 0$, with strict inequality if and only if $Delta tilde(H)$ and $Delta H - Delta tilde(H)$ have opposing signs (when $tilde(U) = U + c$, $y = 1$ and equality holds everywhere). Integrating over $p tilde Normal(0, M)$ gives $P_"1-stage"(q, A) >= P_"DA"(q, A)$ for all $q in.not A$. By Peskun's theorem @peskun1973optimum extended to general state spaces by Tierney @tierney1998note, $v(f, P_"1-stage") <= v(f, P_"DA")$ for all $f in L^2(pi)$. This ordering compares reversible kernels per transition; it implies no universal wall-clock ordering when Stage-1 rejections save expensive Stage-2 evaluations, and finite-sample realized acceptance rates on distinct random paths can fluctuate.
]

== Speculative Linear-Lookahead and Binary-Tree HMC

Lemma 1 removes target gradients from trajectory integration, leaving one scalar evaluation $log ptilde(q')$ per Markov transition. To amortize GPU memory reads across multiple transitions in parallel, we execute $P_"1-stage"$ through two speculative schedules driven by deterministic step-indexed PRNG draws $(p_t, u_t) = "draw"(kappa, t)$ generated inside the compiled kernel.

#algorithm(title: "Speculative Linear-Lookahead HMC (Maximal Bernoulli Coupling)")[
  *Input:* Initial state $q_0$, frozen surrogate $(tilde(U), nabla tilde(U))$, lookahead $K >= 1$, step size $epsilon$, draft steps $L_"draft"$, mass inverse $M^(-1)$, horizon $T$, PRNG key $kappa$ generating $(p_t, u_t) = "draw"(kappa, t)$ for $t >= 0$.
  1. Initialize $t <- 0$, $q <- q_0$, $ell <- log ptilde(q_0)$.
  2. *While* $t < T$ (`jax.lax.while_loop`):
     a. Bind batch origin $b <- t$ and draw window ${(p_(b+k), u_(b+k))}_(k=0)^(K-1)$ in-kernel.
     b. *Draft ($K$ cheap surrogate steps):* Set $tilde(q)_0 <- q$, $tilde(ell)_0 <- -tilde(U)(q)$. For $k = 0, dots, K - 1$:
        - Integrate $(y_k, p'_k) <- tilde(Phi)_(L_"draft", epsilon)(tilde(q)_k, p_(b+k))$ and compute $K_(0, k) = K_"kin" (p_(b+k))$, $K_(1, k) = K_"kin" (p'_k)$.
        - Compute surrogate decision $A_k^"draft" <- ind[log u_(b+k) < min(0, (-tilde(U)(y_k) - K_(1, k)) - (tilde(ell)_k - K_(0, k)))]$.
        - Set $(tilde(q)_(k+1), tilde(ell)_(k+1)) <- (y_k, -tilde(U)(y_k))$ if $A_k^"draft" = 1$, else $(tilde(q)_k, tilde(ell)_k)$.
     c. *Parallel Target Verification (1 GPU batch):* Evaluate $(ell_0^"prop", dots, ell_(K-1)^"prop") <- "log_prob_batch"(y_0, dots, y_(K-1))$.
     d. *Sequential Commit (with horizon truncation):* For $k = 0, dots, K - 1$ while $b + k < T$:
        - Compute target decision $A_k^"exact" <- ind[log u_(b+k) < min(0, (ell_k^"prop" - K_(1, k)) - (ell - K_(0, k)))]$.
        - Update $(q, ell) <- (y_k, ell_k^"prop")$ if $A_k^"exact" = 1$, record $q_(b+k+1) <- q$, and set $t <- b + k + 1$.
        - *If* $A_k^"exact" != A_k^"draft"$, *break* (discard remaining drafted proposals $k + 1, dots, K - 1$).
  3. *Return* chain $(q_1, dots, q_T)$.
]

#algorithm(title: "Speculative Binary-Tree HMC (Depth D, Level-Shared PRNG Coupling)")[
  *Input:* Initial state $q_0$, frozen surrogate gradient $nabla tilde(U)$, tree depth $D >= 1$ ($N_"nodes" = 2^D - 1$), step size $epsilon$, draft steps $L_"draft"$, mass inverse $M^(-1)$, horizon $T$, PRNG key $kappa$.
  1. Set $B_"batches" <- ceil(T / D)$, initialize $q <- q_0$, $ell <- log ptilde(q_0)$.
  2. *For* batch $b = 0, dots, B_"batches" - 1$ (static `jax.lax.scan`):
     a. Generate $D$ level-shared draws $(p_(b D + l), u_(b D + l)) = "draw"(kappa, b D + l)$ for level $l = 0, dots, D - 1$ ($O(D d)$ momentum scalars per batch; $O(2^D d)$ stored proposals).
     b. *Parallel Level-by-Level Tree Draft:* Set root state $s_0 <- q$. For level $l = 0, dots, D - 1$:
        - Let $I_l = {2^l - 1, dots, 2^(l+1) - 2}$ be the $2^l$ nodes at depth $l$.
        - Compute $(y_v, p'_v)_(v in I_l) <- "vmap"(q' |-> tilde(Phi)_(L_"draft", epsilon)(q', p_(b D + l)))(s_v)_(v in I_l)$ in parallel.
        - Store $K_(0, v) <- K_"kin" (p_(b D + l))$ and $K_(1, v) <- K_"kin" (p'_v)$ for $v in I_l$.
        - If $l + 1 < D$, populate child states: left child $s_(2 v + 1) <- y_v$ (accept) and right child $s_(2 v + 2) <- s_v$ (reject).
     c. *Parallel Target Verification (1 GPU batch):* Evaluate $(ell_0^"prop", dots, ell_(N_"nodes" - 1)^"prop") <- "log_prob_batch"(y_0, dots, y_(N_"nodes" - 1))$.
     d. *Root-to-Leaf Traversal:* Set node index $v <- 0$. For $l = 0, dots, D - 1$:
        - Compute $A_l <- ind[log u_(b D + l) < min(0, (ell_v^"prop" - K_(1, v)) - (ell - K_(0, v)))]$.
        - Update $(q, ell) <- (y_v, ell_v^"prop")$ and $v <- 2 v + 1$ if $A_l = 1$; else keep $(q, ell)$ and set $v <- 2 v + 2$.
        - Emit state $q_(b D + l + 1) <- q$.
  3. *Truncate terminal partial batch* and *return* the first $T$ real states $(q_1, dots, q_T)$. When $D divides.not T$, the final batch contributes $T mod D$ real transitions, so the finite-horizon mean is $T / ceil(T / D)$ steps per batch (approaching $D$ as $T -> infinity$).
]

Algorithm 2 never evaluates the scalar surrogate density $tilde(U)(q)$: it calls only $nabla tilde(U)$ to construct proposals, and it uses a static `jax.lax.scan` without dynamic `while_loop` control flow.

#theorem(title: "Real-Arithmetic Trajectory Coupling")[
  Let ${(p_t, u_t)}_(t=0)^(T-1)$ be an i.i.d. sequence with $p_t tilde Normal(0, M)$ and $u_t tilde Unif(0, 1)$, and let $(q_1^"seq", dots, q_T^"seq")$ be the trajectory generated by sequential Surrogate-Proposal HMC ($P_"1-stage"$) starting from $q_0$ on this PRNG sequence. In exact real arithmetic:
  1. *Linear-Lookahead Coupling:* Algorithm 1 emits $(q_1^"lin", dots, q_T^"lin") = (q_1^"seq", dots, q_T^"seq")$ identically for every $K >= 1$ and every finite horizon $T >= 1$.
  2. *Binary-Tree Coupling:* Algorithm 2 with level-shared draws $(p_(b D + l), u_(b D + l))$ and terminal truncation to $T$ emits $(q_1^"tree", dots, q_T^"tree") = (q_1^"seq", dots, q_T^"seq")$ identically for every $D >= 1$ and every finite horizon $T >= 1$.
  Consequently, both algorithms are pathwise coupled to $P_"1-stage"$ and have stationary distribution $pi(q)$ in real arithmetic. In IEEE-754 floating-point arithmetic, bit-for-bit identity (`0.00e+00`) additionally requires identical evaluation arithmetic and reduction order for proposals, kinetic energies, cached log-densities, and acceptance comparisons.
]

#proof[
  We proceed by strong induction on the transition index $t in {0, dots, T}$. The base case $q_0^"lin" = q_0^"tree" = q_0^"seq" = q_0$ holds by initialization.

  *Part 1 (Linear-Lookahead).* Suppose Algorithm 1 begins a batch at fixed origin $b = t < T$ with $(q, ell) = (q_b^"seq", log ptilde(q_b^"seq"))$. Let $k_"max" = min(K - 1, T - 1 - b)$ and let $k^* in {0, dots, k_"max"}$ be the first index in the batch where $A_(k^*)^"exact" != A_(k^*)^"draft"$ (or $k^* = k_"max"$ if all active decisions match). By inner induction on $k in {0, dots, k^*}$: at $k = 0$, the drafted input state is $tilde(q)_0 = q = q_b^"seq"$. For any $k <= k^*$ with $tilde(q)_k = q_(b+k)^"seq"$, Step 2b computes $(y_k, p'_k) = tilde(Phi)_(L_"draft", epsilon)(q_(b+k)^"seq", p_(b+k))$, identical to the proposal of $P_"1-stage"$ at step $b + k$. Step 2c evaluates $ell_k^"prop" = log ptilde(y_k)$, and Step 2d evaluates the target indicator $A_k^"exact"$ using $(q_(b+k)^"seq", p_(b+k), u_(b+k))$, yielding $q_(b+k+1)^"lin" = q_(b+k+1)^"seq"$. If $k < k^*$, then $A_k^"exact" = A_k^"draft"$, so $tilde(q)_(k+1) = q_(b+k+1)^"seq"$, sustaining the inner induction up to $k^*$. At $k = k^*$, Algorithm 1 commits the corrected transition $q_(b+k^*+1)^"lin" = q_(b+k^*+1)^"seq"$ (since $tilde(q)_(k^*) = q_(b+k^*)^"seq"$ was valid) and either terminates at $t = T$ or breaks to start the next batch at $b' = b + k^* + 1 > b$ with $q = q_(b')^"seq"$. Hence the loop terminates in at most $T$ batches with $q_t^"lin" = q_t^"seq"$ for all $t = 1, dots, T$.

  *Part 2 (Binary-Tree).* Suppose Algorithm 2 begins batch $b$ at index $t = b D < T$ with $(q, ell) = (q_t^"seq", log ptilde(q_t^"seq"))$. Define the canonical heap-indexed path $v_0^* = 0$ and $v_(l+1)^* = 2 v_l^* + 1$ if $A_l^"seq" = 1$, else $2 v_l^* + 2$, where $A_l^"seq"$ is the target acceptance indicator of $P_"1-stage"$ at step $t + l$. Because $v_l^* in I_l = {2^l - 1, dots, 2^(l+1) - 2}$ is measurable with respect to $cal(F)_l = sigma(q_0, (p_0, u_0), dots, (p_(t+l-1), u_(t+l-1)))$, it is independent of $(p_(t+l), u_(t+l))$. By inner induction on $l in {0, dots, D - 1}$: at $l = 0$, $s_(v_0^*) = s_0 = q_t^"seq"$. Assuming $s_(v_l^*) = q_(t+l)^"seq"$, Step 2b evaluates the proposal at node $v_l^*$ using $p_(t+l)$, giving $(y_(v_l^*), p'_(v_l^*)) = tilde(Phi)_(L_"draft", epsilon)(q_(t+l)^"seq", p_(t+l))$. Step 2c evaluates $ell_(v_l^*)^"prop" = log ptilde(y_(v_l^*))$, and Step 2d computes $A_l = A_l^"seq"$ using $u_(t+l)$, emitting $q_(t+l+1)^"tree" = q_(t+l+1)^"seq"$. If $l + 1 < D$, Step 2b placed $y_(v_l^*)$ at $2 v_l^* + 1$ and $s_(v_l^*)$ at $2 v_l^* + 2$, so $s_(v_(l+1)^*) = q_(t+l+1)^"seq"$. Unvisited nodes $v in I_l without {v_l^*}$ never influence the selected path. Truncating the final batch to $T$ retains the prefix $(q_1^"seq", dots, q_T^"seq")$.
]

#remark(title: "Floating-Point Arithmetic, Batched GEMM Precision, and Measured Agreement")[
  Theorem 1 holds in real arithmetic. In IEEE-754 `float64` with matched scalar arithmetic, our unit suite verifies `0.00e+00` trajectory discrepancy across tested $K$, $D$, and partial terminal batches ($T mod D != 0$). When batched execution alters floating-point reduction order, tiny rounding differences appear even in `float64`: a dense quadratic draft $H = I + C^top C / 7$ on a box-uniform target in `float64` matches all acceptance flags while producing coordinate differences of $2.22 times 10^(-16)$ to $4.44 times 10^(-16)$. On GPUs running `float32` at $N = 10^5$, scalar `sgemv` versus batched `sgemm` reduction order on $|log ptilde(q)| approx 10^5$ (ULP $approx 8 times 10^(-3)$, rising to $approx 0.03$--$0.06$ nats on `osf` where $|log ptilde| > 3 times 10^5$) induces small coordinate rounding from step 0 and occasional accept/reject threshold flips when $u_t approx alpha_t$. Once paths diverge after an initial flip, later transitions evaluate different states and accumulate additional flag differences. Because `float32` trajectories decorrelate from the serial reference, Theorem 1's pathwise coupling does not describe the benchmarked `float32` chains; we therefore report all-chain differing-flag counts, earliest diff/flip step indices, multi-chain $Rhat$, and independent-reference MCSE $z$-tests in Table 5. Using `float64` with MAP-centered log-likelihood differences reduces rounding noise without guaranteeing bitwise identity across differing dense reduction orders.
]

== Expected Committed Steps and Conditional GPU Cost Model

Let $alpha_k = alpha(q_k, p_k; y_k, p'_k)$ and $tilde(alpha)_k = min(1, exp(-Delta tilde(H)_k))$ denote the target and surrogate acceptance probabilities at step $k$. Under the maximal Bernoulli coupling in Algorithm 1 (shared $u_k tilde Unif(0, 1)$), the conditional probability that the drafted decision matches the target decision is
$
  m_k := PP(A_k^"exact" = A_k^"draft" | q_k, p_k) = 1 - |alpha_k - tilde(alpha)_k|.
$ <eq:match-prob>
Because leapfrog integration conserves the surrogate Hamiltonian $tilde(H)$ tightly ($Delta tilde(H)_k approx 0 => tilde(alpha)_k approx 1$), $m_k approx alpha_k$ in typical operation, while whenever $tilde(alpha)_k < 1$, maximal coupling weakly improves over accept-only lookahead ($A_k^"draft" equiv 1$, match probability $alpha_k$) whenever $tilde(alpha)_k >= 2 alpha_k - 1$.

#theorem(title: "Prefix-Survival Step Identity")[
  Let $tau_"lin" (K) in {1, dots, K}$ and $tau_"tree" (D)$ denote the number of transitions committed per full GPU batch by Algorithm 1 and Algorithm 2, respectively. Under the embedded batch-start law of Algorithm 1 (with prefix-agreement survival probabilities $S_j = PP(A_0^"exact" = A_0^"draft", dots, A_(j-1)^"exact" = A_(j-1)^"draft")$ for $j = 1, dots, K - 1$),
  $
    EE[tau_"lin" (K)] = 1 + sum_(j=1)^(K-1) S_j.
  $ <eq:thm2-general>
  Under the homogeneous geometric approximation $S_j = q^j$ with match rate $q in [0, 1)$ (which holds for i.i.d. matches of constant probability $q$, not automatically from a constant marginal acceptance rate),
  $
    EE[tau_"lin" (K)] = (1 - q^K) / (1 - q) <= 1 / (1 - q) quad ("and" EE[tau_"lin" (K)] = K "for" q = 1),
  $ <eq:thm2-lin>
  whereas accept-only lookahead yields $(1 - alpha^K) / (1 - alpha)$ under the analogous prefix condition. In contrast, Algorithm 2 achieves deterministic throughput $tau_"tree" (D) = D$ on every full batch for all $q in [0, 1]$.
]

#proof[
  In Algorithm 1, step $k = 0$ is always committed because $tilde(q)_0 = q$ matches the current state, so $tau_"lin" (K) >= 1$ almost surely on every full batch. For each $j in {1, dots, K - 1}$, the event ${tau_"lin" (K) >= j + 1}$ occurs if and only if verification does not break at any index $0, dots, j - 1$, which has probability $S_j$. Summing tail probabilities yields $EE[tau_"lin" (K)] = sum_(m=1)^K PP(tau_"lin" (K) >= m) = 1 + sum_(j=1)^(K-1) S_j$. Substituting $S_j = q^j$ gives $(1 - q^K)/(1 - q) <= (1 - q)^(-1)$. For Algorithm 2, Step 2d always performs $D$ root-to-leaf transitions on a full batch, giving $tau_"tree" (D) equiv D$.
]

Note that the Linear batch-start chain is an embedded chain at stopping times: because batch starts follow mismatches, its stationary distribution generally differs from $pi$, whereas the all-step match rate is evaluated under $pi$. Assuming this embedded batch-start chain is stationary and ergodic (for instance, by a standard renewal or Harris-ergodicity argument on finite-mismatch batches), we obtain a first-order GPU cost model.

#proposition(title: "Conditional GPU Cost Model and Tree-vs-Linear Crossover")[
  Suppose the embedded batch-start chain is stationary and ergodic with finite mean committed steps $EE[tau]$ and finite mean end-to-end batch latency $T_"batch"$, modeled to first order by $T_"batch"^"lin" (K) approx K dot T_"draft" (1) + T_"lp" (K)$ and $T_"batch"^"tree" (D) approx T_"draft"^"tree" (D) + T_"lp" (2^D - 1)$ (absorbing scan control flow, scalar surrogate checks in Linear, and XLA fusion when calibrating $T_"batch"$ inside compiled kernels). Relative to sequential Surrogate-Proposal HMC ($T_"seq-surr" approx T_"draft" (1) + T_"lp" (1)$) and sequential HMC ($T_"seq-HMC" approx L_"ex" T_"vg" (1)$), the long-run ergodic throughput ratios are:
  $
    S_"lin" (K) = (EE[tau_"lin" (K)] dot T_"seq-surr") / T_"batch"^"lin" (K), quad
    S_"tree" (D) = (D dot T_"seq-surr") / T_"batch"^"tree" (D), quad
    S_"tree vs HMC" (D) = (D dot T_"seq-HMC") / T_"batch"^"tree" (D).
  $ <eq:speedup-surr>
  Within this additive model, Binary-Tree breaks even against sequential Surrogate-Proposal HMC ($S_"tree" (D) > 1$) if and only if
  $
    T_"draft"^"tree" (D) + T_"lp" (2^D - 1) < D dot (T_"draft" (1) + T_"lp" (1)),
  $ <eq:breakeven>
  and Binary-Tree of depth $D$ achieves higher long-run transitions per second than Linear-Lookahead of window $K$ if and only if
  $
    D / T_"batch"^"tree" (D) > (1 + sum_(j=1)^(K-1) S_j) / T_"batch"^"lin" (K).
  $ <eq:crossover>
  Under the geometric approximation $S_j = q^j$ with fixed $(D, K)$ and latency ratio $rho_(D, K) := T_"batch"^"tree" (D) / T_"batch"^"lin" (K)$, Binary-Tree beats Linear-Lookahead whenever $q in (0, 1)$ satisfies $q < 1 - rho_(D, K) / D$ (and at $q = 0$ whenever $rho_(D, K) < D$).
]

#proof[
  Under stationarity and ergodicity of the batch sequence, the Birkhoff ergodic theorem gives the long-run committed transitions per unit wall-clock time as $lim_(M -> infinity) (sum_(m=1)^M tau_m) / (sum_(m=1)^M T_m) = EE[tau] / EE[T_"batch"]$. Dividing by $1 / T_"seq-surr"$ and $1 / T_"seq-HMC"$ gives @eq:speedup-surr, and $S_"tree" (D) > 1$ rearranges to @eq:breakeven. Comparing $D / T_"batch"^"tree" (D)$ and $EE[tau_"lin" (K)] / T_"batch"^"lin" (K)$ gives @eq:crossover. Under $S_j = q^j$, if $q < 1 - rho_(D, K) / D$, then $(1 - q^K) / (1 - q) < (1 - q)^(-1) < D / rho_(D, K)$. (This sufficient bound is loose for finite $K$: for $D = 5, K = 16$ in Section 4.4, it gives $q < 0.533$ against the true crossover $q^* = 0.956$.)
]

Theorem 2 and Proposition 1 separate two operating regimes. When $q$ is high and batching saturates early, Linear-Lookahead extracts many transitions from a narrow batch. Once surrogate mismatch lowers $q$, Linear-Lookahead hits its $(1 - q)^(-1)$ ceiling while still drafting $K$ sequential steps per batch, whereas Binary-Tree holds $D$ transitions per batch at constant wall-clock latency.

== State-Dependent Surrogate Failure and Two-Phase Freezing

When $tilde(U)$ fits poorly in part of the parameter space, updating it online during sampling (either by selecting a state-dependent local approximation $tilde(U)_(theta(q))$ at $q$ or by refitting $tilde(U)_t$ continuously from chain history) breaks invariance without a reverse-map correction. Proposition 2 gives a closed-form counterexample to state-dependent surrogate selection.

#proposition(title: "Analytic Failure of State-Dependent Surrogates and Two-Phase Freezing")[
  Let $tilde(U)_theta$ be a family of $C^2$ surrogate potentials indexed by $theta in Theta$.
  1. *Counterexample to State-Dependent Surrogate Selection:* Choosing $theta(q)$ as a function of the start state $q$ and holding it fixed across the $L$ steps of @eq:surr-leapfrog, then accepting via @eq:exact-mh without a reverse-map correction, does not preserve $pi$ in general. Specifically, for target $pi = Normal(0, 1)$ with unit mass $M = 1$, $L = 4$, and $epsilon = sqrt(2)$, selecting $tilde(U)_1(q) = 1/2 q^2$ for $q >= 0$ and $tilde(U)_2(q) = 0$ for $q < 0$ makes the kernel on $q >= 0$ the identity and yields $(pi P)([0, infinity)) > pi([0, infinity))$, violating $pi$-invariance.
  2. *Two-Phase Freezing:* Permanently freezing $theta_"frozen"$ in Phase 1 using an independent key $kappa_"plan"$ and executing Algorithm 1 or Algorithm 2 in Phase 2 using $kappa_"exec" perp kappa_"plan"$ yields a time-homogeneous, $pi$-reversible Phase-2 kernel $P_(theta_"frozen")$ in real arithmetic. Convergence from arbitrary or dispersed initial states additionally requires standard Markov chain ergodicity ($pi$-irreducibility and aperiodicity) of $P_(theta_"frozen")$.
]

#proof[
  *Part 1.* For $q >= 0$, one leapfrog step @eq:surr-leapfrog under $tilde(U)_1(q) = 1/2 q^2$ ($nabla tilde(U)_1(q) = q$) with $M = 1$ and $epsilon = sqrt(2)$ is the linear map
  $
    mat(q_1; p_1) = A mat(q; p), quad A = mat(1 - epsilon^2 / 2, epsilon; -epsilon (1 - epsilon^2 / 4), 1 - epsilon^2 / 2) = mat(0, sqrt(2); -1 / sqrt(2), 0).
  $
  Direct multiplication gives $A^2 = -I_2$ and hence $A^4 = I_2$. Thus for every $q >= 0$ and $p in RR$, $tilde(Phi)_(4, sqrt(2); theta(q))(q, p) = (q, p)$, so the kernel on $q >= 0$ is the identity and the reverse flux into $(-infinity, 0)$ is zero:
  $
    integral_0^infinity pi(q) P(q, (-infinity, 0)) dif q = 0.
  $
  Conversely, for $q < 0$, four leapfrog steps under $tilde(U)_2 equiv 0$ give $(q', p') = (q + 4 sqrt(2) p, p)$. Whenever $p > -q / (4 sqrt(2))$, we have $q' > 0$ with positive acceptance probability $alpha(q, p; q', p') = min(1, exp(1/2 q^2 - 1/2 (q')^2)) > 0$. Integrating over $q < 0$ and $p tilde Normal(0, 1)$ yields positive forward flux $integral_(-infinity)^0 pi(q) P(q, [0, infinity)) dif q > 0$, so $(pi P)([0, infinity)) > pi([0, infinity))$.

  *Part 2.* Conditioning on $sigma(kappa_"plan")$, $theta_"frozen"$ is a fixed constant independent of $kappa_"exec"$. By Lemma 1 and Theorem 1 (in real arithmetic), $P_(theta_"frozen")$ is time-homogeneous and $pi$-reversible, so $pi P_(theta_"frozen") = pi$ both conditionally and unconditionally. Convergence from non-stationary initial states reduces to standard ergodicity of $P_(theta_"frozen")$.
]

= Empirical Evaluation on NVIDIA T4 GPU

== Experimental Protocol and Benchmarks

All GPU experiments were executed in a single session on an NVIDIA Tesla T4 GPU (16 GB GDDR6) using JAX 0.11.1 and BlackJAX 1.7.1 in `float32`, with `float64` unit tests run against the timed kernels via `pytest`. For every benchmark we run 4 chains *sequentially* (not vmapped across chains) from shared dispersed starting positions ($q_0^((c)) = w_"MAP" + s_"disp" dot "sd"_"MAP" dot.o xi_c$, $xi_c tilde Normal(0, I_d)$) for 350 warmup plus 1,400 post-warmup transitions (1,750 steps per chain, 5,600 pooled post-warmup draws). Per-target dispersion scales $s_"disp"$ are 1.5 (`logreg`), 1.2 (`covtype`), 1.0 (`curved_student_t`), 1.2 (`poisson_glmm`), 1.0 (`nonlinear_mlp`), and 0.5 (`eight_schools_ncp`); these moderate scales mean $Rhat$ has less power to detect non-convergence than overdispersed initializations. All six samplers generate their PRNG streams inside their timed JIT-compiled kernels, and Phase-1 MAP+Hessian setup times, tuning times, and first-run XLA compilation times are measured both cold and warm. We report single-chain warm sampling wall time (mean $plus.minus$ SD across the 4 chains), warm 4-chain totals (warm Phase-1 setup + warm tuning + 4 warm chains; cold totals including XLA compilation are logged in JSON and summarized below), integration gradient counts (excluding Phase-1 fitting), rank-normalized folded split-$Rhat$ and multi-chain bulk/tail/mean ESS @vehtari2021rank @geyer1992practical (using Geyer's initial monotone sequence without an artificial cap at $N_"draws"$), and MCSE $z$-tests against an independent 4-chain BlackJAX NUTS reference run from separate dispersed starts (350 warmup + 1,500 draws, separate seed) on the 5 targets where NUTS converges. A $z$-test passes when at least 90% of coordinates satisfy $|z| < 2.5$ and $max |z| < 4.5$. On `nonlinear_mlp_50k_d52`, timed NUTS fails to converge ($Rhat = 1.449$, minimum bulk ESS 8.1, 100% tree-depth saturation), so reference-based accuracy metrics are omitted (`n/a`). All post-warmup draws and full-chain acceptance, divergence, and agreement flags are archived in compressed `.npz` bundles (`results/draws/*.npz`). Any sampler row failing our study convergence gate ($Rhat < 1.02$ and pooled minimum bulk ESS $>= 100$) is marked unresolved (`unres.`) and omitted from Bulk-ESS/s displays (Figure 1, Table 2, and Table 3). Note that this gate is looser than Vehtari et al.'s @vehtari2021rank recommended $Rhat < 1.01$ and bulk/tail ESS $>= 400$ for 4 chains; under that stricter standard, `curved_student_t_100k_d32` ($Rhat = 1.0167$--$1.0176$, bulk ESS 229--232, tail ESS 82--83 for the three coupled surrogate samplers) would be unresolved.

We evaluate 6 main benchmarks spanning four large-$N$ GPU targets and two failure/break-even controls, plus a seventh million-row target in Section 4.6:
1. *Correlated Bayesian Logistic Regression (`logreg_100k_d128`)*: $N = 100,000$, $d = 128$ AR(1) ($rho = 0.5$) correlated covariates (51.2 MB design matrix), $Normal(0, I)$ prior, Phase-1 `lax.scan` Newton Laplace surrogate fitted in 21.4 ms warm (6,782 ms cold).
2. *UCI Forest Covertype (`covtype_200k`)* @blackard1999comparative: $N = 200,000$ subsampled cartographic observations (Spruce/Fir class 1 vs. rest), $d = 32$ full-rank features (intercept plus standardized non-collinear covariates after dropping one reference level per wilderness/soil block and pruning columns with VIF $>= 3$, giving $"cond"(X) = 5.19$), $Normal(0, I)$ prior, Phase-1 Laplace fitted in 10.3 ms warm (3,521 ms cold).
3. *Paraboloid-Warped Student-$t$ Regression (`curved_student_t_100k_d32`)*: $N = 100,000$, $d = 32$, heavy-tailed Student-$t$ ($nu = 3$) likelihood with radial quadratic warping $w_1 + 0.20 (w_0^2 + w_2^2 + w_4^2 + w_6^2)$ around the vertex, creating a Jensen mean shift and skewness that misspecifies the frozen Gaussian Laplace surrogate (Phase-1 warm 34.0 ms, cold 2,343 ms).
4. *Hierarchical Poisson-Log-Normal GLMM (`poisson_glmm_100k_d64`)*: $N = 100,000$ count observations across 32 random-effect groups (31 sum-to-zero free effects), 32 fixed covariates, and unconstrained log-scale $s = log tau$ ($d = 64$), evaluated with the smooth Poisson log-link likelihood and random-effect normalizer $-31 s - 1/2 ||u_"free"||^2 exp(-2 s)$ (Phase-1 warm 59.4 ms, cold 2,420 ms).
5. *Non-Convex 2-Layer Bayesian MLP (`nonlinear_mlp_50k_d52`)*: $N = 50,000$, residual 4-to-8-to-1 $tanh$ network ($d = 52$) with Gaussian likelihood; included as a non-convex failure control with no converged NUTS reference (Phase-1 warm 44.5 ms, cold 2,264 ms).
6. *Non-Centered 8-Schools Funnel (`eight_schools_ncp`)* @rubin1981estimation @magnusson2025posteriordb: $N = 8$, $d = 10$ `posteriordb` hierarchical benchmark using the smooth Stan `eight_schools_noncentered` density with $theta_j = mu + exp(s) eta_j$ and $-"logaddexp"(0, 2 (s - log 5)) + s$ (Phase-1 warm 6.6 ms, cold 715 ms); included as a small-$N$ break-even and funnel control.

We compare 6 JIT-compiled sampler configurations sharing diagonal mass preconditioning $M^(-1) = diag(H_"MAP")^(-1)$:
- *BlackJAX NUTS*: 200-step dual-averaging pilot (target acceptance 0.80; 0.90 on 8-Schools funnel), step size clipped to $[0.01, 0.80]$ (hitting the 0.80 clip on `eight_schools_ncp`), `max_num_doublings=7` (8 on 8-Schools, 6 on MLP), with tuned step size, leapfrog divergences, and tree-depth saturation logged.
- *BlackJAX Tuned HMC*: 150-step dual-averaging pilot at fixed $L_"pilot" = 8$ targeting 0.70 acceptance, step size clipped to $[0.01, 0.55]$ (hitting the 0.55 clip on `curved_student_t_100k_d32` at 91.1% acceptance and `eight_schools_ncp` at 97.8% acceptance), followed by the heuristic anti-resonance trajectory rule $L = "clip"("round"(1.9 / epsilon), 5, 24)$ ($L = 5$ to $8$ across targets) plus $plus.minus 15\%$ uniform per-step step-size jitter @neal2011mcmc. This configuration is charged 0.03 to 3.3 s of warm tuning and logs zero leapfrog divergences across all 6 targets.
- *Serial Surrogate HMC*, *Delayed-Acceptance HMC* @christen2005markov @banterle2019accelerating, *Speculative Linear-Lookahead HMC* ($K = 8$), and *Speculative Binary-Tree HMC* ($D = 5$, $B = 31$): these use hand-set per-target step sizes ($epsilon = 0.14$ on `logreg` and `poisson_glmm`, $0.22$ on `covtype` and `eight_schools_ncp`, $0.095$ on `curved_student_t`, and $0.12$ on `mlp`) and $L_"draft" = 16$ (`logreg`, `covtype`, `poisson_glmm`, `mlp`), $14$ (`curved_student_t`), or $12$ (`eight_schools_ncp`), with zero tuning time charged inside the timed protocol. Large-$N$ targets evaluate batched proposals via GEMM-batched `log_prob_batch` ($X W^top$ padded to multiples of 8). Because these fixed-step surrogate MH kernels perform no target leapfrog integration, leapfrog divergence flags are not applicable (`n/a`).

== Hardware Batching and Main GPU Benchmarks (Two-Factor Decomposition)

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table1_roofline.typ",
  caption: [NVIDIA Tesla T4 standalone batch-parallelism microbenchmark across 6 models (single pass of 40 iterations, no replicate SDs). Each cell reports amortized dispatch+execution latency in milliseconds and effective per-evaluation throughput efficiency relative to $B = 1$. On `eight_schools_ncp` ($N = 8$), the 29.6x ratio at $B = 31$ reflects fixed dispatch overhead ($0.094$ ms at $B = 1$) rather than data movement.],
) <tab:roofline>

@tab:roofline summarizes the standalone batching microbenchmark on the Tesla T4 (40 iterations without replicate SDs). Across the four large-$N$ targets, batching $B = 31$ evaluations ($D = 5$, padded to 32) takes 0.273 to 0.691 ms (1.97 to 3.62 times the $B = 1$ time, yielding 8.6x to 15.7x per-evaluation timing efficiency), while $B = 63$ ($D = 6$) reaches 15.2x to 21.4x efficiency (2.95 to 4.15 times the $B = 1$ time). However, the $N = 8$ control (`eight_schools_ncp`) shows 29.6x at $B = 31$ from a $B = 1$ time of 0.094 ms with negligible data to read, demonstrating that fixed dispatch overhead dominates small-$N$ ratios and contributes substantially to large-$N$ standalone ratios as well. Moreover, $B = 31$ and $B = 32$ pad to the same 32-row GEMM yet differ by 17% on `curved_student_t` (0.273 vs. 0.234 ms) and 40% on `poisson_glmm` (0.566 vs. 0.403 ms), indicating substantial single-pass timing noise. For this reason, Section 4.3 and Section 4.4 calibrate our Proposition 1 cost model using end-to-end compiled-kernel batch latencies rather than standalone dispatches.

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig1_gpu_speedup.svg", width: 100%),
  caption: [Single-chain warm wall-clock time (top, lower is better) and multi-chain minimum Bulk-ESS/s (bottom, higher is better, Vehtari et al. estimator) across 6 benchmarks on an NVIDIA Tesla T4 GPU (4 sequential dispersed chains, 350 warmup + 1,400 draws, in-kernel PRNG). Rows failing the study convergence gate ($Rhat < 1.02$, pooled minimum bulk ESS $>= 100$) are omitted from the Bulk-ESS/s panel (`unres.`).],
) <fig:gpu-speedup>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table2_main_benchmarks.typ",
  caption: [Main NVIDIA Tesla T4 multi-chain results (4 sequential dispersed chains, 350 warmup + 1,400 draws, in-kernel PRNG). `1-Ch (s)` reports warm single-chain time (mean $plus.minus$ SD); `4-Ch Warm (s)` reports warm-kernel 4-chain total (warm Phase-1 setup + warm tuning + 4 warm chains). `vs. Surr` isolates speculative scheduling gain over `Serial Surrogate HMC`, while `vs. HMC` and `vs. NUTS` compare complete tested unbatched kernel configurations. `Bulk-ESS/s` is reported for rows meeting $Rhat < 1.02$ and bulk ESS $>= 100$; unresolved rows are marked `unres.`],
) <tab:main-bench>

@fig:gpu-speedup and @tab:main-bench present all 36 benchmark-sampler combinations and separate two acceleration factors across the four large-$N$ targets:
1. *Factor 1 (Tested frozen surrogate kernel vs. tested unbatched HMC and NUTS configurations: `Serial Surrogate HMC` vs. `HMC`/`NUTS`).* Switching to our tested frozen surrogate kernel configuration accounts for the largest factor: `Serial Surrogate HMC` runs 5.86x to 8.50x faster than tuned unbatched BlackJAX HMC ($L = 5$ to $6$) and 19.68x to 56.42x faster than BlackJAX NUTS. Because these configurations differ in proposal dynamics, trajectory length, JAX/BlackJAX implementation, tuning overhead, and PRNG work, Factor 1 characterizes the tested configurations rather than an isolated gradient-only cost.
2. *Factor 2 (Speculative scheduling: `vs. Surr`).* Holding the surrogate kernel, in-kernel PRNG, and trajectory length fixed, Binary-Tree ($D = 5$) adds 1.58x warm acceleration on `logreg_100k_d128`, 1.06x on `covtype_200k`, and 1.05x on `curved_student_t_100k_d32`, while trailing at 0.91x on `poisson_glmm_100k_d64` where $B = 1$ `log_prob` is fast relative to 16-step tree drafting. Linear-Lookahead ($K = 8$) achieves 1.31x on high-agreement `logreg_100k_d128` ($alpha = 0.908$), drops to 0.76x on `poisson_glmm_100k_d64` (despite 91.75% acceptance, because fast serial `log_prob` makes sequential drafting overhead dominate), and falls to 0.52x on `covtype_200k` and 0.30x on `curved_student_t_100k_d32` where acceptance drops to 56%--67%.
3. *Combined speedups and warm vs. cold totals:* Across all 8 main speculative rows, combined single-chain warm speedups span 1.75x to 11.59x over tuned HMC and 5.88x to 59.83x over NUTS (6.16x to 11.59x over HMC and 20.67x to 59.83x over NUTS for Binary-Tree $D = 5$). End-to-end 4-chain warm totals preserve these ratios (e.g., on `logreg_100k_d128`, Binary-Tree finishes warm Phase 1 plus 4 chains in 1.33 s vs. 2.09 s for Serial Surrogate, 15.76 s for tuned HMC, and 65.22 s for NUTS). When cold XLA compilation is included for a one-off run, static unrolling makes Binary-Tree's first compiled call heavier (on `logreg_100k_d128`, 17.19 s cold 4-chain total vs. 14.13 s for Serial Surrogate, 13.63 s for Linear, 31.79 s for HMC, and 85.36 s for NUTS). Thus Factor 2's 1.58x scheduling win is a warm-kernel result, while Binary-Tree still beats cold HMC by 1.85x and cold NUTS by 4.97x.

Target-by-target diagnostic behavior (per-target numbers are in @tab:main-bench):
- *`logreg_100k_d128` (converged, all 6 methods $Rhat <= 1.003$, 0 BlackJAX divergences):* Antithetic sampling in BlackJAX NUTS yields `bulk_ess_min = 8,011.5` from 5,600 draws (126.9 Bulk-ESS/s). Binary-Tree ($D = 5$) is fastest at 0.328 s (1.58x Serial Surrogate, 11.59x tuned HMC, 48.07x NUTS) and reaches 2,570.7 Bulk-ESS/s (1.66x Serial Surrogate, 15.7x tuned HMC, 20.3x NUTS). Delayed-Acceptance HMC runs slower than Serial Surrogate HMC (0.549 s vs. 0.517 s) with lower acceptance (88.5% vs. 90.3%).
- *`poisson_glmm_100k_d64` (converged, all 6 methods $Rhat <= 1.011$, 0 BlackJAX divergences):* Serial Surrogate HMC leads in wall time (0.222 s, 2,174.2 Bulk-ESS/s), ahead of Binary-Tree ($D = 5$, 0.243 s, 2,023.1 Bulk-ESS/s = 15.0x HMC and 19.2x NUTS) and Linear-Lookahead ($K = 8$, 0.293 s, 1,650.8 Bulk-ESS/s), because 5-level tree drafting exceeds the @eq:breakeven threshold on this fast likelihood.
- *`curved_student_t_100k_d32` (passes study gate at $Rhat <= 1.018$, 0 BlackJAX divergences):* Binary-Tree ($D = 5$) beats Serial Surrogate HMC in wall time (0.195 s vs. 0.204 s, 1.05x) and reaches 294.1 Bulk-ESS/s (1.58x NUTS at 185.6), but trails tuned HMC in Bulk-ESS/s (807.6, 0.36x) because target gradients track the curved paraboloid better than the frozen Laplace surrogate (91.1% vs. 56.1% acceptance). Under Vehtari et al.'s stricter $Rhat < 1.01$ and ESS $>= 400$ standard, all three coupled surrogate samplers ($Rhat = 1.0167$--$1.0176$, bulk ESS 229--232, tail ESS 82--83) are unresolved here.
- *Delayed-Acceptance vs. Serial Surrogate across all 6 targets:* Because DA uses an independent three-way PRNG key split and its Stage-1 screen passes 97%--99% of proposals (surrogate energy error is near zero), DA acceptance slightly exceeds Serial Surrogate on four of six targets (`covtype` 0.663 vs. 0.651, `curved` 0.583 vs. 0.561, `mlp` 0.029 vs. 0.027, `eight_schools` 0.077 vs. 0.063) and trails on `logreg` (0.885 vs. 0.903) and `poisson_glmm` (0.908 vs. 0.917), reflecting finite-sample path noise rather than a screening advantage.
- *`covtype_200k` ($N = 200,000, d = 32$, unresolved):* Although VIF pruning reduced $"cond"(X)$ to 5.19 and the independent NUTS reference converged ($Rhat = 1.013$), sparse binary soil indicators induce off-diagonal posterior curvature under diagonal mass matrices, leaving all timed 1,400-draw methods above the 1.02 gate ($Rhat = 1.0201$ for NUTS, 1.115 for HMC, 1.180 for Binary-Tree). We report `covtype_200k` only as a transition-throughput measurement.
- *Controls (`nonlinear_mlp_50k_d52` and `eight_schools_ncp`):* On the non-convex MLP, global Laplace collapses acceptance to 2.7% ($Rhat = 3.289$) and NUTS saturates tree depth 100% of the time ($Rhat = 1.449$). On `eight_schools_ncp` ($N = 8, d = 10$), both NUTS ($Rhat = 1.001$) and HMC ($Rhat = 1.007$) pass the gate, while global Laplace misses the funnel neck ($alpha = 6.29\%$, $Rhat = 1.482$). Linear-Lookahead ($K = 8$, 0.930 s) is 10.6x slower than Binary-Tree ($D = 5$, 0.088 s vs. 0.077 s for Serial Surrogate, within the 0.026 s serial SD) partly because the Linear kernel executes survival counters, match flags, and conditional scatter writes inside its timed loop.

== Depth $D$ and Lookahead $K$ Scaling

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig2_tree_vs_linear_depth.svg", width: 100%),
  caption: [Parallel-in-time wall-clock speedup over sequential Surrogate-Proposal HMC as a function of speculative batch width $B$ ($B = 2^D - 1$ for Binary-Tree $D in {2..7}$, $B = K$ for Linear-Lookahead $K in {4, 8, 16, 32}$).],
) <fig:depth-scaling>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table3_depth_scaling.typ",
  caption: [Depth $D in {2..7}$ and lookahead $K in {4, 8, 16, 32}$ scaling on NVIDIA Tesla T4 (3 dispersed chains, 200 warmup + 1,000 draws = 1,200 total steps). `Batch (ms)` reports end-to-end compiled-kernel latency per batch; `Steps/B` reflects finite-horizon truncation ($1200 / 172 = 6.98$ at $D = 7$). The study convergence gate ($Rhat < 1.02$, bulk ESS $>= 100$) masks all 10 shorter 3-chain `Curved Student-t` scaling rows (`unres.`, $Rhat approx 1.030$).],
) <tab:scaling>

@fig:depth-scaling and @tab:scaling isolate parallel-in-time scaling across $D in {2..7}$ and $K in {4, 8, 16, 32}$. On `logreg_100k_d128` (serial step cost 0.290 ms; all 10 scaling rows pass with $Rhat <= 1.005$), Binary-Tree beats Serial Surrogate HMC at every depth $D in {2..7}$, peaking at 1.57x at $D = 5$ ($B = 31$, 0.924 ms/batch, 5,409 steps/s, 2,340.0 Bulk-ESS/s) before hardware saturation reduces gains at $D = 6$ (1.38x) and $D = 7$ (1.11x). Linear-Lookahead peaks at $K = 8$ (1.26x, 5.42 steps/batch) and falls to 0.73x at $K = 32$ (3.66 ms/batch). On `curved_student_t_100k_d32` (serial step cost 0.122 ms, acceptance $alpha approx 0.56$), the shorter 3-chain sweep yields $Rhat = 1.029$--$1.030$ (`unres.`): Linear-Lookahead falls monotonically from 0.46x to 0.10x, whereas Binary-Tree sits near 1.04x--1.07x across $D in {3, 4, 5}$ (within the 13%--15% across-chain timing SD).

== Surrogate Degradation Stress Test, Prefix Survival, and Cost-Model Evaluation

To evaluate Theorem 2 and Proposition 1 across the surrogate-quality spectrum, we progressively perturb the frozen Laplace Hessian and center on `logreg_100k_d128` across 8 levels $eta in [0.000, 0.800]$, sweeping the full-window post-warmup draft-exact match rate $hat(q)_"full"$ from 0.909 down to 0.000 (distinguished from the all-post-warmup match rate $hat(q)_"all"$ over all committed post-warmup steps, which differs by at most 0.0035 due to straddling batches). Committed steps per batch and prefix-agreement survival probabilities $hat(S)_j$ are pooled with identical batch weighting ($sum_c X_c / sum_c B_c$ and $sum_c S_(c, j) / sum_c B_c$) over the same full post-warmup batches ($b >= n_"warmup"$ and $b + K <= T$) across 3 dispersed chains.

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig3_surrogate_stress_crossover.svg", width: 100%),
  caption: [Surrogate degradation stress test on `logreg_100k_d128` (3 dispersed chains, 200 warmup + 1,000 draws). Left (A): transitions per second versus full-window post-warmup draft-exact match rate $hat(q)_"full"$, overlaid with the Proposition 1 baseline ($eta = 0$) batch-cost transfer evaluated at measured held-out agreement (dashed). Right (B): batch-weighted pooled full-window steps per batch (error bars: $plus.minus 1$ unweighted across-chain SD) versus the geometric approximation $(1 - q^K)/(1 - q)$ and Binary-Tree depths $D = 5, 6$.],
) <fig:stress>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table4_surrogate_stress.typ",
  caption: [Matched-window surrogate degradation stress test on `logreg_100k_d128`. `q_full` is the batch-weighted match rate. `Pool tau (Ch SD)` reports batch-weighted pooled steps/batch $sum_c X_c / sum_c B_c$ (which matches $1 + sum_(j=1)^(15) hat(S)_j$ within $2 times 10^(-15)$ on every row as an arithmetic consistency check) with unweighted across-chain SD in parentheses. `Geom (Err%)` reports $(1 - hat(q)_"full"^(16))/(1 - hat(q)_"full")$ and its relative deviation from `Pool tau`. `Lin K16 (Pred)` evaluates Proposition 1 at baseline $eta = 0$ batch cost and measured held-out $hat(q)_"full"$.],
) <tab:stress>

@fig:stress and @tab:stress illustrate three properties of the cost model:
1. *Implementation consistency and geometric approximation:* With identical batch weighting on both sides, the empirical prefix-survival sum $1 + sum_(j=1)^(15) hat(S)_j$ matches `Pool tau` within $2 times 10^(-15)$ on every row of @tab:stress (`8.469, 5.686, 3.870, 2.404, 1.640, 1.246, 1.046, 1.000`), confirming counter consistency in the implementation. Using the matched full-window agreement rate $hat(q)_"full"$, the geometric approximation $(1 - hat(q)_"full"^(16))/(1 - hat(q)_"full")$ tracks observed pooled lengths within 0.0% to 1.8% across all 8 rows.
2. *Baseline batch-cost transfer conditional on held-out agreement:* Calibrating compiled-kernel batch latencies at $eta = 0$ ($T_"batch"^"lin" (16) = 2.1605$ ms, $T_"batch"^"tree" (5) = 0.9249$ ms, $T_"batch"^"tree" (6) = 1.2600$ ms) and evaluating Proposition 1 on the 7 held-out perturbations $eta in [0.025, 0.800]$ using each perturbation's measured agreement $hat(q)_"full"$ matches Linear $K = 16$ throughput with 5.9% median relative error (7.1% max; e.g., 2,679 predicted vs. 2,787 observed at $eta = 0.025$; 463 vs. 496 at $eta = 0.800$, with a small ~4%--7% conservative bias because shorter batches at lower $q$ reduce scan work). The calibrated model predicts the $D = 5$ versus $K = 16$ crossing at $q^* = 0.956$ and the $D = 6$ versus $K = 16$ crossing at $q^* = 0.937$. Because both crossings exceed the highest measured agreement ($hat(q)_"full" = 0.909$), both thresholds are extrapolations above the measured sweep, and Part 3 of Proposition 1 is not crossed on this benchmark.
3. *Wall-clock invariance under degradation:* As $hat(q)_"full"$ falls from 0.909 to 0.000, Linear-Lookahead ($K = 16$) drops 7.8x from 3,875 to 496 steps/s, whereas Binary-Tree ($D = 5$) holds a flat 5,399--5,440 steps/s across the regime (10.9x faster than Linear $K = 16$ and 1.57x faster than Serial Surrogate HMC at $eta = 0.800$).

== Numerical Coupling, Non-Gaussian Recovery, and Proposition 2 Ablation

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig4_exactness_trace_ess.svg", width: 100%),
  caption: [Non-Gaussian posterior recovery on `curved_student_t_100k_d32`. Left (A): marginal density and full-chain means of the paraboloid-warped coordinate $w_1$. The frozen Gaussian Laplace surrogate (quadratic mean $w_"MAP" + H^(-1) g_"MAP" = -0.0738$, SD 0.1029) is biased by 0.56 Laplace SDs relative to the independent NUTS reference ($-0.1313 plus.minus 0.0019$, SD 0.1114), whereas Binary-Tree Speculative HMC ($D = 5$) recovers $-0.1343 plus.minus 0.0076$ (SD 0.1075, within 0.38 combined MCSE). Right (B): full 4-chain posterior means across all 32 dimensions versus independent NUTS.],
) <fig:exactness>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table5_exactness_diagnostics.typ",
  caption: [All-chain `float32` numerical coupling and agreement audit across 6 GPU benchmarks (4 chains $times$ 1,750 steps = 7,000 total transitions per row). `Diff Flags / 7000` counts total differing accept/reject flags versus `Serial Surrogate HMC` across all chains and steps (including downstream post-divergence steps after an initial flip); `1st Diff/Flip` reports the earliest coordinate-difference step and earliest flag-flip step across the 4 chains; `Max |Diff|` is the worst-case all-chain coordinate difference; `Max |z|` and `Med. SD Err` compare against the independent 4-chain NUTS reference (`n/a` on `nonlinear_mlp_50k_d52`).],
) <tab:exactness>

@fig:exactness illustrates non-Gaussian target recovery on `curved_student_t_100k_d32`: the frozen Gaussian Laplace surrogate misses the downward paraboloid curvature on $w_1$ by 0.56 standard deviations ($-0.0738$ vs. $-0.1313 plus.minus 0.0019$), yet Binary-Tree ($D = 5$) recovers the shifted mean ($-0.1343 plus.minus 0.0076$) and widened scale (SD 0.1075 vs. 0.1114), achieving $"max" |z| = 2.09$ across all 32 coordinates ($Rhat = 1.0170$, bulk ESS 228.9, tail ESS 83.4).

@tab:exactness reports the all-chain `float32` audit referenced in Remark 1. On `float64` CPU unit tests of the timed kernels, both topologies match `Serial Surrogate HMC` to `0.00e+00` with 0 flag differences under matched arithmetic (and match all flags on dense-draft batched matvecs with coordinate rounding $<= 10^(-14)$). On GPU `float32`, batched dense surrogate drafting causes 1-ULP coordinate differences from step 0 (`1st Diff = 0` on every row), while the earliest accept/reject flag flip occurs later (`1st Flip = 72` on `logreg_100k_d128`, `18`--`57` on `covtype_200k`, `141` on `curved_student_t_100k_d32`, `563`--`692` on `poisson_glmm_100k_d64`, and `none` on the two controls). Once a chain diverges after its first flip, subsequent steps evaluate different states and accumulate additional flag differences, yielding 12--18 differing flags out of 7,000 on `poisson_glmm_100k_d64`, 24--25 on `curved_student_t_100k_d32`, 112--136 on `logreg_100k_d128`, 552--747 on `covtype_200k`, and 0 on both controls. Thus `float32` trajectories decorrelate from the serial chain, while posterior agreement against independent NUTS remains within $"max" |z| = 2.05$ to $2.94$ (median relative SD error 1.0% to 2.6%) on the three targets meeting the study gate.

To illustrate Proposition 2 empirically on the Tesla T4 GPU alongside our closed-form counterexample, we sampled $Normal(0, 1)$ for 12,000 post-warmup transitions ($epsilon = 0.35, L = 4$) under two regimes: (i) a frozen misspecified quadratic surrogate shifted by $+0.6$ (`Binary-Tree`, $D = 4$), and (ii) an online state-dependent surrogate updating local stiffness at each state via $k(q_t) = 0.2 + 2.5 sigma(2 q_t)$ without a reverse-map correction. The frozen misspecified surrogate recovered $Normal(0, 1)$ (mean $-0.0060$, SD $1.0061$, acceptance 69.5%, ESS 2,423.9, $z = -0.30$), whereas the state-dependent surrogate had higher acceptance (84.1%) and ESS (4,584.1) yet converged to a biased distribution (mean $-0.3017$, SD $1.0956$, $z = -18.64$).

== Large-Scale Simulation Meta-Regression: OSF Archive ($N = 1,152,000$)

To test whether speculative amortization scales to million-row workloads while clearing the convergence gate across all tested samplers, we benchmarked the GPU kernels on the simulation meta-regression archive from `osf.io/xgkzv` (`double_bounded_simulation/full_sim_result.RDS`, $N = 1,152,000$ rows). The binary response is 95% credible-interval coverage of the true causal effect (`pq_0.025 <= x_y_coef <= pq_0.975`, 71.38% positive rate). We fit Bayesian Bernoulli logistic regression ($w tilde Normal(0, I_60)$) on $d = 60$ full-rank standardized predictors using orthogonal Helmert contrasts (`contr.helmert`) for the experimental factors (`formula`, `fit_family:fit_link`, `data_family:data_link`, `shape`) plus `x_y_coef > 0`, family/link match indicators, clipped within-dataset relative $Delta "elpd"_"loo"$, $log(1 + "pareto"_k)$, $log(1 + "divergents")$, and two-way interactions ($"cond"(X) = 6.80$; 276.5 MB `float32` design matrix). Phase-1 10-step Newton Laplace fitting completes in 78.3 ms warm (28.88 s cold, residual gradient norm $||g_"MAP"|| = 0.035$, $"cond"(M^(-1/2) H_"MAP" M^(-1/2)) = 77.54$). Surrogate samplers use hand-set $epsilon = 0.14$ and $L_"draft" = 16$ (copied from `logreg_100k_d128`); Delayed-Acceptance HMC was omitted from this 5-sampler run. Standalone T4 batching yields 5.00x effective throughput at $B = 8$ (3.341 ms vs. 2.087 ms at $B = 1$) and 15.49x at $B = 31$ (4.176 ms; `value_and_grad` takes 3.218 ms at $B = 1$).

#figure(
  include "/11-speculative-parallel-hmc/results/tables/tab_osf_megascale.typ",
  caption: [Large-scale NVIDIA Tesla T4 GPU benchmark on the `osf.io/xgkzv` simulation meta-regression dataset ($N = 1,152,000$, $d = 60$, 276.5 MB design matrix; 4 sequential dispersed chains, 350 warmup + 1,400 draws = 5,600 pooled draws, warm Phase-1 Laplace 78.3 ms, surrogate $epsilon = 0.14, L_"draft" = 16$). `Max |z| (SD)` compares against the timed 4-chain BlackJAX NUTS run ($Rhat = 1.0033$, min Bulk-ESS 1,487.4, 0 divergences). Every method clears $Rhat < 1.02$ and pooled min Bulk-ESS $>= 100$ ($Rhat <= 1.0069$, min Bulk-ESS $>= 290.9$).],
) <tab:osf-megascale>

@tab:osf-megascale demonstrates the Proposition 1 regime reversal at $N > 10^6$ with all five samplers clearing the convergence gate:
1. *Speculative scheduling reversal:* At $N = 1,152,000$, the frozen Laplace surrogate achieves 96.45% acceptance ($hat(q)_"post" = 0.9679$), and $B = 8$ is 1.25x cheaper per batch than $B = 31$. Linear-Lookahead ($K = 8$) commits 7.11 steps/batch and achieves 3.38x warm acceleration over Serial Surrogate HMC (0.812 s vs. 2.743 s per chain; 4-chain warm total 3.33 s vs. 11.05 s), outperforming Binary-Tree ($D = 5$) at 2.05x over Serial Surrogate HMC (1.335 s/chain; 4-chain warm total 5.42 s). From the observed compiled-kernel rates (~3.8 ms per Tree batch and ~3.3 ms per Linear batch inferred from chain times), Proposition 1 places the crossover near $q^* approx 0.80$, well below the measured 0.968 match rate.
2. *End-to-end acceleration vs. unbatched HMC and NUTS:* Against tuned unbatched BlackJAX HMC (26.213 s/chain, 107.89 s warm 4-chain, $L = 5$, 0 divergences), Binary-Tree ($D = 5$) runs 19.63x faster and Linear-Lookahead ($K = 8$) runs 32.27x faster. Against BlackJAX NUTS (91.593 s/chain, 375.24 s warm 4-chain, mean $L = 17.7$, 0 divergences), Binary-Tree runs 68.59x faster and Linear-Lookahead runs 112.76x faster (8.06x for Tree and 9.19x for Linear in cold 4-chain totals including XLA compilation: 49.84 s and 43.70 s vs. 401.53 s). In worst-coordinate throughput, Linear-Lookahead ($K = 8$) reaches 94.4 min Bulk-ESS/s (23.3x NUTS at 4.1 Bulk-ESS/s) and Binary-Tree ($D = 5$) reaches 58.4 min Bulk-ESS/s (14.4x NUTS).
3. *Posterior agreement and `float32` precision:* Every sampler clears $Rhat <= 1.0069$ with pooled min Bulk-ESS between 290.9 and 1,487.4 (about 5% of 5,600 draws for the surrogate samplers under diagonal mass preconditioning at condition number 77.54). All four non-NUTS samplers pass the 60-dimensional MCSE $z$-test against the timed BlackJAX NUTS run (`max |z| = 2.56`--`2.89`, 98.3% of coordinates within $|z| < 2.5$, median relative SD error 1.3%--1.8%), with 132/7,000 flag differences for Linear $K = 8$ and 168/7,000 for Tree $D = 5$ vs. Serial Surrogate in `float32` (where $|log ptilde| > 3 times 10^5$ gives 1-ULP rounding of $approx 0.03$--$0.06$ nats).

= Discussion, Limitations, and Practical Guidance

*Two-factor attribution and cold-start scope.* Most of the warm-kernel speedup over our tested unbatched HMC and NUTS configurations arises before speculative scheduling: switching to the tested frozen surrogate kernel (`Serial Surrogate HMC`) yields 5.86x to 8.50x over tuned HMC and 19.68x to 56.42x over NUTS across the four large-$N$ 6-suite targets (comparing complete configurations with different proposals, trajectory lengths, implementations, and tuning). Speculative verification then adds a second warm-kernel factor: Binary-Tree ($D = 5$) reaches 0.91x to 1.58x on the 6-benchmark suite and 2.05x on OSF, while Linear-Lookahead ($K = 8$) reaches 0.30x to 1.31x on the 6-benchmark suite and 3.38x on OSF ($N = 1,152,000$). In one-off cold runs where XLA compilation is not amortized, static tree unrolling makes the first compiled call heavier (e.g., 17.19 s cold 4-chain total for Binary-Tree vs. 14.13 s for Serial Surrogate and 13.63 s for Linear on `logreg_100k_d128`), so scheduling gains apply to warm-kernel or longer amortized runs.

*Sequential chains versus batched chains.* Running $C$ independent chains via `jax.vmap` also amortizes device memory reads and raises post-warmup throughput @lao2020tfpmcmc @hoffman2021adaptive; at $C = B = 31$, standalone `vmap(value_and_grad)` timings suggest batched exact HMC is a strong unbenchmarked baseline for multi-chain throughput. Speculative Parallel-in-Time HMC targets low-chain-count or single-chain latency when $C$ is small, and all 4 chains in our study ran sequentially.

*Quadratic surrogate scope and untested alternatives.* Every benchmark in this study uses a quadratic Laplace surrogate with diagonal mass preconditioning and hand-set step sizes (zero tuning time charged). For a quadratic surrogate, precomputing the $L$-step affine map $A^L$ or running an independence Metropolis-Hastings sampler on the Laplace fit are natural unbenchmarked alternatives, as is Cholesky mass preconditioning from $H_"MAP"$ (which would address the residual ridges on `covtype_200k` and low ESS/draw on OSF). Non-convex targets (`nonlinear_mlp_50k_d52`) and curved funnels (`eight_schools_ncp`) require richer frozen surrogates or target-gradient HMC/NUTS.

*Exponential tree width and `float32` precision.* Binary-Tree evaluates $2^D - 1$ proposals per batch, so memory and compute grow exponentially with $D$ (peaking at $D = 4$ to $5$ on our T4 GPU, with $D = 7$ past peak efficiency). In `float32` on tall datasets, batched reduction order induces 1-ULP coordinate rounding and threshold flips that decorrelate GPU trajectories from the serial chain; applications requiring bitwise coupling across batch sizes must match reduction order or use `float64` with MAP-centered log-likelihood differences.

*Practical selection rule.* Fit and freeze a Phase-1 surrogate, measure compiled-kernel batch latencies $T_"batch"^"tree" (D)$ and $T_"batch"^"lin" (K)$ alongside a short pilot agreement rate $hat(q)$, and evaluate @eq:breakeven and @eq:crossover: deploy Linear-Lookahead ($K = 8$) when $hat(q) > q^*$ and narrow-batch verification is cheaper (as on OSF, $hat(q) = 0.968$, 3.38x), deploy Binary-Tree ($D = 3$ to $5$ on T4-class GPUs) when @eq:breakeven holds and $hat(q) < q^*$ (as on `logreg_100k_d128`, 1.58x), and fall back to tuned HMC/NUTS or a stronger surrogate when pilot acceptance is low or the likelihood is too inexpensive to clear @eq:breakeven.

= Conclusion

Speculative Parallel-in-Time Exact-Target HMC combines frozen symplectic Laplace surrogate drafting with GPU-compiled GEMM-batched verification. Our analysis proves real-arithmetic detailed balance, Peskun ordering over Delayed-Acceptance HMC, pathwise trajectory coupling, the prefix-survival step identity, a conditional ergodic cost model, and a counterexample showing why state-dependent surrogate selection breaks invariance without a reverse-map correction.

Across 7 NVIDIA Tesla T4 benchmarks with 4 sequential chains, switching to the tested frozen surrogate kernel yields 5.86x to 8.50x warm acceleration over tuned unbatched HMC and 19.68x to 56.42x over NUTS on the four large-$N$ 6-suite targets, and speculative scheduling adds up to 1.58x for Binary-Tree ($D = 5$) on `logreg_100k_d128` (0.36x to 15.7x Bulk-ESS/s vs. HMC on the three converged 6-suite targets) and 3.38x for Linear-Lookahead ($K = 8$) on the $N = 1,152,000$ OSF meta-regression (23.3x Bulk-ESS/s vs. NUTS). Cold XLA compilation reverses the scheduling gain at short horizons, `float32` reduction order decorrelates GPU trajectories, and `covtype_200k`, `nonlinear_mlp_50k_d52`, and `eight_schools_ncp` mark diagonal-mass, non-convex, and small-$N$ limits.

#heading(numbering: none)[AI Assistance Disclosure]

This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
