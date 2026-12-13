#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Speculative Parallel-in-Time HMC on a T4 GPU",
  subtitle: "Single-chain latency, batch costs and floating-point replay",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    How much time can a GPU save by checking several possible futures of one Hamiltonian Monte Carlo chain? We measured fixed-length runs on a Tesla T4 with four chains executed sequentially. Most of the gain over unbatched BlackJAX HMC came from switching to a frozen Laplace proposal. Holding that proposal fixed, a binary tree cut warm sampling time by a factor of 1.58 on logistic regression. On a 1.15M-row simulation archive, linear lookahead won, advancing 7.11 transitions per batch for a 3.38× speedup. Compilation erased the tree's advantage on logistic regression. In single precision the serial and batched chains sometimes made different Metropolis decisions. We did not measure time to convergence or throughput with concurrent chains.
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "speculative execution",
    "GPU acceleration",
    "prefetching MCMC",
    "float32 precision",
  ),
  bib-path: "/11-speculative-parallel-hmc/manuscript/references.bib",
)

#show table: set text(size: 7.8pt)
#show table: set par(justify: false)

= What goes into a batch?

Evaluating $log pi(q)$ or $nabla log pi(q)$ on $N = 10^5$ rows can read tens of megabytes. For independent chains, a GPU can evaluate many parameter vectors together @lao2020tfpmcmc @hoffman2021adaptive. Within a chain the next position depends on a decision we have yet to make. We can still batch the work if we can afford to check proposals we may discard.

We fit a quadratic Laplace potential $tilde(U)(q)$ once, retaining the linear term at the fitted mode. We keep any planning randomness $kappa_"plan"$ separate from sampling. For each transition we refresh the Gaussian momentum, take $L_"draft"$ leapfrog steps with the frozen force and test the endpoint with the true Hamiltonian @neal2011mcmc @rasmussen2003gaussian. After the fit this requires zero target gradients. In real arithmetic, leapfrog followed by momentum negation is a volume-preserving involution. The Metropolis correction therefore preserves $pi$. We discard the momentum, so its final sign is immaterial.

Freezing suffices for this argument. Choosing stiffness from the starting state can give a different reverse map. In our Gaussian test this choice gave a standardized mean error of $z = -18.64$. For the same proposal, two-stage delayed acceptance @christen2005markov accepts with probability $min(1,x) min(1,y) <= min(1,x y)$ where $x$ is the surrogate Metropolis ratio and $y$ is the true ratio divided by $x$, both positive. The one-stage test thus weakly dominates in Peskun order @peskun1973optimum @banterle2019accelerating. Either method can be faster if evaluation costs differ.

== Two ways to forecast the next state

Both schedules assign a momentum and a uniform draw to each transition index. At batch start $b$, offset $j$ uses both draws from $b+j$. The GPU evaluates the target log densities of all proposed endpoints together. For regression this amounts to multiplying the design matrix $X$ by $W^top$, where each row of $W$ holds one proposal. This follows earlier work on full trees @brockwell2006parallel, predicted paths and level-shared draws @strid2010efficient, and serial replay @angelino2014accelerating.

Linear lookahead drafts $K$ consecutive transitions along one predicted path. The simplest rule assumes every proposal succeeds. At the first rejection we record the unchanged position and discard the remaining proposals, which started down the wrong path.

In the timed runs we instead predict acceptance when the step's uniform draw $u$ falls below the surrogate Metropolis probability $tilde(alpha) = min(1, exp(-Delta tilde(H)))$. Here $Delta tilde(H)$ is the change in surrogate potential plus kinetic energy. We verify each step in order using the same $u$ and the true probability $alpha = min(1, exp(-Delta H))$. A predicted rejection leaves the draft at its current position. If the true test also rejects, the next proposal still starts at the right position. At the first disagreement we record the true outcome and restart from that state, reusing the unconsumed draws.

Let $tau_"lin"(K)$ count the transitions recorded in a batch. We always record the first step and reach step $j+1$ only if all $j$ earlier predictions were correct. If $S_j$ is the probability that the first $j$ decisions agree at a full-window batch start, then
$ EE[tau_"lin"(K)] = 1 + sum_(j=1)^(K-1) S_j. $
The approximation $(1 - q^K)/(1 - q)$ assumes $S_j = q^j$ with match probability $q$ (limit $K$ at $q=1$). The marginal acceptance rate alone cannot give those probabilities.

The binary tree drafts both possible successors at each branch, giving $2^D - 1$ candidates over $D$ levels. Every node at the same depth shares the same draws. Following the verified branch emits $D$ transitions per full batch, including repeated positions on rejection. Both schedules truncate the final output to the requested horizon.

= Timing a fixed run on the T4

We ran four chains sequentially on a Colab Tesla T4 (JAX 0.11.1, BlackJAX 1.7.1) @bradbury2018jax @cabezas2024blackjax. Each warm time includes in-kernel randomness, 350 discarded transitions and 1,400 retained draws in `float32`. Standard deviations describe chains within one session. Minimum bulk ESS/s divides pooled effective sample size by the sum of the four sampling times. Four-chain warm totals also charge setup and tuning. Cold totals include the first compiled call, which already executes one chain, plus three warm chains and cold setup.

We initialized at $w_"MAP" + s_"disp" "sd"_"MAP" xi_c$ using diagonal curvature scales and independent standard normal noise. In table order, the hand-set triples $(epsilon,L_"draft",s_"disp")$ were $(0.14,16,1.5)$, $(0.22,16,1.2)$, $(0.095,14,1.0)$, $(0.14,16,1.2)$, $(0.12,16,1.0)$ and $(0.22,12,0.5)$. These local starts can miss other modes. Surrogate tuning carries zero recorded cost. BlackJAX uses timed dual averaging with step sizes clipped to $[0.01,0.55]$ for HMC and $[0.01,0.8]$ for the No-U-Turn Sampler (NUTS). HMC uses a heuristic trajectory length. Its upper step-size limit binds on two targets.

The study screens rows at $Rhat < 1.02$ and minimum pooled bulk ESS $>= 100$. This screen omits tail ESS. Using $Rhat < 1.01$ and bulk and tail ESS $>= 400$ for four chains @vehtari2021rank leaves the curved Student-$t$ surrogate results unresolved ($Rhat = 1.017$, tail ESS $82$–$83$). We treat those timings as exploratory. Covertype and the neural network fail even the study screen across all methods, as do the surrogate methods on Eight Schools.

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig1_gpu_speedup.svg", width: 96%),
  caption: [Single-chain warm wall-clock time (top) and multi-chain min Bulk-ESS/s (bottom) across 6 T4 benchmarks (4 sequential chains). Rows failing $Rhat < 1.02$ or bulk ESS $>= 100$ are marked unres.],
) <fig:gpu-speedup>

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table2_main_benchmarks.typ",
  caption: [Four sequential T4 chains with 350 warmup steps and 1,400 draws each. “vs. Surr” compares warm sampling times with serial surrogate HMC. The other ratios compare complete unbatched baseline configurations.],
) <tab:main-bench>

== What changes when we hold the proposal fixed?

On the first four targets in @tab:main-bench, serial surrogate HMC ran 5.86× to 8.50× faster than unbatched HMC ($L = 5$ to $6$) and 19.68× to 56.42× faster than NUTS. We isolate scheduling by dividing the serial surrogate time by the speculative time. @fig:gpu-speedup shows both times alongside the effective sample rates.

On logistic regression the depth-5 tree took 0.328 s per chain, a 1.58× warm speedup. Its 2,570.7 bulk ESS/s was 15.7× HMC and 20.3× NUTS. Linear lookahead ($K = 8$) reached 1.31× at $alpha = 0.908$. Starting cold changed the ranking. The four-chain totals were 17.19 s for the tree, 14.13 s for serial, 13.63 s for linear, 31.79 s for HMC and 85.36 s for NUTS.

The tree ratios were 1.06× on Covertype ($Rhat = 1.180$), 1.05× on curved Student-$t$ and 0.91× on the Poisson GLMM. On the curved target the tree managed 294.1 bulk ESS/s against HMC's 807.6, a ratio of 0.36. Linear ran at 0.30× to 0.76× on these three targets, despite 91.75% acceptance on the GLMM. Its timed loop includes survival counters and writes to the chain buffer. On the two controls the tree ratios were 0.52× and 0.87×, and linear fell to 0.11× and 0.08×.

== Why linear lookahead won on 1.15M rows

We fit a logistic meta-regression to the simulation output in OSF archive `xgkzv`. Each row records whether an interval covered the simulated effect. The design matrix occupies 276.5 MB. We used $(epsilon,L_"draft",s_"disp")=(0.14,16,1.2)$ and omitted delayed acceptance. The fitted gradient norm was 0.035. Tuned HMC used 5 steps, although the original protocol specified 16. The timed NUTS chains supply the moment reference here. The six-target suite uses separate reference runs where available.

#figure(
  include "/11-speculative-parallel-hmc/results/tables/tab_osf_megascale.typ",
  caption: [OSF simulation archive ($N = 1,152,000, d = 60$, four sequential chains, warm Laplace fit 78.3 ms). All five methods passed the study screen. The largest observed $Rhat$ was 1.0069 and the smallest bulk ESS was 290.9. Dashes indicate unavailable diagnostics.],
) <tab:osf-megascale>

Linear accepted 96.45% of proposals and matched 96.79% of decisions after warmup ($hat(q)_"post" = 0.9679$). It committed 7.11 steps per batch over the full run. A standalone $B = 31$ density call took 1.25× as long as $B = 8$ (4.176 vs. 3.341 ms). Linear took 0.812 s per chain against 2.743 s for serial and 1.335 s for the tree, giving gains of 3.38× and 2.05× over serial (@tab:osf-megascale). The warm time ratio against NUTS was 112.76×. At 94.4 bulk ESS/s the corresponding efficiency ratio was 23.3×. The OSF runner charges the shared fit only to surrogate methods in setup-inclusive totals. The single-chain and ESS/s ratios exclude that charge.

Dividing warm times by batch counts gives about 3.8 ms for the tree and 3.3 ms for linear. Equating $D/t_"tree"$ and $EE[tau_"lin"(K)]/t_"lin"$ under the geometric approximation puts the crossover near $q^* approx 0.80$, below the observed 0.968. This estimate uses the same run it explains.

== What happens when the draft deteriorates?

We shifted the fitted logistic mode and perturbed the curvature matrix, scaling both changes by $eta in [0, 0.8]$ (@fig:stress). For batches starting after warmup with room for a full window, $hat(q)_"full"$ counts matches divided by committed steps. Reconstructing the mean prefix length from the same survival counts checks the bookkeeping. Reusing the baseline batch cost with each perturbation's measured agreement gave 5.9% median and 7.1% maximum error in linear throughput. The modeled crossings for depths 5 and 6 (0.956 and 0.937) both exceed the largest measured agreement, 0.909. The tree stayed between 5,399 and 5,440 steps/s even at $q=0$.

#figure(
  image("/11-speculative-parallel-hmc/results/figures/fig3_surrogate_stress_crossover.svg", width: 96%),
  caption: [On logistic regression ($N = 100000$, $d = 128$) linear throughput ($K = 16$) fell 7.8× from 3,875 to 496 steps/s as $hat(q)_"full"$ fell from 0.909 to 0.000. The tree ($D = 5$) maintained about 5,400 steps/s.],
) <fig:stress>

= When replay diverges

With matched arithmetic the CPU `float64` tests report 0.00e+00 position difference. The dense matrix test allows differences below $10^(-14)$ while requiring identical flags. Bitwise replay requires the same proposal arithmetic, kinetic energies, cached log densities, reduction order and comparisons.

On the T4, matrix–matrix and matrix–vector products can sum terms in different orders. At $|log ptilde| approx 10^5$ one `float32` ULP is about $8 times 10^(-3)$ nats, rising to $0.03$–$0.06$ on OSF. Coordinate differences as small as 1 ULP appeared at step 0. The first different decisions came at steps 18–57 on Covertype, 72 on logistic regression and 141 on curved Student-$t$. After a decision changes, the two runs can start the next step from different positions. The 12–136 differing flags on the three large targets passing the study screen and 132 linear or 168 tree differences on OSF include downstream effects. The largest coordinate gap, 1.98, occurred on unresolved Covertype.

#figure(
  include "/11-speculative-parallel-hmc/results/tables/table5_exactness_diagnostics.typ",
  caption: [All-chain `float32` numerical coupling and agreement audit (4 chains $times$ 1,750 steps = 7,000 transitions/row).],
) <tab:exactness>

For the three large targets passing the study screen, @tab:exactness gives $max |z| = 2.05$–$2.94$ and 1.0%–2.6% median relative SD error against independent NUTS. The code flags agreement if at least 90% of coordinates have $|z| < 2.5$ and all have $|z| < 4.5$. These checks cannot establish stationarity in finite precision. Accumulating per-observation differences from the fitted mode or using `float64` might reduce rounding error. We timed neither change.

= How else could we use the GPU?

Standalone density calls at $B = 31$ took $1.97$ to $3.62$ times as long as $B = 1$ on the four large targets (8.6× to 15.7× throughput). Even the $N = 8$ control took $0.094$ ms at $B = 1$. These timings include dispatch and do not measure GDDR6 traffic or the cost inside a compiled sampler.

For logistic regression, evaluating log densities and gradients together took 0.449 ms at $B=1$ and 1.088 ms at $B=31$. Ignoring other costs gives $31/(5 times 0.001088)$, about 5,700 transitions/s for 31 HMC chains. Transferring the observed ESS per draw and retained fraction suggests about 2,000 bulk ESS/s against the tree's measured 2,571. Assuming 31 serial surrogate chains cost one tree batch gives about 33,000 transitions/s. These are estimates. For aggregate throughput we would first benchmark independent chains in parallel at widths 8 and 31, including NUTS.

A quadratic draft also admits a fixed affine map. Let $A$ be one leapfrog step in coordinates centered at the quadratic minimum $mu$. Then $(q_L - mu,p_L) = A^L (q - mu,p)$, so one $2d times 2d$ product can replace 12–16 sequential updates. Independence Metropolis could check $B$ Laplace proposals in parallel without discarding speculative branches. Its acceptance need not equal the observed HMC rates of 90%–96%. A dense Cholesky mass based on the potential Hessian $H_"MAP"$ at the fitted mode is worth testing given the roughly 5% bulk ESS per draw on OSF (291–312 / 5,600) despite 96% acceptance. We did not test these alternatives, adaptive prefetch trees or non-quadratic drafts.

= Which guarantees carry over?

The T4 timings use JAX. A separate Rust implementation uses transition-indexed Philox draws and double-precision endpoint evaluations for both linear prediction rules. Let $ell_"curr"$ and $ell_"prop"$ denote the current and proposed target log densities, and $K_0$ and $K_1$ the initial and final kinetic energies. After checking that all four inputs are finite, the reference computes
$ -Delta H = (ell_"prop" - ell_"curr") + (K_0 - K_1). $
The timed kernels form $(ell_"prop" - K_1) - (ell_"curr" - K_0)$. When $|ell| approx 10^5$ dwarfs the kinetic energies, rounding each large total before subtraction can erase a small kinetic difference. Grouping like terms preserves that difference through the first subtraction, though it cannot recover precision already lost in either log density.

The reference checks each result only when verification reaches it. If the batch evaluation fails, it retries endpoints individually in order through the first disagreement. A non-finite value or error beyond that point belongs to a discarded path and cannot invalidate the verified prefix.

A separate window sampler batches independent chains in lockstep. One GPU call evaluates the initial log densities and gradients for all chains. Each window of $L$ positions includes a position whose gradient is already known, so only $L-1$ further calls are needed. Carrying the selected position and gradient into the next window gives $1 + T (L-1)$ batched calls for $T$ windows. Selecting among window positions changes the transition kernel. The single-chain speedups above do not measure this sampler.

A mechanized Lean 4 proof covers delayed acceptance, where a proposal must pass both a cheap screen and a correction test. The speculative schedule assumes rejection and evaluates successive indexed steps from the unchanged state. It records each rejection and the first acceptance, then discards the rest of the batch. Until acceptance, every step starts from the same state as in serial execution. Repeating the argument from the accepted state gives the same state sequence and final state for any positive batch size and finite horizon, provided both schedules use the same function of state and step index. The version allowing errors returns the same result or the same first error as serial execution. These theorems do not establish that different floating-point kernels implement the same step function or verify the timed HMC schedules.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
