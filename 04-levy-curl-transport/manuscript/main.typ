#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges",
  subtitle: "What terminal weights missed on Rosenbrock",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    We tested two ways to improve a 24-step sequential Monte Carlo bridge on nine 10-dimensional targets. Capped stable noise reduced absolute log-evidence error in 24 of 72 paired comparisons. Adding curl did so in 36 of 72. Neither change showed a consistent advantage. On Rosenbrock, the combined adaptive bridge ended with an effective sample size of $12.5%$, yet only $6.7%$ of initial particles had descendants. Across four seeds the mean log-evidence error was $-2.15$ nats. The terminal weights alone gave little indication of how much ancestry the bridge had lost.
  ],
  keywords: (
    "Bayesian inference",
    "Sequential Monte Carlo",
    "subordinated bridges",
    "Pareto khat",
    "negative results",
  ),
  bib-path: "/04-levy-curl-transport/manuscript/references.bib",
)

#show table: set text(size: 8.0pt)
#show table: set par(justify: false)

= The matched $2 times 2$ experiment

We estimate $Z = integral_(RR^d) ptilde(x) dif x$ by moving $N$ particles from a base density $p_0$ through $tilde(gamma)_k(x) = p_0(x)^(1 - beta_k) ptilde(x)^(beta_k)$, with $beta_0 = 0$ and $beta_K = 1$. At $K = 24, N = 1024$, we varied the noise law and switched curl on or off. All four variants used an adaptive Student-$t$ base, an annealing grid fitted to the spread of energy differences, antithetic pairs and partial resampling.

For each seed we used the same random keys across variants to fit the plans and a separate shared key for execution. We fitted each plan on eight batches of 128 particles using detached rollouts and a log-variance loss @richter2020vargrad @nusken2021solving. With resampling, the loss sums stepwise variances. Its smoothness penalty compares successive whitened displacements in the same array slot, which can change ancestry. The base covariance update adds a $0.1 I$ ridge before eigenvalue clipping. We froze the plan before execution.

Each entry counts seeds with a smaller $|log Zhat|$ after adding the indicated component. All nine targets have $log Z = 0$. The columns reuse runs, so the paired outcomes are dependent.

#table(
  columns: (1.7fr, 1fr, 1fr, 1fr, 1fr),
  align: (left, center, center, center, center),
  stroke: none,
  table.header([Target], [Lévy, no curl], [Lévy, curl], [Curl, Gaussian], [Curl, Lévy]),
  table.hline(),
  [Student-$t$], [2], [1], [2], [2],
  [Student-$t$ mixture], [1], [3], [2], [2],
  [Four-mode Gaussian], [1], [0], [2], [1],
  [Rosenbrock], [1], [2], [1], [2],
  [Neal's funnel], [0], [2], [2], [4],
  [Main suite], [5/20], [8/20], [9/20], [11/20],
  table.hline(),
  [Shifted Cauchy], [1], [1], [1], [2],
  [Far Student-$t$ mixture], [2], [0], [2], [2],
  [Rotated Gaussian], [4], [1], [4], [1],
  [Twisted banana], [0], [2], [1], [3],
  [Stress suite], [7/16], [4/16], [8/16], [8/16],
  table.hline(),
  [Both suites], [12/36], [12/36], [17/36], [19/36],
)

Capped subordination beat Gaussian noise ($alpha_k equiv 2$) in 24/72 comparisons (33%). Curl won 36/72 (50%). Without curl, subordination went 0/4 on both `neals_funnel_10d` and `twisted_banana_10d`. Absolute error rose by $+0.755 plus.minus 0.217$ nats (mean and sample SD) and $+0.546$ nats on average, respectively. With curl, it went 0/4 on `student_t_far6_10d` ($+0.129$ nats).

= What the two changes do

== Capping the random scale

We draw a positive $(alpha_k/2)$-stable subordinator $tau_k$ using Chambers–Mallows–Stuck @chambers1976method. In whitened coordinates the innovation has conditional variance
$ sigma_k^2 := 2 (Delta t_k)^(2 / alpha_k) tau_k^"cap", quad tau_k^"cap" = "clip"(tau_k, 10^(-4), tau_max). $
The planner starts the cap at 8.0. On each of the first four passes it retains 40% of the previous value and adds 60% of a target in $[3.5, 6.0]$. The fitted cap can therefore exceed 6.0, as it did on Rosenbrock (6.0512).

At $K = 24$ ($Delta t_k = 1/24$), the variance relative to Brownian noise is $(Delta t_k)^(2/alpha_k - 1) tau_k^"cap"$. The time factor is $0.30$ at $alpha_k = 1.45$ and $0.51$ at $alpha_k = 1.65$. For illustration, at caps 3.5 and 6.0 the probability $P(tau > tau_max)$ ranges from $5.0%$ to $14.7%$ across these two indices.

- At $alpha = 1.45$, the median variance ratio is $0.27$. Raising the cap from 3.5 to 6.0 increases the mean from $0.41$ to $0.50$ and the maximum from $1.05$ to $1.80$.
- At $alpha = 1.65$, the median is $0.45$ and the mean rises from $0.64$ to $0.72$.

The bounded Gaussian scale mixture loses the stable law's power-law tails. Changing $alpha_k$ also changes the typical step size and the pilot trajectories. We did not run a Gaussian control matched for step variance.

On `aniso_rot_gauss_10d` ($kappa = 400$), RMSE was $0.196$ for the adaptive Gaussian control, $0.057$ for `Adapt. Lévy (No Curl)`, $0.077$ for curl alone and $0.212$ for `Adaptive Lévy-Curl + WFR`. Each single change won $4/4$ pairs (one-sided sign-test $p = 0.0625$ before multiple comparisons). This stress test left the anisotropy in place. Laplace whitening would solve the Gaussian geometry directly.

== Curl with and without score taming

Up to a scalar multiplier, our curl term $w_phi^"curl" (x, t_k; tilde(s)) = tilde(J)_k tilde(s)$ uses a skew-symmetric matrix with a low-rank factorization $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$. For an untamed score $s_k = nabla log tilde(gamma)_k$, skew-symmetry forces both $nabla dot (tilde(J)_k s_k) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k) equiv 0$ and $(tilde(J)_k s_k)^top s_k equiv 0$, so
$ nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0. $
In a smooth, untamed small-$h$ expansion at fixed $tau_k$, this removes the curl contribution to the leading conditional mean $EE[log G_k | x_(k-1) = x, tau_k]$. Individual increments still fluctuate. The experiment tames the score with strength 0.35. Multiplying the score by a spatial factor $a(x)$ adds $tilde(gamma)_k nabla a dot (tilde(J)_k s_k)$ to the weighted divergence. The cancellation need not survive, and the identity gives no finite-$K$ variance prediction.

= Evidence and its second moment

Assume finite, positive base and target densities almost everywhere, $0 < Z < infinity$, and a fixed plan with nonsingular Gaussian transitions. Conditional on the scale, the incremental weight $G_k$ is the ratio of successive potentials times the reverse transition density divided by the forward density. The common scale law cancels, including its atoms. Integrating out the previous position leaves the next potential @neal2001annealed @delmoral2006sequential @chopin2020introduction.

At a resampling step, systematic selection gives parent $i$ expected offspring $N w_i^lambda / sum_j w_j^lambda$. Each copy carries $w_i^(1-lambda)$ and we accumulate the common multiplier $(sum_j w_j^lambda)/N$. Multiplication recovers $w_i$ in expectation. Antithetic coupling preserves each marginal transition. Thus the expected unnormalized terminal measure equals the target for finite $K$ and even $N$, including $EE[Zhat_N] = Z$. Taking logs can introduce bias. For one frozen Laplace plan on `blr`, 64 executions at $N = 64$ gave $"mean"(Zhat / Z) = 1.0570 plus.minus 0.0582$ (Monte Carlo standard error, $z = 0.98$).

== The shifted Cauchy

On `cauchy_shifted_10d` ($nu = 1.0$), the adaptive base has $nu_0 in [2.2, 3.5]$, hence $nu_0 >= 2.2 > 2 nu = 2.0$. For fixed $N,K$, reaching radius $r$ requires either a starting radius above $r/2$ or a displacement above $r/(2K)$ along some lineage. The drift is bounded and the Gaussian scales are capped. A union bound over all starts and steps gives probability $O(r^(-nu_0))$ that any terminal particle lies outside radius $r$, even with cloning.

Let $W_r$ be the estimated unnormalized mass outside that radius. Its expectation is of order $r^(-nu)$. By Cauchy–Schwarz,
$ EE[Zhat_N^2] >= EE[W_r^2] >= EE[W_r]^2 / P(W_r > 0). $
The lower bound grows at least as $r^(nu_0 - 2 nu)$. Thus the evidence estimate has infinite second moment, as does a single unresampled path weight ($EE[W^2] = infinity$). This argument says nothing about the second moment of the log estimate.

Across the four adaptive variants, mean terminal $khat$ ranged from $0.46$ to $0.71$. Four-seed log-evidence RMSE ranged from $0.077$ for `t-Base Gauss (No Curl)` to $0.152$ for dynamic $alpha_k < 2$ without curl. The full Gaussian comparison also changes base location and scale calibration. Cauchy projections have infinite first absolute moment, so sliced $W_1$ here compares two finite clouds only.

= What the terminal weights missed on Rosenbrock

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal ESS (%) across five 10D targets ($K = 24, N = 1024$). On Rosenbrock the Gaussian bridge averaged $0.18%$ and the combined adaptive bridge averaged $12.5%$.],
) <fig:ess>

#figure(
  image("../results/figures/fig3_reliability_frontier.svg", width: 96%),
  caption: [Terminal ESS vs. terminal Pareto $khat$ across all 160 main runs (8 variants $times$ 5 targets $times$ 4 seeds), colored by $|log Zhat_N|$. Red points left of $khat = 0.67$ show low terminal $khat$ and high terminal ESS coexisting with large evidence errors under frequent cloning.],
) <fig:frontier>

The combined adaptive bridge resampled on average $22.8$ times in $24$ steps ($lambda_k in [0, 0.75]$). Only the first 23 steps were eligible. Mean minimum pre-clone ESS was $5.5%$, mean maximum pre-clone $khat$ was $0.88$ and just $6.7%$ of initial particles left descendants. Terminal ESS averaged $12.5%$, about $68 times$ the Gaussian bridge's $0.18%$ (@fig:ess).

The mean terminal $khat$ of $0.6669$ was just below the single-step importance sampling guideline of $0.668$ at $N = 1024$ @vehtari2024pareto. Two seeds exceeded it. Seed 0 ended with $khat = 0.488$ and ESS of $20.7%$, yet missed $log Z$ by $-2.557$ nats (@fig:frontier). We used BlackJAX tail selection. This diagnostic describes remaining weights and cannot recover discarded lineages.

All 16 adaptive Rosenbrock errors were negative. The four combined runs averaged $-2.153$ nats, compared with $-0.543$ nats on `neals_funnel_10d` at $8.5%$ ancestor survival. The tables use “bias” for the sample mean error.

= What improved accuracy

Across @tab:ablation and @tab:stress, “Adapt. Gauss” and “t-Base Gauss” name the same adaptive Student-$t$ base with Gaussian innovations. Relative to the plain Gaussian bridge, the four adaptive configurations reduced Rosenbrock log-evidence RMSE from $5.213$ to $1.978$–$2.331$ and four-mode Gaussian mixture RMSE from $0.553$ to $0.202$–$0.305$. The comparison changes several settings together. Across adaptive configurations, mean CPU times to fit and execute a plan were $0.28$–$0.69$ s on seeds 1–3. The first Gaussian runs took $6.7$–$10.7$ s including XLA compilation.

The external comparisons (@tab:sota_pdb, @tab:laplace_pdb) used different budgets. BlackJAX SMC used 512 particles with five untuned random-walk Metropolis moves of scale $0.5/sqrt(d)$ per temperature, about 12,000 proposals on the single Student-$t$ target. We used its terminal weights. We did not benchmark gradient-based SMC, CMCD, NETS or SCLD at equal cost.

- On Neal's funnel the combined bridge had RMSE $1.109$ versus $0.896$ for BlackJAX SMC. Sliced $W_1$ was $5.35$ versus $1.00$ for NUTS. On twisted banana the combined bridge beat SMC on only one seed despite lower RMSE.
- On `blr`, the origin-centred bridge scored $256.5$ nats RMSE and the Laplace version $0.108$. Initial scale also changed from 1.6 to 1.25 and degrees of freedom from 2.5 to 3.0. Direct `Laplace t5 IS` ($K = 0$) scored $0.015$ using $1/50$ as many rollout evaluations ($1024$ densities versus 51,200 values and gradients). Both Laplace methods also require optimization and a Hessian.
- On `eight_schools_noncentered` ($log Z = -32.004$), direct IS scored $0.857$ (ESS $0.8%$, $khat = 1.22$), BlackJAX SMC $1.056$, `Laplace + Lévy-Curl` $0.474$ and `Laplace + Adapt. Gauss` $1.359$. The bridges split the four pairs. Gaussian seed 1 accounted for $92.8%$ of its squared error. On the other three seeds Gaussian scored $0.42$ versus $0.54$.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Eight-variant ablation and matched $2 times 2$ cross across five 10D targets ($K = 24, N = 1024$, 4 seeds, true $log Z = 0$).],
) <tab:ablation>

#figure(
  include "../results/tables/stress_suite.typ",
  caption: [Four-seed stress suite with $K = 24, N = 1024$ for bridges and $N = 512$ for weighted random-walk BlackJAX SMC.],
) <tab:stress>

#figure(
  include "../results/tables/sota_posteriordb.typ",
  caption: [Above the rule we report empirical sliced $W_1$, mode-mass total variation and log-evidence RMSE. Below it we report RMS standardized mean error, relative SD error and mean log evidence (RMSE in parentheses where quadrature is available). All summaries use four seeds.],
) <tab:sota_pdb>

#figure(
  include "../results/tables/laplace_posteriordb.typ",
  caption: [Frozen Laplace preconditioning on posteriordb ($N_"exec" = 1024$). We compare $K = 0$ `Laplace t5 IS` with $K = 24$ whitened bridges.],
) <tab:laplace_pdb>

= Future work on heavy-tailed targets

The shifted Cauchy suggests a direct test. Keep the transition kernels fixed and replace the fitted base with a Cauchy reference. More generally, a Student-$t$ base with $nu_0 = nu$ matches the target's polynomial tail decay. The lower bound above then ceases to imply infinite variance. Finite variance would still require a separate proof.

For separated modes, we could fit a radial map around each mode found in a pilot run and add a broad defensive component to the mixture density $q$ to cover regions the pilot missed. Starting from $q$, we would temper the residual $log pi - log q$ for target density $pi$. Parallel tempering could alternate deterministically between even and odd pairs of adjacent temperatures for Metropolis swaps @syed2022nonreversible.

Two properties can be checked analytically. A radial map $z -> m + a(norm(z)^2) z$ centred at $m$ is $C^2$ even at the centre if $a$ is $C^2$, by composition. To jump between modes, hold the latent coordinate $z$ fixed and propose a new chart. With a symmetric proposal, accepting by the Metropolis ratio of the conditional chart probabilities gives the same probability flux in both directions. This proves detailed balance for the chart jump. The JAX factorial experiment varied only the noise law and curl. It did not test these alternative bases or measure how often chart jumps or swaps move particles between modes.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
