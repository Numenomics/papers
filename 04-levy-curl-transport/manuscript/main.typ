#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges",
  subtitle: "And How Terminal Pareto khat Hid a 2-Nat Bias",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    We tested whether truncated $alpha_k$-stable subordination and a low-rank skew-symmetric curl drift improve finite-$K$ ($K = 24, N = 1024$) controlled diffusion bridges. Across a matched $2 times 2$ factorial cross over nine 10D targets (4 seeds each, 72 paired comparisons per factor), neither mechanism helped: truncated subordination won 24/72 paired comparisons (losing 0/4 on `student_t_far6_10d`, `twisted_banana_10d`, and `neals_funnel_10d`) and the curl drift won 36/72. We explain both negative results: (1) at $K = 24$ with subordinator caps $tau_max in [3.5, 6.0]$, the $Delta t_k^(2/alpha_k - 1)$ scaling shrinks median step variance to $0.27 times$--$0.45 times$ Brownian rather than taking heavy-tailed jumps; and (2) the skew-symmetric term $tilde(J)_k s_k$ satisfies $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$ and vanishes at leading order in mean log-weight. Meanwhile, our reliability audit exposes a sharper diagnostic failure: on `rosenbrock_10d`, partial resampling raises terminal ESS to $12.5%$ and keeps mean terminal Pareto $khat$ below the single-step IS cutoff, yet initial-ancestor survival drops to $6.7%$ and masks a $-2.153$ nat log-evidence bias. What actually drove accuracy gains was the adaptive Student-$t$ base, energy-spread annealing, and partial resampling package (plus Phase-1 Laplace preconditioning on `posteriordb`), while Harlequin `#98`, `#06`, and `#50` target the remaining genealogy and tail-variance failure modes.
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

= The Matched $2 times 2$ Result

Controlled diffusion bridges estimate normalizing constants $Z = integral_(RR^d) ptilde(x) dif x$ by transporting $N$ particles from a tractable base $p_0$ through geometric potentials $tilde(gamma)_k(x) = p_0(x)^(1 - beta_k) ptilde(x)^(beta_k)$ in $K$ discrete steps. At small $K$, fixed Gaussian bridges suffer severe weight collapse on heavy-tailed or curved targets.

To test whether heavy-tailed driving noise and non-reversible curl drifts fix this at $K = 24, N = 1024$, we built a two-phase bridge (Phase 1 planning with detached-rollout log-variance training @richter2020vargrad @nusken2021solving; Phase 2 frozen execution) and ran a matched $2 times 2$ factorial cross over nine 10D targets (five main analytical targets + four stress targets, 4 seeds each $= 72$ paired $|log Zhat|$ comparisons per factor):
- *Truncated $alpha_k$-stable subordination vs. Gaussian ($alpha_k equiv 2$):* wins *24/72 (33%)* overall—12/36 without curl (5/20 main, 7/16 stress) and 12/36 with curl (8/20 main, 4/16 stress). It loses *0/4* on `neals_funnel_10d` (no curl, $+0.755 plus.minus 0.217$), *0/4* on `student_t_far6_10d` (with curl, $+0.129$), and *0/4* on `twisted_banana_10d` (no curl, $+0.546$).
- *Skew-symmetric curl drift vs. no curl:* wins *36/72 (50%)* overall—17/36 under Gaussian noise (9/20 main, 8/16 stress) and 19/36 under subordination (11/20 main, 8/16 stress).

Unbiasedness of $Zhat_N$ still holds at any finite $K$ and even $N$ as an instance of extended-space AIS/SMC identities @neal2001annealed @delmoral2006sequential @chopin2020introduction (proved in `full_paper_v1.typ`), and a 64-replicate check at $N = 64$ on `blr` yields $overline(Zhat / Z) = 1.0570 plus.minus 0.0582$ ($z = 0.98$)—consistent with unbiasedness in an easy near-Gaussian regime, though without guaranteeing finite second moments.

= Why Both Mechanisms Failed to Help

== 1. The Implemented "Lévy" Kernel Shrinks Steps Instead of Jumping

We draw a positive $(alpha_k/2)$-stable subordinator $tau_k$ via Chambers-Mallows-Stuck @chambers1976method, cap it to $tau_k^"cap" = "clip"(tau_k, 10^(-4), tau_max)$ with $tau_max in [3.5, 6.0]$, and set the step innovation variance to:
$ sigma_k^2 := 2 (Delta t_k)^(2 / alpha_k) tau_k^"cap". $
At $K = 24$ ($Delta t_k = 1/24$), the factor $(Delta t_k)^(2/alpha_k - 1)$ equals $0.30$ at $alpha_k = 1.45$ and $0.51$ at $alpha_k = 1.65$. Because $tau_k^"cap"$ is bounded ($P(tau > tau_max) = 5.0%$--$14.7%$), the kernel takes *smaller* typical steps than Brownian motion:
- At $alpha = 1.45$: median $sigma_k^2$ is *$0.27 times$ Brownian* (mean $0.41 times$ at $tau_max = 3.5$, $0.50 times$ at $tau_max = 6.0$, max $1.05 times$--$1.80 times$).
- At $alpha = 1.65$: median $sigma_k^2$ is *$0.45 times$ Brownian* (mean $0.64 times$--$0.72 times$).

There are no heavy-tailed jumps. The $alpha_k < 2$ vs. $alpha_k = 2$ contrast is confounded with a step-size reduction, which also explains why `Adapt. Lévy (No Curl)` improves on `aniso_rot_gauss_10d` ($kappa = 400$: RMSE $0.057$ vs. $0.196$, $4/4$ paired wins, one-sided sign-test $p = 0.0625$) while combining it with curl (`Adaptive Lévy-Curl + WFR`, RMSE $0.212$) reverts to the control.

== 2. Curl Vanishes at Leading Order in Finite-$K$ Jarzynski Work

Our curl term $w_phi^"curl" (x, t_k; tilde(s)) = tilde(J)_k tilde(s)$ uses a low-rank skew-symmetric matrix $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$. For an untamed score $s_k = nabla log tilde(gamma)_k$, skew-symmetry forces both $nabla dot (tilde(J)_k s_k) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k) equiv 0$ and $(tilde(J)_k s_k)^top s_k equiv 0$, so:
$ nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0. $
In the small-$h$ expansion of $EE[log G_k | x_(k-1) = x, tau_k]$ (Appendix A of `full_paper_v1.typ`), the skew-symmetric drift contributes *zero* to the leading-order mean log-weight—only zero-mean fluctuations. Without a mechanism to reduce weight variance, curl offers no systematic gain over 4 seeds.

== 3. Clamping $nu_0 >= 2.2$ Breaks Finite Variance on Cauchy

On `cauchy_shifted_10d` ($nu = 1.0$), clamping the adaptive Student-$t$ base to $nu_0 in [2.2, 3.5]$ while bounding step scale and taming drift keeps the terminal marginal tail index at $nu_0 >= 2.2 >= 2 nu = 2.0$. Consequently $EE[W^2]$ diverges (consistent with observed $khat in [0.46, 0.71]$): the reported 4-seed finite-sample RMSE ($0.077$--$0.152$, where `t-Base Gauss (No Curl)` scores $0.077$ and dynamic $alpha_k < 2$ without curl doubles RMSE to $0.152$) estimates an infinite-variance quantity.

= Spotlight: How Terminal Pareto $khat$ Hid a $-2.15$ Nat Bias

Even where the adaptive package helped, our reliability audit uncovered a dangerous diagnostic trap (@fig:ess, @fig:frontier).

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal ESS (%) across five 10D targets ($K = 24, N = 1024$). Partial resampling raises terminal ESS (e.g., $0.18% -> 12.5%$ on Rosenbrock) even when genealogy collapse leaves $-2.15$ nats of bias.],
) <fig:ess>

#figure(
  image("../results/figures/fig3_reliability_frontier.svg", width: 96%),
  caption: [Terminal ESS vs. terminal Pareto $khat$ across all 160 main runs (8 variants $times$ 5 targets $times$ 4 seeds), colored by $|log Zhat_N|$. Red points left of $khat = 0.67$ show low terminal $khat$ and high terminal ESS coexisting with large evidence errors under frequent cloning.],
) <fig:frontier>

Partial tempered resampling ($lambda_k in [0, 0.75]$) clones high-weight particles and carries $(1 - lambda_k) log w$ down the selected ancestry. On `rosenbrock_10d` (`Adaptive Lévy-Curl + WFR`), active cloning averages $22.8$ of $24$ steps, mean minimum pre-clone ESS drops to $5.5%$, mean maximum pre-clone $khat$ reaches $0.88$, and *initial-ancestor survival collapses to $6.7%$*. Yet terminal resampling erases the visible weight skew: terminal ESS rises to $12.5%$ ($68 times$ the uncalibrated Gaussian bridge's $0.18%$), mean terminal $khat$ sits below the single-step IS cutoff ($0.668$ at $N = 1024$), and all 16 adaptive runs on Rosenbrock have negative $log Zhat$ errors with *$-2.153$ nats bias* ($-0.543$ nats on `neals_funnel_10d` at $8.5%$ ancestor survival). Unbiasedness $EE[Zhat] = Z$ holds only through rare large draws.

= What Actually Worked—and What Harlequin Fixes Next

Across @tab:ablation, @tab:stress, @tab:sota_pdb, and @tab:laplace_pdb, the real gains came from the *adaptive Student-$t$ base, energy-spread $beta_k$ grid, antithetic pairing, and partial resampling package* (cutting Rosenbrock $log Z$ RMSE from $5.213$ to $1.978$--$2.331$ and GMM RMSE from $0.553$ to $0.202$--$0.305$ in $0.28$--$0.69$ s post-JIT CPU time, excluding $6.7$--$10.7$ s XLA compilation), and from *Frozen Phase-1 Laplace preconditioning* on `posteriordb`:
- On `blr`, Laplace preconditioning cuts 4-seed RMSE from $256.5$ to $0.108$ nats, though $K = 0$ `Laplace t5 IS` reaches $0.015$ RMSE at $1/50$ the cost ($1{,}024$ vs. $51{,}200$ evals).
- On non-Gaussian `eight_schools_noncentered` ($log Z = -32.004$), `Laplace t5 IS` collapses ($0.857$ RMSE, ESS $0.8%$, $khat = 1.22$), whereas `Laplace + Lévy-Curl` reaches $0.474$ RMSE vs. $1.056$ for untuned RWMH BlackJAX SMC and $1.359$ for `Laplace + Adapt. Gauss` (where seed 1 drives $92.8%$ of squared error; on the other 3 seeds Gaussian scores $0.42$ vs. $0.54$).
- On `neals_funnel_10d`, adaptive bridges trail both RWMH BlackJAX SMC ($0.896$) and NUTS ($1.00$ 1-SWD). Note that external BlackJAX SMC used an untuned $0.5/sqrt(d)$ RWMH kernel at ~12,000 density evals, and no gradient-based SMC or neural transport baseline (CMCD, NETS, SCLD) was run at matched budget.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Eight-variant ablation and matched $2 times 2$ cross across five 10D targets ($K = 24, N = 1024$, 4 seeds, true $log Z = 0$).],
) <tab:ablation>

#figure(
  include "../results/tables/stress_suite.typ",
  caption: [Four-seed stress suite ($K = 24, N = 1024$ for bridges; $N = 512$ for weighted RWMH BlackJAX SMC).],
) <tab:stress>

#figure(
  include "../results/tables/sota_posteriordb.typ",
  caption: [Four-seed external comparison on 10D analytical targets and `posteriordb` models (unmatched budgets; see text).],
) <tab:sota_pdb>

#figure(
  include "../results/tables/laplace_posteriordb.typ",
  caption: [Frozen Phase-1 Laplace preconditioning on `posteriordb` ($N_"exec" = 1024$): $K = 0$ `Laplace t5 IS` vs. $K = 24$ whitened bridges.],
) <tab:laplace_pdb>

*How Harlequin addresses these failure modes:*
- *`#98` (Genealogy-aware & adaptive resampling diagnostics):* Tracks initial-ancestor survival and pre-clone step $khat$ alongside terminal ESS so cloning-masked bias cannot pass as healthy.
- *`#06` (Matched-budget gradient SMC & neural transport oracles):* Benchmarks bridges against compute-matched HMC-SMC and Laplace-IS controls rather than untuned RWMH SMC.
- *`#50` (Stein-audited & tail-consistent verification):* Audits tail-index consistency ($nu_0 < 2 nu$ when targeting heavy-tailed posteriors) and score-based discrepancy on finite-$K$ bridges.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
