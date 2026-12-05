#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Skew-Symmetric Curl Gauges",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Controlled diffusion samplers estimate expectations and normalizing constants $Z$ for unnormalized densities $ptilde(x) = exp(ell(x))$ by reweighting finite-time stochastic bridges. Gaussian Brownian bridges on fixed power-law schedules often suffer high path-weight variance on heavy-tailed targets, effective sample size (ESS) drops at phase transitions, and slow movement along curved ridges at small step counts. We introduce Adaptive Lévy-Curl Transport, a finite-time subordinated Feynman-Kac bridge calibrated in a frozen planning phase: (i) normal-scale Chambers-Mallows-Stuck $alpha_k$-stable subordination with a dynamic $alpha_k$ schedule, a $1.25 times$-inflated Student-$t$ base $(mu_0, L_0, nu_0)$, and subordinator cap $tau_max$; (ii) Fisher-Rao re-spacing of $beta_(1:K-1)$ to equalize empirical energy-difference spread; (iii) a whitened low-rank skew-symmetric curl-gauge field $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top$ that is exactly weighted-divergence-free for the untamed score ($kappa_"tame" = 0$) and preserves exact finite-$K$ reweighting under score taming; and (iv) antithetic Gaussian coupling $(epsilon, -epsilon)$ on shared subordinator draws paired with proportional partial Wasserstein-Fisher-Rao (WFR) birth-death cloning $lambda_k in [0, 0.75]$. Freezing the calibrated plan before execution yields exact discrete-time Girsanov-Jarzynski weights for the unclipped target at any finite $K$ and $EE[Zhat_N] = Z$ for every finite even $N$. Across five 10-dimensional benchmarks ($K = 24$, $N = 1024$, 4 seeds), a 5-variant ablation shows that Adaptive Lévy-Curl Transport achieves the lowest $log Z$ RMSE on four of five targets ($0.072$ on Student-$t$, $0.144$ on a $nu = 1.5$ Student-$t$ mixture, $0.305$ on a four-mode Gaussian mixture, and $3.359$ on Rosenbrock) and raises terminal ESS by $1.5 times$ to $109 times$ over an internal Gaussian bridge baseline at $approx 0.9$ to $1.0$ s post-JIT CPU wall time per seed. Key limitations remain: frequent cloning resets terminal weights so terminal Pareto $khat < 0.70$ does not preclude multi-step evidence bias (as seen on Rosenbrock and Neal's funnel, where one funnel seed reaches $khat = 0.90$), and isolating heavy-tailed subordination from full adaptation against an adaptive Gaussian control remains future work.
  ],
  keywords: (
    "Bayesian inference",
    "normalizing constants",
    "Lévy processes",
    "non-reversible diffusions",
    "Wasserstein-Fisher-Rao",
    "Sequential Monte Carlo",
  ),
  bib-path: "/04-levy-curl-transport/manuscript/references.bib",
)

#show table: set text(size: 8.2pt)
#show table: set par(justify: false)

= Introduction

Sampling from an unnormalized target density $ptilde(x) = exp(ell(x))$ on $RR^d$ and estimating its normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x$ are core problems in Bayesian computation. Annealed Importance Sampling (AIS) @neal2001annealed and Sequential Monte Carlo (SMC) samplers @delmoral2006sequential bridge a tractable reference distribution $p_0$ to $ptilde$ through a geometric sequence of intermediate potentials $tilde(gamma)_k (x) = p_0 (x)^(1 - beta_k) ptilde(x)^(beta_k)$. Neural transport samplers, including Path Integral Sampler (PIS) @zhang2022path, Denoising Diffusion Samplers (DDS) @vargas2023denoising, Controlled Monte Carlo Diffusions (CMCD) @vargas2024transport, Sequential Controlled Langevin Diffusions (SCLD) @chen2025sequential, Non-Equilibrium Transport Samplers (NETS) @albergo2025nets, Reverse Diffusion SMC (RDSMC) @wu2025reverse, and Diffusion Path Samplers via SMC @young2026diffusion, accelerate these bridges by learning time-dependent control drifts and reweighting paths with Jarzynski-Crooks or Girsanov importance weights @jarzynski1997nonequilibrium @crooks1999entropy.

At small step budgets $K$, controlled diffusion samplers still hit two failure modes:

1. *Heavy-tailed targets and tail-weight collapse.* Gaussian base measures and Brownian driving noise decay super-exponentially. When $ptilde$ has polynomial tails (such as a multivariate Student-$t$ posterior or heavy-tailed mixture), Gaussian bridges either miss the tails or produce extreme importance weights with Pareto tail index $khat > 0.7$ @vehtari2024pareto.
2. *Curved ridges and barrier crossings at coarse $K$.* Reversible gradient drifts oscillate across narrow curved valleys (such as Rosenbrock) and stall at energy barriers between modes. Standard full SMC resampling ($lambda = 1$) removes dead trajectories, but aggressive resampling early in a coarse bridge can extinguish minority modes.

*Relation to heavy-tailed diffusion work.* Two recent lines of work apply $alpha$-stable Lévy processes to diffusion and sampling, with different goals. First, Denoising Lévy Probabilistic Models (DLPM) @shariatian2025heavy and the Lévy-Itô Model (LIM) @yoon2023score use $alpha$-stable Lévy noise for data-driven generative diffusion, where target samples are given and no unnormalized energy $ell(x)$ or path-space importance weight is required. DLPM @shariatian2025heavy already uses the Gaussian normal-scale subordination representation of $alpha$-stable noise in discrete-time diffusion; we do not claim subordination itself as new. Second, Lévy Langevin Monte Carlo (LLMC) @behme2026levy samples heavy-tailed unnormalized targets via compound-Poisson jump-driven Langevin SDEs in the asymptotic ergodic MCMC ($T -> infinity$) regime, without finite-$K$ bridge weights or normalizing constant estimators.

*Contributions.* We bring heavy-tailed subordination into finite-time controlled transport for unnormalized densities and pair it with two additional exact operators in the Feynman-Kac bridge:

1. *Exact finite-$K$ discrete Girsanov-Jarzynski weights for dynamic-$alpha_k$ subordinated Lévy bridges.* Coupling the forward controlled transition kernel $M_k$ and backward reference kernel $B_(k-1)$ on the same Chambers-Mallows-Stuck @chambers1976method @weron1996chambers positive $(alpha_k/2)$-stable subordinator draw $tau_k$ keeps both conditional kernels Gaussian with identical covariance $sigma_k^2 C_k$. Their normalizing constants cancel identically, yielding exact importance weights for the unclipped target at any finite $K$ for any frozen schedule $alpha_(1:K) in (1, 2]^K$ and $beta_(0:K)$, regardless of step size, score taming, or subordinator truncation (Theorem 1).
2. *Adaptive base calibration, dynamic $alpha_k$ annealing, and Fisher-Rao $beta_k$ scheduling.* During the first half of Phase 1, we calibrate and freeze a $1.25 times$-inflated Student-$t$ base $(mu_0, L_0, nu_0)$ from tempered pilot weights, temper the subordinator cap $tau_max$, anneal $alpha_k$ from $alpha_1 = 1.45$ to $alpha_K = 2.0$ (exact Gaussian) on light-tailed targets or $alpha_K approx 1.65$ on heavy-tailed targets via a scale-invariant radial tail diagnostic, and re-space $beta_(1:K-1)$ to equalize an empirical proxy for the Fisher-Rao step length $Delta beta_k sqrt(Var_(gamma_k)(ell(x) - log p_0(x)))$ @gelman1998simulating @syed2022nonreversible.
3. *Low-rank skew-symmetric curl-gauge straightening, antithetic coupling, and proportional partial WFR cloning.* We add a whitened skew-symmetric curl field $w_phi^"curl" (x, t_k; tilde(s)) = tilde(J)_k tilde(s)$ ($tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, with $O(d r)$ low-rank contraction and $O(d^2)$ dense $L_k$ multiplication). In the untamed regime ($kappa_"tame" = 0$), this field satisfies exact weighted-divergence invariance $nabla dot (tilde(gamma)_k tilde(J)_k s_k) = 0$ and conditional-expectation Liouville cancellation (Theorem 2); under radial score taming ($kappa_"tame" > 0$), pointwise orthogonality $(tilde(J)_k tilde(s)_k)^top s_k = 0$ and exact finite-$K$ reweighting (Theorem 1) still hold. We pair this with antithetic Gaussian increments $(epsilon, -epsilon)$ on shared subordinator draws and a frozen proportional partial WFR cloning schedule $lambda_k in [0, 0.75]$ that preserves $EE[Zhat_N] = Z$ for every finite even $N$ (Theorem 3).
4. *Zero-BPTT off-policy training and 5-variant ablation study.* We train all drift and curl parameters in a strict two-phase planning-to-execution split using a detached log-variance and slot-wise displacement-smoothness objective @richter2020vargrad @nusken2021solving that never differentiates through target log-densities or scores, and evaluate five nested configurations across 100 benchmark runs alongside external BlackJAX SMC and NUTS reference runs.

= Related Work

@tab:competitors summarizes how Lévy-Curl Transport compares with six direct competitors across target access, driving noise, finite-$K$ weight exactness, non-reversible curl dynamics, and mass reallocation.

#figure(
  table(
    columns: 6,
    align: (left, left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Method*], [*Target*], [*Driving Noise*], [*Finite-$K$ Weights*], [*Curl Gauge*], [*Mass Transport*]),
    table.hline(stroke: 0.6pt),
    [CMCD @vargas2024transport], [Unnormalized $ptilde$], [Brownian SDE], [Path Girsanov], [None], [None],
    [NETS @albergo2025nets], [Unnormalized $ptilde$], [Brownian / Langevin], [Jarzynski], [None], [Optional SMC],
    [SCLD @chen2025sequential], [Unnormalized $ptilde$], [Brownian SDE], [SMC + Girsanov], [None], [Full SMC ($lambda=1$)],
    [SLIPS @grenioux2024stochastic], [Unnormalized $ptilde$], [Gaussian SL], [Approx. denoiser], [None], [None],
    [DLPM @shariatian2025heavy], [Data samples], [$alpha$-stable subord.], [N/A (generative)], [None], [None],
    [LLMC @behme2026levy], [Unnormalized $ptilde$], [Jump / compound-Poisson SDE], [Asymptotic MCMC], [None], [None],
    [*Lévy-Curl (Ours)*], [*Unnormalized $ptilde$*], [*Subordinated $alpha$-stable*], [*Exact finite-$K$ Girsanov*], [*Low-rank $tilde(J)_k tilde(s)_k$*], [*Unbiased partial WFR*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Comparison of Lévy-Curl Transport against direct controlled-diffusion, heavy-tailed diffusion, and jump-MCMC competitors.],
) <tab:competitors>

*Controlled bridges and stochastic localization.* CMCD @vargas2024transport, SCLD @chen2025sequential, and NETS @albergo2025nets connect optimal transport and stochastic control to Jarzynski-Crooks reweighting for unnormalized densities; SCLD in particular writes explicit ratios of discretized Gaussian transition kernels on the extended path space. SLIPS @grenioux2024stochastic applies iterative stochastic localization with MCMC-estimated denoisers. All four rely on Gaussian driving noise. RDSMC @wu2025reverse and Diffusion Path Samplers @young2026diffusion embed reverse diffusions inside SMC frameworks to correct discretization and score error, again under Gaussian noise and standard full resampling. Thermodynamic-length and Fisher-Rao annealing schedules for bridging potentials go back to path sampling @gelman1998simulating and non-reversible parallel tempering @syed2022nonreversible.

*Heavy-tailed diffusions and jump MCMC.* Normal-scale subordination of isotropic $alpha$-stable processes is classical @samorodnitsky1994stable @sato1999levy, with exact simulation given by Chambers, Mallows, and Stuck @chambers1976method and proved by Weron @weron1996chambers. LIM @yoon2023score and DLPM @shariatian2025heavy bring $alpha$-stable noise to generative modeling from data. LLMC @behme2026levy proves exponential ergodicity of jump-driven Langevin MCMC on heavy-tailed unnormalized targets, but does not construct finite-time bridges or partition-function estimators.

*Non-reversible diffusions and WFR birth-death.* Adding a divergence-free, measure-preserving skew-symmetric drift accelerates overdamped Langevin diffusions @hwang1993accelerating @hwang2005accelerating @lelievre2013optimal @ma2015complete and reduces asymptotic variance @reybellet2015irreversible @duncan2016variance. In dynamic optimal transport and stochastic interpolants @benamou2000computational @albergo2023stochastic, adding any field $u_t$ with $nabla dot (rho_t u_t) = 0$ leaves the marginal path $rho_t$ unchanged while altering particle trajectories. Wasserstein-Fisher-Rao (WFR) unbalanced optimal transport @chizat2018unbalanced @chizat2018interpolating and birth-death Langevin flows @lu2019accelerating @lu2023birth @rotskoff2019global @domingoenrich2023explicit achieve barrier-independent convergence in the mean-field limit $N -> infinity$. Our partial cloning operator is a finite-$N$ tempered SMC resampling step @liu1998sequential @delmoral2004feynman @chopin2020introduction inspired by this WFR reaction mechanism, preserving exact mass and finite-$N$ unbiasedness for $Zhat_N$.

= Mathematical Formulation

Let $ptilde(x) = exp(ell(x)) > 0$ be an unnormalized target density on $RR^d$ with finite unknown normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x < infinity$. We choose a normalized heavy-tailed multivariate Student-$t$ base distribution $p_0 (x) = t_(nu_0)(x | mu_0, L_0 L_0^top) > 0$ with degrees of freedom $nu_0 in [1.5, 4.0]$ (recovering a Gaussian base as $nu_0 -> infinity$). On a uniform time grid $t_k = k / K$ with step size $Delta t_k = t_k - t_(k-1) = 1 / K$ and a strictly increasing annealing schedule $0 = beta_0 < beta_1 < dots.c < beta_K = 1$, define the unnormalized geometric bridge potentials, normalized bridge densities $gamma_k (x) := tilde(gamma)_k (x) / Z_k$, and bridge scores:
$
  log tilde(gamma)_k (x) = (1 - beta_k) log p_0 (x) + beta_k ell(x),
  wide
  s_k (x) := nabla_x log tilde(gamma)_k (x).
$ <eq:bridge>

== Three-Operator Bridge Decomposition

At each discrete step $k in {1, dots, K}$, Lévy-Curl Transport acts through three distinct exact operators:

1. *Dynamic-$alpha_k$ subordinated jump-diffusion operator.* For a frozen per-step tail-index schedule $alpha_k in (1, 2]$, draw an independent positive $(alpha_k/2)$-stable subordinator $tau_k > 0$ per particle via the Chambers-Mallows-Stuck identity @chambers1976method @weron1996chambers with $U ~ Unif(0, pi)$, $E ~ op("Exp")(1)$, and $rho_k = alpha_k / 2$:
   $
     tau_k = frac(sin(rho_k U), (sin U)^(1/rho_k)) (frac(sin((1 - rho_k) U), E))^((1 - rho_k)/rho_k),
     wide
     sigma_k^2 := 2 (Delta t_k)^(2/alpha_k) tau_k^"cap",
   $ <eq:cms>
   where $tau_k^"cap" = clip(tau_k, tau_min, tau_max)$ bounds extreme float64 draws ($tau_min = 10^(-4)$) without breaking exactness. Marginalizing an uncapped $tau_k$ over $Normal(0, sigma_k^2 C_k)$ yields an exact elliptical $alpha_k$-stable Lévy increment with characteristic function $exp(-Delta t_k norm(C_k^(1/2) omega)_2^(alpha_k))$ @samorodnitsky1994stable @sato1999levy, and recovers exact Brownian motion ($tau_k equiv 1$, $sigma_k^2 = 2 Delta t_k$) whenever $alpha_k = 2$ (in implementation, the exact Gaussian branch $tau_k equiv 1$ triggers whenever $alpha_k >= 1.999$). Because $tau_k^"cap" <= tau_max$ is bounded in every experiment, the realized transition kernel is a bounded Gaussian scale mixture with finite exponential moments rather than an uncapped stable law; its role is to widen finite-step exploration across scales while keeping discrete weights tractable.

   Here $C_k = L_k L_k^top succ 0$ is an anisotropic covariance control matrix adapted during Phase 1 from Huber-damped weighted bridge covariances. Specifically, at each planning step we compute the weighted mean $hat(mu)_k$, damp radial deviations $d_i = norm(x_i - hat(mu)_k)_2$ by $min(1, 12 / max(d_i, 10^(-6)))$, form the ridge-regularized weighted covariance $hat(Sigma)_k + 10^(-2) I_d$, clamp its eigenvalues $Lambda_k$ to $[10^(-2), 12]$, raise them to an early eigen-boost exponent $zeta_k$ ($zeta_k > 1$ early, relaxing to $1$ at $k = K$), take the Cholesky factor $L_k$, and update $(mu_k, L_k)$ by an exponential moving average (rate $0.5$). Applying dense $L_k$ costs $O(d^2)$ per particle and the Phase-1 eigendecomposition and Cholesky factorization cost $O(K d^3)$, which is fast in moderate dimensions ($d <= 50$) but would require diagonal or low-rank covariance factors for $d >= 100$.

2. *Antisymmetric curl-gauge transport operator.* To prevent score overflow during large $tau_k$ jumps or near steep ridges, we softly tame the whitened score:
   $
     tilde(s)_k (x; sigma_k^2) := psi_k (x; sigma_k^2) s_k (x),
     wide
     psi_k (x; sigma_k^2) := frac(1, 1 + kappa_"tame" (eta_k + Delta t_k) norm(L_k^top s_k (x))_2),
     wide
     eta_k := frac(1, 2) sigma_k^2.
   $ <eq:tame>
   We parameterize the controlled velocity as $v_phi (x, t_k; tilde(s)) = v_phi^"mlp" (x, t_k; tilde(s)) + w_phi^"curl" (x, t_k; tilde(s))$, where $v_phi^"mlp"$ is a lightweight unconstrained whitened neural drift (one hidden layer of 24 `tanh` units on whitened coordinates clipped to $[-20, 20]$) plus a scalar score multiplier $tanh(alpha_s) C_k tilde(s)$, and $w_phi^"curl"$ is a whitened low-rank skew-symmetric curl gauge ($U_k, V_k in RR^(d times r)$, $r <= 8$, parameterized via $0.5 tanh(dot)$ with $O(d r)$ low-rank contraction and $O(d^2)$ dense $L_k$ multiplication):
   $
     w_phi^"curl" (x, t_k; tilde(s)) := tilde(J)_k tilde(s),
     wide
     tilde(J)_k := L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top.
   $ <eq:curl>

3. *Feynman-Kac partial WFR reaction operator.* Given a frozen intensity schedule $lambda_k in [0, 1]$ (with $lambda_K = 0$), whenever $lambda_k > 0$ we form tempered cloning probabilities $bar(a)_i prop exp(lambda_k log w_k^((i)))$, draw systematic ancestor indices $I_1, dots, I_N$ satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$, accumulate the block evidence increment, and carry the untempered residual log-weight:
   $
     Delta log Zhat_k = logsumexp(lambda_k log w_k) - log N,
     wide
     x_k^((m)) <- x_k^((I_m)),
     wide
     log w_k^((m)) <- (1 - lambda_k) log w_k^((I_m)).
   $ <eq:wfr>

== Exact Discrete Girsanov-Jarzynski Weights

Conditioned on the realized subordinator $tau_k$, pair the forward controlled transition kernel $M_k$ and backward reference kernel $B_(k-1)$ with identical covariance $sigma_k^2 C_k$:
$
  M_k (x_k | x_(k-1), tau_k) &= Normal(x_k | x_(k-1) + Delta mu_k^+ (x_(k-1), tau_k), sigma_k^2 C_k), \
  B_(k-1) (x_(k-1) | x_k, tau_k) &= Normal(x_(k-1) | x_k + Delta mu_k^- (x_k, tau_k), sigma_k^2 C_k),
$ <eq:kernels>
using matched forward and backward displacements evaluated with the departure score $tilde(s)_(k-1) (x_(k-1); sigma_k^2)$ forward and arrival score $tilde(s)_k (x_k; sigma_k^2)$ backward:
$
  Delta mu_k^+ (x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_(k-1) (x; sigma_k^2) + Delta t_k v_phi (x, t_k; tilde(s)_(k-1) (x; sigma_k^2)), \
  Delta mu_k^- (x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_k (x; sigma_k^2) - Delta t_k v_phi (x, t_k; tilde(s)_k (x; sigma_k^2)).
$ <eq:displacements>
Because $M_k$ and $B_(k-1)$ share the exact same covariance $sigma_k^2 C_k$, their Gaussian normalizing constants $(2 pi sigma_k^2)^(-d/2) |det L_k|^(-1)$ cancel identically in the Radon-Nikodym ratio, giving the discrete Girsanov-Jarzynski incremental log-weight:
$
  log G_k (x_(k-1), x_k, tau_k) = log tilde(gamma)_k (x_k) - log tilde(gamma)_(k-1) (x_(k-1)) + frac(1, 2 sigma_k^2) (norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2),
$ <eq:logg>
where $r_k^+ = x_k - x_(k-1) - Delta mu_k^+ (x_(k-1), tau_k)$ and $r_k^- = x_(k-1) - x_k - Delta mu_k^- (x_k, tau_k)$. Note that $L_k^(-1) r_k^+ = sigma_k epsilon_k$ is already known from the forward Gaussian draw $epsilon_k ~ Normal(0, I_d)$.

== Adaptive Base Calibration, Tail-Safe Tempering, and Proportional WFR

An isotropic base $(0, c I_d)$, constant tail index $alpha = 1.75$, fixed power-law schedule $beta_k = (k/K)^(1.5)$, and binary cloning step each add avoidable path-weight variance. We adapt all four during Phase 1 with no extra target evaluations and freeze the result in the transport plan $Pi$.

*Adaptive base calibration and subordinator tempering.* From the terminal pilot cloud $(x_K^((i)), log w_K^((i)))$, we temper the log-weights by $T_"cal" = max(1, op("std")(log w_K) / 2)$ so early pilot collapse cannot shrink $p_0$ onto a single mode. We then compute the Huber-damped weighted mean and covariance $(hat(mu), hat(Sigma))$, inflate the scale by $1.25 times$ (clamping eigenvalues to $[0.25, 36.0]$), and update $(mu_0, L_0)$ by exponential moving average during the first half of Phase 1. Using the pilot radial tail diagnostic $h in [0, 1]$ below, we set the Student-$t$ base degrees of freedom to $nu_0 = 3.5 - 1.3 h in [2.2, 3.5]$ (keeping finite base variance, though note that $nu_0 >= 2.2$ has lighter asymptotic radial tails than a $nu = 1.5$ target regardless of scale inflation) and temper the subordinator cap to $tau_max = 6.0 - 2.5 h in [3.5, 6.0]$ so outlier jumps do not inflate terminal weight variance on heavy-tailed mixtures.

*Dynamic $alpha_k$ Lévy-to-Gaussian annealing.* From the terminal pilot particles $(x_K^((i)), w_K^((i)))$ and adapted metric $(mu_K, L_K)$, we compute whitened radii $r_i = norm(L_K^(-1)(x_K^((i)) - mu_K))_2$ and their weighted 95th-to-50th percentile ratio $q_(0.95)(r) / q_(0.50)(r)$. Normalizing by the Wilson-Hilferty $d$-dimensional Gaussian reference ratio $rho_"gauss"(d) = ((1 - frac(2, 9 d) + z_(0.95) sqrt(frac(2, 9 d))) / (1 - frac(2, 9 d)))^(3/2)$ gives a scale- and dimension-invariant tail excess diagnostic:
$
  r_"tail" := frac(q_(0.95)(r) / q_(0.50)(r), rho_"gauss"(d)),
  wide
  alpha_"end" := (1 - h) alpha_"light" + h alpha_"heavy",
  wide
  h := clip(frac(r_"tail" - 1.25, 0.60), 0, 1),
$ <eq:alpha_diag>
with $alpha_"light" = 2.0$ (exact Gaussian) and $alpha_"heavy" = 1.65$ (heavy-tail preserving). A smooth cosine ramp moves $alpha_k$ from $alpha_1 = 1.45$ to $alpha_"end"$, reaching $alpha_"end"$ at $85%$ of the bridge ($u_k = clip(frac(k-1, 0.85(K-1)), 0, 1)$):
$
  alpha_k = alpha_1 + (alpha_"end" - alpha_1) dot frac(1 - cos(pi u_k), 2).
$ <eq:alpha_sched>
On light-tailed targets (GMM and Rosenbrock), $r_"tail" <= 1.25$ drives $alpha_"end"$ toward $2.0$ (triggering exact Brownian motion $tau_k equiv 1$ whenever $alpha_k >= 1.999$). On heavy-tailed targets (Student-$t$ and Student-$t$ mixtures), $r_"tail" >= 1.85$ holds $alpha_"end" approx 1.65$ to maintain wider jump scales.

*Adaptive Fisher-Rao / thermodynamic-length $beta_k$ schedule.* Along the normalized geometric bridge $gamma_beta (x) = tilde(gamma)_beta (x) / Z_beta$, the Fisher information with respect to $beta$ equals the local variance of the energy difference $Delta E(x) := ell(x) - log p_0(x)$ @gelman1998simulating @syed2022nonreversible:
$
  I(beta) = EE_(gamma_beta)[ (partial_beta log gamma_beta(x))^2 ] = Var_(gamma_beta)(Delta E(x)) =: V(beta).
$ <eq:fisher_rao>
Under a local quadratic KL approximation on a finite grid, minimizing $sum_(k=1)^K (Delta beta_k)^2 V(bar(beta)_k)$ via Cauchy-Schwarz equalizes the thermodynamic step length $Delta beta_k sqrt(V(bar(beta)_k)) approx "const"$. Because $(ell(x_k), log p_0(x_k))$ are already evaluated at every pilot step, we form a robust empirical proxy $hat(s)_k$ for $sqrt(V(beta_k))$ from weighted, 10th to 90th percentile Winsorized energy differences (clamped to $[0.4, 2.5] times op("median")(hat(s))$ and excluding raw $beta = 0$ prior outliers). We integrate the piecewise-linear length $Theta_k = Theta_(k-1) + frac(1, 2)(hat(s)_(k-1) + hat(s)_k)(beta_k - beta_(k-1))$, invert $Theta(beta)$ on the uniform grid $u_k = (k/K) Theta_K$, and apply exponential moving average smoothing with minimum step floor $Delta beta_k >= 0.35 / K$.

*Antithetic noise coupling and step-wise proportional WFR intensity.* For any even particle count $N = 2 M$, we pair adjacent particles $(2m - 1, 2m)$ on a shared subordinator draw $tau_k^((2m-1)) = tau_k^((2m)) = tilde(tau)_k^((m))$ and antithetic Gaussian increments $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$, pairing initial base draws $(g_0^((m)), -g_0^((m)))$ on shared $chi^2$ draws in the same way. Because systematic resampling places cloned siblings in adjacent slots, antithetic pairing drives cloned copies in opposite directions while preserving the exact marginal kernel $p_k (tau_k) M_k (x_k | x_(k-1), tau_k)$ for every particle. We set the frozen WFR intensity proportionally to the pilot ESS deficit by first defining the raw intensity $tilde(lambda)_k$ and then thresholding:
$
  tilde(lambda)_k := lambda_max (clip(frac(rho_"ESS" - "ess"_k, rho_"ESS"), 0, 1))^(0.75),
  wide
  lambda_k = tilde(lambda)_k ind[tilde(lambda)_k >= 0.05],
  wide
  lambda_K = 0,
$ <eq:prop_wfr>
with $rho_"ESS" = 0.65$ and $lambda_max = 0.75$. This applies mild cloning when ESS dips moderately and stronger cloning when ESS drops sharply. We freeze the base $(mu_0, L_0, nu_0, tau_max)$ and schedules $(beta_(0:K), alpha_(1:K))$ at the midpoint of Phase 1 so the neural drift, curl gauge, anisotropic covariance controls, and proportional WFR schedule converge on the exact execution grid.

= Theoretical Guarantees

We now establish the three theoretical properties of Lévy-Curl Transport.

#theorem(title: "Zero Finite-K Discretization Bias")[
  Let $ptilde(x) = exp(ell(x)) > 0$ be an unclipped unnormalized target density with finite $Z = integral_(RR^d) ptilde(x) thin dif x < infinity$, and let $p_0 (x) > 0$ be a normalized base density. Fix any finite step count $K >= 1$, any annealing schedule $0 = beta_0 < dots.c < beta_K = 1$, any per-step tail-index schedule $alpha_(1:K) in (1, 2]^K$ frozen prior to execution, any positive-definite controls $C_k = L_k L_k^top$, any per-step subordinator laws $p_k (tau_k)$ on $(0, infinity)$ (including capped CMS laws and the Dirac point mass $delta_1$ when $alpha_k = 2$), any taming parameter $kappa_"tame" >= 0$, and any measurable drift and curl fields $(v_phi^"mlp", tilde(J)_k)$. Let $(x_0, x_(1:K), tau_(1:K))$ be drawn from the forward path measure $PP_F (x_(0:K), tau_(1:K)) = p_0 (x_0) product_(k=1)^K p_k (tau_k) M_k (x_k | x_(k-1), tau_k)$. Then for every test function $f in L^1(ptilde)$ (i.e., $integral_(RR^d) |f(x)| ptilde(x) thin dif x < infinity$),
  $
    EE_(PP_F)[ f(x_K) product_(k=1)^K G_k (x_(k-1), x_k, tau_k) ] = integral_(RR^d) f(x) ptilde(x) thin dif x.
  $
  In particular, choosing $f equiv 1$ gives $EE_(PP_F)[product_(k=1)^K G_k] = Z$ identically at any finite $K$.
]

#proof[
  By definition of $G_k$ in @eq:logg and the Gaussian densities in @eq:kernels,
  $
    G_k (x_(k-1), x_k, tau_k) = frac(tilde(gamma)_k (x_k) B_(k-1) (x_(k-1) | x_k, tau_k), tilde(gamma)_(k-1) (x_(k-1)) M_k (x_k | x_(k-1), tau_k)).
  $
  Since $p_0 (x) > 0$ and $ptilde(x) > 0$ everywhere, $tilde(gamma)_k (x) > 0$ and no division by zero occurs. Multiplying across $k = 1, dots, K$, the intermediate potentials $tilde(gamma)_1, dots, tilde(gamma)_(K-1)$ telescope, while $tilde(gamma)_0 (x_0) = p_0 (x_0)$ cancels the initial density and $tilde(gamma)_K (x_K) = ptilde(x_K)$:
  $
    PP_F (x_(0:K), tau_(1:K)) product_(k=1)^K G_k (x_(k-1), x_k, tau_k)
    = ptilde(x_K) product_(k=1)^K p_k (tau_k) B_(k-1) (x_(k-1) | x_k, tau_k).
  $
  For every $k$ and every $(x_k, tau_k)$, $B_(k-1) (dot | x_k, tau_k)$ is a normalized Gaussian density on $RR^d$ (with covariance $sigma_k^2 C_k$ determined by the frozen $alpha_k$ and realized $tau_k$), so $integral_(RR^d) B_(k-1) (x_(k-1) | x_k, tau_k) thin dif x_(k-1) = 1$, and $integral_0^infinity p_k (tau_k) thin dif tau_k = 1$. Applying Tonelli's theorem to $|f(x_K)|$ confirms integrability because $f in L^1(ptilde)$, and integrating sequentially over $(x_0, tau_1), (x_1, tau_2), dots, (x_(K-1), tau_K)$ by Fubini's theorem yields $integral_(RR^d) f(x_K) ptilde(x_K) thin dif x_K$.
]

Theorem 1 establishes that for the unclipped target $ptilde$, neither dynamic $alpha_k$ annealing (including exact transitions to $alpha_k = 2$), nor Fisher-Rao $beta_k$ re-spacing, nor subordinator capping $tau_k^"cap"$, nor score taming $kappa_"tame"$, nor approximation error in the learned velocity fields biases unnormalized expectations or $Z$, provided all schedules and parameters are frozen prior to Phase 2. Self-normalized posterior expectations $sum_(i=1)^N bar(w)_i f(x_K^((i)))$ remain consistent as $N -> infinity$ rather than finite-$N$ unbiased. For float64 overflow protection in implementation, target log-densities $ell(x)$ are clipped to $[-10^6, 10^6]$ (with non-finite values mapped to $-10^6$) and gradients to $[-10^4, 10^4]$; exactness holds for the unclipped density on the domain where evaluations remain within these bounds, whereas extreme jumps hitting the $-10^6$ floor would deviate from the unclipped tail.

#theorem(title: "Conditional-Expectation Liouville Cancellation and Untamed Curl-Gauge Invariance")[
  Let $log tilde(gamma)_t (x)$ be three times continuously differentiable in $x$ and once in $t$ with bounded derivatives, and consider a small step $Delta t_k -> 0$ with $alpha_k in (1, 2]$ and $sigma_k^2 = 2 (Delta t_k)^(2/alpha_k) tau_k$ conditioned on a fixed subordinator draw $tau_k > 0$. In the untamed regime ($kappa_"tame" = 0$) with smooth control velocity $v_t = v_phi^"mlp" + w_phi^"curl"$:
  1. *Pathwise score cancellation and conditional-expectation Liouville identity.* The leading score-displacement terms $plus.minus frac(1, 2) Delta x^top (s_(k-1) (x_(k-1)) + s_k (x_k))$ cancel identically in $log G_k$ for every draw of $tau_k$. Pathwise, writing $Delta x = sigma_k L_k epsilon_k + Delta mu_k^+$ with $epsilon_k ~ Normal(0, I_d)$, the incremental log-weight retains a zero-mean $O_p (Delta t_k)$ martingale fluctuation and an $alpha_k$-dependent remainder:
     $
       log G_k = Delta t_k (partial_t log tilde(gamma)_t + nabla dot v_t + v_t^top nabla log tilde(gamma)_t)
       + Delta t_k (epsilon_k^top L_k^(-1) (nabla v_t) L_k epsilon_k - nabla dot v_t)
       + O_p (Delta t_k^(2 - 1/alpha_k)).
     $
     Taking the conditional expectation over $epsilon_k$ eliminates the zero-mean fluctuation and odd powers of $epsilon_k$, giving the Fokker-Planck Liouville residual for fixed $tau_k > 0$:
     $
       EE[log G_k | x_(k-1), tau_k] = Delta t_k (partial_t log tilde(gamma)_t + nabla dot v_t + v_t^top nabla log tilde(gamma)_t) + O(Delta t_k^(3 - 2/alpha_k)),
     $
     where $3 - 2/alpha_k in (1, 2]$ for $alpha_k in (1, 2]$ (recovering $O(Delta t_k^2)$ at $alpha_k = 2$).
  2. *Exact weighted-divergence invariance of the untamed curl gauge.* For the whitened low-rank skew-symmetric curl field $w_k^"curl" (x) = tilde(J)_k s_k (x)$ acting on the untamed score $s_k = nabla log tilde(gamma)_k$ with $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, both
     $
       nabla dot (tilde(J)_k s_k (x)) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k (x)) equiv 0
       quad "and" quad
       (tilde(J)_k s_k (x))^top s_k (x) equiv 0
     $
     hold identically for all $x in RR^d$, so $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$.
]

#proof[
  Write $Delta x = x_k - x_(k-1)$, $A_k = C_k^(-1)$, and $Delta mu_k^plus.minus = frac(1, 2) sigma_k^2 C_k s^plus.minus plus.minus Delta t_k v^plus.minus$ where $s^+ = s_(k-1) (x_(k-1))$, $s^- = s_k (x_k)$, $v^+ = v_phi (x_(k-1), t_k; s^+)$, and $v^- = v_phi (x_k, t_k; s^-)$. Expanding the quadratic form difference in @eq:logg gives
  $
    frac(norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2, 2 sigma_k^2)
    = -frac(Delta x^top A_k (Delta mu_k^+ + Delta mu_k^-), sigma_k^2)
    + frac(norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2, 2 sigma_k^2).
  $
  Since $Delta mu_k^+ + Delta mu_k^- = frac(1, 2) sigma_k^2 C_k (s^+ + s^-) + Delta t_k (v^+ - v^-)$, the first term equals
  $
    -frac(1, 2) Delta x^top (s^+ + s^-) + frac(Delta t_k, sigma_k^2) Delta x^top A_k (v^- - v^+).
  $
  By trapezoidal Taylor expansion of $log tilde(gamma)_k (x_k) - log tilde(gamma)_(k-1) (x_(k-1))$, the spatial increment is $+frac(1, 2) Delta x^top (s^+ + s^-) + Delta t_k partial_t log tilde(gamma)_t + O_p (norm(Delta x)^3 + Delta t_k norm(Delta x) + Delta t_k^2)$, so the $plus.minus frac(1, 2) Delta x^top (s^+ + s^-)$ terms cancel identically pathwise for every realization of $tau_k$.

  Next, expand $v^- - v^+ = (nabla v_t) Delta x + frac(1, 2) nabla^2 v_t [Delta x, Delta x] + O(norm(Delta x)^3 + Delta beta_k)$, where the $O(Delta beta_k) = O(Delta t_k)$ shift accounts for evaluating $s_(k-1)$ forward vs. $s_k$ backward. Substituting $Delta x = sigma_k L_k epsilon_k + Delta mu_k^+$ with $sigma_k = O(Delta t_k^(1/alpha_k))$ yields
  $
    frac(Delta t_k, sigma_k^2) Delta x^top A_k (nabla v_t) Delta x
    = Delta t_k (nabla dot v_t) + Delta t_k (epsilon_k^top L_k^(-1) (nabla v_t) L_k epsilon_k - nabla dot v_t) + O_p (Delta t_k^(2 - 1/alpha_k)),
  $
  where the middle term is zero-mean $O_p (Delta t_k)$ because $EE[epsilon_k epsilon_k^top] = I_d$ and $tr(L_k^(-1) (nabla v_t) L_k) = nabla dot v_t$. Expanding the second quadratic ratio gives three pieces:
  $
    frac(norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2, 2 sigma_k^2)
    = frac(sigma_k^2, 8)(norm(L_k^top s^+)_2^2 - norm(L_k^top s^-)_2^2)
    + frac(Delta t_k, 2)((s^+)^top v^+ + (s^-)^top v^-)
    + frac(Delta t_k^2, 2 sigma_k^2)(norm(L_k^(-1) v^+)_2^2 - norm(L_k^(-1) v^-)_2^2).
  $
  The middle piece contributes $+Delta t_k v_t^top s_t + O_p (Delta t_k^(1 + 1/alpha_k))$, while the last piece is $O_p (Delta t_k^2 norm(Delta x) / sigma_k^2) = O_p (Delta t_k^(2 - 1/alpha_k))$ (which is strictly larger than $O_p (Delta t_k^(3/2))$ whenever $alpha_k < 2$). Taking $EE[dot | x_(k-1), tau_k]$ at fixed $tau_k > 0$ zeros the quadratic martingale fluctuation and all odd powers of $epsilon_k$, leaving remainders of order $O(Delta t_k^2 + Delta t_k^(1 + 2/alpha_k) + Delta t_k^(3 - 2/alpha_k)) = O(Delta t_k^(3 - 2/alpha_k))$. Note that this asymptotic holds for fixed $tau_k > 0$ and is not uniform over an uncapped stable law (for which $EE[tau_k] = infinity$ when $alpha_k < 2$).

  For part (2), skew-symmetry holds directly:
  $
    tilde(J)_k^top = (L_k (U_k V_k^top - V_k U_k^top) L_k^top)^top = L_k (V_k U_k^top - U_k V_k^top) L_k^top = -tilde(J)_k.
  $
  Because $tilde(J)_k$ is constant in $x$ at step $k$, its divergence acting on the untamed score $s_k = nabla log tilde(gamma)_k$ is $nabla dot (tilde(J)_k s_k) = tr(tilde(J)_k H_k)$ where $H_k = nabla^2 log tilde(gamma)_k$ is symmetric. The Frobenius inner product of a skew-symmetric matrix and a symmetric matrix is identically zero, so $tr(tilde(J)_k H_k) equiv 0$. Likewise, $s_k^top tilde(J)_k s_k = -s_k^top tilde(J)_k s_k$, hence $(tilde(J)_k s_k)^top s_k equiv 0$ and $nabla dot (tilde(gamma)_k tilde(J)_k s_k) = tilde(gamma)_k (nabla dot (tilde(J)_k s_k) + (tilde(J)_k s_k)^top s_k) equiv 0$.
]

#remark(title: "Effect of Score Taming on Curl Divergence")[
  In the implemented algorithm, radial score taming $tilde(s)_k (x) = psi_k (x) s_k (x)$ with $kappa_"tame" = 0.35$ preserves exact pointwise orthogonality $(tilde(J)_k tilde(s)_k)^top s_k = psi_k s_k^top tilde(J)_k s_k equiv 0$, but breaks exact divergence-freeness in steep tails because $nabla dot (tilde(J)_k tilde(s)_k) = (nabla psi_k)^top (tilde(J)_k s_k) != 0$ (and coordinatewise gradient clipping adds a boundary discrepancy). This does not introduce discretization bias: Theorem 1 guarantees exact finite-$K$ reweighting for arbitrary tamed or clipped drifts.
]

#theorem(title: "Finite-N Unbiasedness of Zhat_N Under Partial WFR Cloning and Antithetic Coupling")[
  Let $lambda_1, dots, lambda_K in [0, 1]$ be a cloning schedule with $lambda_K = 0$ such that each $lambda_k$ is measurable with respect to the pre-cloning filtration $cal(F)_k$ (which includes any fixed schedule frozen prior to execution). Suppose initial particles $x_0^((1:N))$ have exact marginal law $p_0$, and at each step $k$, transitions $(x_k^((i)), tau_k^((i)))$ conditional on the post-cloning filtration $cal(F)_(k-1)^+$ have exact marginal law $p_k (tau_k) M_k (x_k | x_(k-1)^((i)), tau_k)$ (allowing arbitrary inter-particle coupling within each step, including antithetic pairs $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$ on shared $tau_k$). At each step $k$ where $lambda_k > 0$, apply the partial WFR cloning map @eq:wfr using any unbiased resampling scheme satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$ (including systematic resampling). Let
  $
    Zhat_N := exp(sum_(k=1)^K Delta log Zhat_k) dot frac(1, N) sum_(m=1)^N w_K^((m))
  $
  be the resulting normalizing constant estimator. Then for every finite particle count $N >= 1$ (even $N$ under antithetic coupling),
  $
    EE[Zhat_N] = Z.
  $
]

#proof[
  Define the $cal(F)_(k-1)^+$-measurable evidence prefix $Z_(k-1)^+ := exp(sum_(j=1)^(k-1) Delta log Zhat_j)$ with $Z_0^+ := 1$. Condition on the pre-cloning state $(x_k^((1:N)), w_k^((1:N)))$ at any step $k$ with $lambda_k > 0$, and let $f >= 0$ be any nonnegative measurable function. Because $lambda_k$ is $cal(F)_k$-measurable, $e^(Delta log Zhat_k) = frac(1, N) sum_(j=1)^N (w_k^((j)))^(lambda_k)$, and $bar(a)_i = (w_k^((i)))^(lambda_k) / sum_(j=1)^N (w_k^((j)))^(lambda_k)$, taking the conditional expectation over the systematic offspring indices $I_1, dots, I_N$ gives
  $
    EE[ Z_k^+ dot frac(1, N) sum_(m=1)^N (w_k^((I_m)))^(1 - lambda_k) f(x_k^((I_m))) | cal(F)_k ]
    &= Z_(k-1)^+ dot frac(1, N) sum_(i=1)^N underbrace(EE[op("count")(i) | cal(F)_k], N bar(a)_i) e^(Delta log Zhat_k) (w_k^((i)))^(1 - lambda_k) f(x_k^((i))) \
    &= Z_(k-1)^+ dot frac(1, N) sum_(i=1)^N w_k^((i)) f(x_k^((i))).
  $
  Next, for any step $k$ and any nonnegative measurable $f_k >= 0$, factoring out the $cal(F)_(k-1)^+$-measurable prefix $Z_(k-1)^+$ and applying linearity of expectation term-by-term (without requiring independence across particles $m = 1, dots, N$) gives
  $
    EE[ Z_(k-1)^+ dot frac(1, N) sum_(m=1)^N w_k^((m)) f_k (x_k^((m))) | cal(F)_(k-1)^+ ]
    = Z_(k-1)^+ dot frac(1, N) sum_(m=1)^N w_(k-1)^(+(m)) EE[ G_k (x_(k-1)^(+(m)), x_k^((m)), tau_k^((m))) f_k (x_k^((m))) | x_(k-1)^(+(m)) ].
  $
  Because $-epsilon_k^((m)) attach(=, t: d) epsilon_k^((m))$ independently of $(tau_k^((m)), cal(F)_(k-1)^+)$, every particle $m$ obeys the exact marginal transition kernel $p_k (tau_k) M_k (x_k | x_(k-1)^(+(m)), tau_k)$, and $f_(k-1)(x) := EE[G_k (x, x_k, tau_k) f_k (x_k) | x] >= 0$ is nonnegative measurable by Tonelli's theorem. Starting from $f_K equiv 1$ at $k = K$ (where $lambda_K = 0$) and proceeding backwards to $k = 0$ via the tower property of conditional expectation together with Theorem 1 yields $EE[Zhat_N] = Z$ for every finite $N$.
]

#remark(title: "Jensen Bias of Log-Evidence and Two-Phase Freezing")[
  Theorem 3 guarantees strict finite-$N$ unbiasedness for $Zhat_N$ (and unnormalized expectations), not for $log Zhat_N$: by Jensen's inequality, $EE[log Zhat_N] <= log Z$, with a downward bias whose magnitude depends on weight variance and inter-particle dependence. Notice also that the tower-property proof of Theorem 3 holds for any $cal(F)_k$-measurable cloning intensity $lambda_k$ (including an ESS-triggered rule computed from the current cloud before generating offspring). Freezing the entire transport plan $Pi$ (base, schedules $beta_(0:K), alpha_(1:K), lambda_(1:K)$, covariance controls, and neural parameters) during Phase 1 on planning randomness $omega_"plan"$ and executing without adaptation on independent randomness $omega_"exec" perp omega_"plan"$ prevents adaptive bias from updating future transition kernels and control parameters.
]

= Algorithm and Zero-BPTT Off-Policy Training

We split inference into two strictly separated phases: Phase 1 (planning, consuming only the planning PRNG key $omega_"plan"$) and Phase 2 (execution, consuming only an independent execution key $omega_"exec" perp omega_"plan"$).

During Phase 1, we optimize the control parameters $phi = (W_1, b_1, W_2, b_2, alpha_s, U_(1:K), V_(1:K))$ using zero target samples and zero backpropagation through time (BPTT). Given a pilot rollout trace $(x_(0:K), s_(0:K), log tilde(gamma)_(0:K), tau_(1:K))$ with stop-gradient detachment, we minimize a detached log-variance divergence @richter2020vargrad @nusken2021solving plus a slot-wise whitened displacement-smoothness penalty and $L_2$ weight decay:
$
  cal(L)(phi) = cal(L)_"LV" (phi) + lambda_"curv" EE_("sg"(M_phi))[ frac(1, K - 1) sum_(k=1)^(K-1) norm(L_(k+1)^(-1) Delta mu_(k+1)^+ - L_k^(-1) Delta mu_k^+)_2^2 ] + lambda_"reg" (norm(W_2)_F^2 + norm(U)_F^2 + norm(V)_F^2),
$ <eq:loss>
where $cal(L)_"LV" (phi) = sum_(k=1)^K Var(log G_k^((phi)))$ when partial WFR cloning is active (invariant to ancestor permutations) and $frac(1, 2) Var(sum_k log G_k^((phi))) + frac(1, 2) sum_k Var(log G_k^((phi)))$ otherwise, with $lambda_"curv" = 10^(-2)$ and $lambda_"reg" = 10^(-4)$. Note that the displacement-smoothness term (`curv_loss`) is computed slot-wise across particle indices without ancestor re-indexing after WFR cloning; when cloning occurs, it acts as a slot-wise smoothness regularizer on whitened control displacements rather than a single-trajectory curvature penalty, and because it is used only during Phase 1 planning it does not affect Phase 2 exactness. Each planning iteration runs 4 Adam updates ($"lr" = 2 times 10^(-2)$, $beta_1 = 0.9$, $beta_2 = 0.99$, gradient clipping to $[-5, 5]$) on the detached trace with $kappa_"tame" = 0.35$. Because gradients never pass through $ell(x)$ or $nabla ell(x)$, carrying $(ell(x_k), nabla ell(x_k))$ in the scan state and permuting them alongside particles during partial WFR cloning requires exactly $K + 1$ target value-and-gradient evaluations per particle per rollout (including the initial evaluation at $x_0$), totaling $N_"plan" T_"plan" (K + 1) + N_"exec" (K + 1) = 51{,}200$ target gradient evaluations across both phases in our default setup.

#algorithm(title: "Two-Phase Adaptive Lévy-Curl Transport")[
  *Input:* Unnormalized target $ell(x)$, dimension $d$, step count $K$, bounds $(alpha_1, alpha_"light", alpha_"heavy")$, independent PRNG keys $(omega_"plan", omega_"exec")$. \
  *Phase 1 (Planning, uses $omega_"plan"$ only):* \
  1. Initialize Student-$t_(nu_0)$ base $p_0$, initial grid $beta_k = (k/K)^(1.5)$, initial ramp $alpha_k$ from $alpha_1 = 1.45$ to $alpha_"light" = 2.0$, isotropic $L_k$, $lambda_k = 0$, and zero-output controls $phi$ ($W_2 = 0$, $V = 0$ so $tilde(J)_k = 0$ initially). \
  2. *For* $t = 1$ *to* $T_"plan"$: \
     #h(1.2em) a. Roll out $N_"plan"$ particles along the subordinated bridge, recording the detached trace, per-step pre-cloning ESS fractions $"ess"_k$, and energy differences $Delta E_k = ell(x_k) - log p_0 (x_k)$. \
     #h(1.2em) b. Update anisotropic covariance controls $(mu_k, L_k)$ via EMA of Huber-damped weighted covariances with early eigen-boost. \
     #h(1.2em) c. *If* $t <= T_"plan" / 2$: calibrate the $1.25 times$-inflated base $(mu_0, L_0, nu_0)$ and subordinator cap $tau_max$ from tempered pilot weights, re-space $beta_(1:K-1)$ via empirical Fisher-Rao inversion @eq:fisher_rao, and update $alpha_(1:K)$ via @eq:alpha_diag and @eq:alpha_sched. \
     #h(1.2em) d. Update proportional partial WFR schedule $lambda_k in [0, 0.75]$ via @eq:prop_wfr (with EMA smoothing after midpoint freeze, and $lambda_K = 0$). \
     #h(1.2em) e. Run 4 zero-BPTT Adam updates on $phi$ minimizing @eq:loss on the detached trace. \
  3. Freeze the immutable transport plan $Pi = (mu_0, L_0, nu_0, tau_max, beta_(0:K), alpha_(1:K), L_(1:K), mu_(1:K), lambda_(1:K), phi)$. \
  *Phase 2 (Execution, uses $omega_"exec"$ only):* \
  4. Run one compiled rollout of $N_"exec"$ antithetically paired particles under the frozen plan $Pi$ with fresh key $omega_"exec"$ and zero adaptation. \
  5. *Return* particles $x_K$, normalized log-weights $log w_K$, log-evidence estimate $log Zhat_N$ (with $EE[Zhat_N] = Z$), and diagnostics.
]

= Experiments

== Benchmark Setup and Ablation Design

We evaluate Lévy-Curl Transport on five 10-dimensional analytical targets with known normalizing constant ($log Z = 0$) and exact reference samplers: `student_t_10d` ($nu = 2.5$, AR(1) correlation $rho = 0.5$), `gmm_4mode_10d` (four asymmetric Gaussian modes at $(plus.minus 4, plus.minus 4)$ with weights $(0.15, 0.25, 0.35, 0.25)$ and $sigma = 0.6$), `rosenbrock_10d` (coupled banana pairs with $b = 25$), `neals_funnel_10d` (10D hierarchical funnel), and a dedicated heavy-tailed multimodal stress test `student_t_mix_10d` (a four-mode asymmetric multivariate Student-$t$ mixture with weights $(0.15, 0.25, 0.35, 0.25)$, $nu = 1.5$, infinite variance, and scale $0.8$).

To evaluate our components under matched step and particle counts ($K = 24$ steps, $N_"plan" = 128$ over 8 planning iterations, $N_"exec" = 1024$ execution particles, 4 independent seeds per target, all in float64 on CPU), we compare five nested configurations:

- *Gaussian Bridge (internal baseline):* Gaussian base $Normal(0, 1.6^2 I_d)$, Brownian noise ($alpha = 2.0$), fixed $beta_k = (k/K)^(1.5)$, anisotropic covariance control, zero-BPTT neural drift (24-unit MLP, 32 Adam updates), no curl gauge, no WFR cloning. This is an internal controlled-diffusion baseline matching our network and planning budget rather than a full-budget reproduction of CMCD @vargas2024transport.
- *Lévy Only:* Student-$t$ base ($nu_0 = 2.5$), constant CMS subordinator ($alpha = 1.75$, $tau_"cap" = 8.0$), fixed $beta_k$, anisotropic covariance control + neural drift, no curl gauge, no WFR cloning.
- *Lévy + Curl:* Adds the whitened low-rank skew-symmetric curl gauge $tilde(J)_k$ ($r = 6$).
- *Fixed Lévy-Curl + WFR:* Adds frozen binary partial WFR birth-death cloning ($rho_"ESS" = 0.50$, $lambda_0 = 0.50$) on the fixed $alpha = 1.75$ and $beta_k = (k/K)^(1.5)$ schedules.
- *Adaptive Lévy-Curl + WFR (Ours):* Adds Phase-1 $1.25 times$-inflated Student-$t$ base calibration $(mu_0, L_0, nu_0)$ and subordinator tempering $tau_max$, pilot-adapted dynamic $alpha_k$ ($alpha_1 = 1.45$, $alpha_"light" = 2.0$, $alpha_"heavy" = 1.65$), Fisher-Rao $beta_k$ re-spacing, antithetic noise coupling $(epsilon, -epsilon)$, and proportional partial WFR cloning ($rho_"ESS" = 0.65$, $lambda_max = 0.75$) under the exact same $K = 24, N = 1024$ budget.

Because Variant 5 changes multiple adaptive components simultaneously relative to Variant 4, this 5-variant design evaluates the full adaptive package rather than a complete factorial decomposition; isolating an `Adaptive Gaussian + WFR` control and leave-one-out contributions under matched budgets is an important direction for future work.

We report terminal importance-sampling ESS percentage, $log Z$ RMSE and bias against $log Z = 0$, 1-Sliced Wasserstein Distance (SWD, 64 projections) against 1,024 exact draws after systematic resampling, mode-weight Total Variation Distance (TVD) on both multimodal targets, and the PSIS Pareto $khat$ tail diagnostic @vehtari2024pareto on terminal weights (where $khat < 0.7$ is the standard practical warning threshold for single-step importance weights, subject to the frequent-cloning caveat below).

== Results and Ablation Analysis

@tab:ablation reports the 5-variant ablation across all five targets, and @tab:multimodal details mode-weight TVD and wall-clock time on the two multimodal targets. @fig:ess, @fig:khat, and @fig:frontier visualize terminal ESS, terminal Pareto $khat$, and their joint distribution across all 100 benchmark runs.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Five-variant ablation across five 10D targets ($K = 24$ steps, $N = 1024$ particles, 4 seeds; ESS, SWD, and terminal Pareto $khat$ report mean $plus.minus$ SD). True $log Z = 0$ for all targets.],
) <tab:ablation>

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal Effective Sample Size (%) across all five 10D targets ($K = 24, N = 1024$). Adaptive Lévy-Curl + WFR achieves $1.5 times$ to $109 times$ higher terminal ESS than the internal Gaussian bridge baseline and the highest terminal ESS on four of five targets.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_pareto_khat.svg", width: 96%),
  caption: [Mean terminal Pareto $khat$ diagnostic across all five targets relative to the $khat = 0.7$ threshold @vehtari2024pareto. Adaptive Lévy-Curl + WFR keeps the 4-seed mean below $0.70$ on all five targets ($0.29$ to $0.61$), though one Neal's funnel seed reaches $0.90$ and frequent cloning resets terminal weight dispersion.],
) <fig:khat>

#figure(
  image("../results/figures/fig3_reliability_frontier.svg", width: 96%),
  caption: [Terminal ESS vs. residual Pareto $khat$ across all 100 runs (5 targets $times$ 5 methods $times$ 4 seeds). When frequent partial WFR cloning is active, terminal $khat$ reflects only post-final-clone weights and does not preclude multi-step evidence bias.],
) <fig:frontier>

#figure(
  include "../results/tables/multimodal_tvd.typ",
  caption: [Multimodal accuracy (Mode TVD, SWD), terminal weight diagnostics (ESS, Pareto $khat$), and combined planning-plus-execution wall-clock time on `student_t_mix_10d` ($nu = 1.5$) and `gmm_4mode_10d`. `Gaussian Bridge` ran first on each target without XLA warmup, absorbing cold JIT compile time on seed 0; its post-JIT wall time (seeds 1 to 3) is $0.86$ s and $1.01$ s, matching Adaptive Lévy-Curl + WFR ($0.92$ s and $1.00$ s).],
) <tab:multimodal>

Five results stand out from the ablation:

1. *Terminal Pareto $khat$ and its caveat under frequent cloning.* Adaptive Lévy-Curl + WFR is the only variant whose 4-seed mean terminal Pareto $khat$ stays below $0.70$ on every target: `0.29 ± 0.10` on `student_t_10d`, `0.61 ± 0.06` on `student_t_mix_10d` ($nu = 1.5$), `0.39 ± 0.15` on `gmm_4mode_10d`, `0.49 ± 0.15` on `rosenbrock_10d`, and `0.44 ± 0.43` on `neals_funnel_10d`. However, readers must interpret terminal $khat$ and ESS cautiously when cloning is frequent: Adaptive Lévy-Curl + WFR triggers partial WFR cloning on 20 to 23 of 23 steps on `gmm_4mode_10d`, `rosenbrock_10d`, and `neals_funnel_10d`. Multiplying log-weights by $(1 - lambda_k)$ at almost every step resets historical weight dispersion and shifts earlier path-weight variance into the evidence accumulator and particle ancestry. Consequently, terminal $khat < 0.70$ reflects only post-final-clone residual weights and does not preclude multi-step evidence bias. This is visible directly in @tab:ablation: `rosenbrock_10d` has mean terminal $khat = 0.49$ and ESS $20.1%$, yet $log Z$ bias is $-3.159$ nats (RMSE $3.359$); and `neals_funnel_10d` has mean terminal $khat = 0.44$ and the highest ESS ($46.5%$), yet suffers the worst $log Z$ RMSE of all five variants ($1.827$, bias $-1.612$) while seed 2 reaches $khat = 0.90 > 0.70$.
2. *Evidence accuracy and sample-quality trade-offs.* On `gmm_4mode_10d`, Adaptive Lévy-Curl + WFR achieves the best result on every metric: $38.4%$ ESS ($12.6 times$ Gaussian, $2.1 times$ Fixed), $log Z$ RMSE $0.305$ (vs. $0.553$ Gaussian and $1.491$ Fixed), SWD $0.40$ (vs. $0.57$ Gaussian and $1.79$ Fixed), Mode TVD $0.098$ (vs. $0.141$ Gaussian and $0.589$ Fixed), and $khat = 0.39$. On `student_t_10d`, it achieves the lowest $log Z$ RMSE ($0.072$ vs. $0.125$ Gaussian and $0.122$ Fixed) and lowest SWD ($0.66$ vs. $0.86$ Gaussian and $1.02$ Fixed). On `student_t_mix_10d` ($nu = 1.5$), it halves $log Z$ RMSE to $0.144$ (bias $-0.030$, vs. $0.273$ Gaussian and $0.339$ Fixed) and raises terminal ESS to $20.7%$ ($2.75 times$ Gaussian), but exhibits the largest mean SWD ($4.69 plus.minus 3.51$, driven by one outlier seed at $9.94$) and Mode TVD ($0.144 plus.minus 0.050$ vs. $0.087 plus.minus 0.030$ for Gaussian Bridge) of all five variants.
3. *Curved ridges and hierarchical funnels.* On `rosenbrock_10d`, Adaptive Lévy-Curl + WFR raises terminal ESS by $109.4 times$ over Gaussian Bridge ($0.2% -> 20.1%$), cuts $log Z$ RMSE from $5.213 -> 3.359$ (best of all five methods, narrowly ahead of Fixed Lévy-Curl at $3.466$, though still retaining $-3.159$ nat bias), and achieves the lowest SWD ($1.73$). On `neals_funnel_10d`, proportional WFR cloning reaches the highest terminal ESS ($46.5%$, $16.2 times$ Gaussian), but its $log Z$ RMSE ($1.827$) is worse than Fixed Lévy-Curl ($1.142$) and Gaussian Bridge ($1.044$), indicating that aggressive cloning at coarse $K$ does not resolve funnel-neck evidence bias without coordinate reparameterization or higher step counts.
4. *Automatic adaptation and timing transparency.* Without target-specific tuning, Phase 1 sets terminal $alpha_K = 1.67$ to $1.68$ on the heavy-tailed Student-$t$ targets, $alpha_K = 2.00$ on Rosenbrock, mean $alpha_K = 1.986$ on GMM (two seeds reaching exact Gaussian $2.0$ and two finishing at $1.989$ and $1.956$), and $alpha_K = 1.80$ on Neal's funnel. Fisher-Rao re-spacing shifts $beta_(K/2)$ from $0.35$ to $0.49$ to $0.55$ on Student-$t$ targets and to $0.27$ to $0.30$ on GMM and Rosenbrock. In @tab:multimodal, `Time (s)` includes both Phase 1 planning and Phase 2 execution; because `Gaussian Bridge` ran first on each target without an XLA warmup pass, its seed 0 absorbed $15.1$ to $17.6$ s of cold XLA JIT compile time. Excluding seed 0, post-JIT wall time for `Gaussian Bridge` is $0.86$ s (`student_t_mix_10d`) and $1.01$ s (`gmm_4mode_10d`), matching Adaptive Lévy-Curl + WFR ($0.92$ s and $1.00$ s).
5. *Unpruned jumps, curl contrasts, and ablation scope.* Comparing Lévy Only and Lévy + Curl against Fixed and Adaptive Lévy-Curl + WFR confirms that unpruned Lévy jumps collapse raw ESS on tight light-tailed modes (`0.1%` to `0.4%`), whereas frozen partial WFR stabilizes terminal weights. Adding the curl gauge improves Lévy Only $log Z$ RMSE on `student_t_10d` ($0.239 -> 0.219$), `student_t_mix_10d` ($0.252 -> 0.244$), and `rosenbrock_10d` ($5.139 -> 4.034$), while worsening it on `gmm_4mode_10d` ($6.565 -> 7.559$) and `neals_funnel_10d` ($0.796 -> 0.859$). Because Variant 5 changes seven adaptive settings simultaneously, isolating `Adaptive Gaussian + WFR` under matched budgets remains necessary to separate the contribution of heavy-tailed subordination and curl gauges from the adaptive scheduling and base-calibration package.

== External Reference Samplers and `posteriordb` Validation

To provide an external reference point, we compare Adaptive Lévy-Curl Transport ($K = 24$, $N = 1024$, $51{,}200$ target value-and-gradient evaluations) against BlackJAX Adaptive Tempered SMC ($N = 512$ particles, 5 gradient-free random-walk Metropolis steps per temperature, target ESS $0.75$, isotropic Gaussian prior $Normal(0, 2.5^2 I_d)$) @delmoral2006sequential @chopin2020introduction and BlackJAX Window-Adapted NUTS (4 parallel chains, 300 warmup and 400 sampling steps per chain). We evaluate all three samplers on a single seed (`seed = 0`, $n = 1$) across four 10D analytical targets (`student_t_10d`, `student_t_mix_10d`, `gmm_4mode_10d`, and `neals_funnel_10d`, where true $log Z = 0$) and three domain-matched `posteriordb` posteriors (`low_dim_gauss_mix`, $d = 5$; `eight_schools_noncentered`, $d = 10$; and `blr`, $d = 6$). For the `posteriordb` models, we score draws against `posteriordb` reference posterior means $mu_j^"ref"$ and standard deviations $sigma_j^"ref"$ via root-mean-square standardized mean error $"RMS " z = sqrt(frac(1, d) sum_(j=1)^d ((hat(mu)_j - mu_j^"ref") / sigma_j^"ref")^2)$ and RMS relative SD error $"SD err" = sqrt(frac(1, d) sum_(j=1)^d ((hat(sigma)_j - sigma_j^"ref") / sigma_j^"ref")^2)$. @tab:sota_pdb reports the results.

Three caveats apply to @tab:sota_pdb: (i) all runs are single-seed ($n = 1$, seed 0, which is more favorable than the 4-seed mean for Adaptive Lévy-Curl on `student_t_mix_10d` and `gmm_4mode_10d`); (ii) Adaptive Lévy-Curl uses $N = 1024$ particles and target gradients whereas BlackJAX SMC uses half as many particles ($N = 512$) with a gradient-free RWMH kernel; and (iii) the shared SMC wrapper evaluates unweighted terminal SMC particles rather than weighting by final-step SMC weights. A multi-seed benchmark against matched-$N$ gradient-based (MALA or HMC) BlackJAX SMC with weighted terminal evaluation is left for future work.

#figure(
  include "../results/tables/sota_posteriordb.typ",
  caption: [Single-seed ($n = 1$, seed 0) reference comparison of gradient-informed Adaptive Lévy-Curl Transport ($K = 24, N = 1024$) against gradient-free RWMH BlackJAX Adaptive Tempered SMC ($N = 512$, unweighted terminal draws) and BlackJAX Window-Adapted NUTS. Top four targets report 1-SWD, Mode TVD (multimodal targets), and $|log Zhat_N|$ error against exact $log Z = 0$. Bottom three `posteriordb` models report `RMS z`, `SD err`, and estimated $log Zhat_N$ (NUTS does not estimate $log Z$).],
) <tab:sota_pdb>

Four findings stand out from this reference comparison:

1. *Heavy-tailed and multimodal analytical targets (seed 0).* On `gmm_4mode_10d`, Adaptive Lévy-Curl Transport achieves SWD $0.25$ and Mode TVD $0.059$ with $|log Zhat_N| = 0.398$ and $khat = 0.43$. BlackJAX NUTS chains stay trapped in individual modes ($Rhat = 6.98$, TVD $0.248$), and RWMH BlackJAX SMC incurs high mode-weight error (TVD $0.684$, $|log Zhat_N| = 0.731$). On `student_t_mix_10d` ($nu = 1.5$), Adaptive Lévy-Curl achieves SWD $2.77$ and $|log Zhat_N| = 0.046$ ($khat = 0.61$) vs. SWD $4.55$ and $|log Zhat_N| = 0.679$ for SMC, while NUTS achieves lower Mode TVD ($0.116$ vs. $0.211$). On `student_t_10d`, Adaptive Lévy-Curl matches NUTS on SWD ($0.46$ vs. $0.42$) with $|log Zhat_N| = 0.034$ ($khat = 0.21$). On `neals_funnel_10d`, Adaptive Lévy-Curl ($khat = 0.39$, SWD $10.64$, $|log Zhat_N| = 1.190$) is comparable to SMC (SWD $10.93$, $|log Zhat_N| = 1.110$), while NUTS reaches lower SWD ($8.96$) with 5 divergent transitions ($Rhat = 1.11$) and no evidence estimate.
2. *Applied `posteriordb` posteriors.* On `low_dim_gauss_mix`, Adaptive Lévy-Curl improves posterior moment accuracy over RWMH BlackJAX SMC (RMS $z = 0.226$ vs. $0.400$; SD err $0.146$ vs. $0.161$; $khat = 0.57$), while both estimates of $log Zhat_N$ differ by $1.8$ nats ($-2127.4$ vs. $-2125.6$). On `eight_schools_noncentered`, BlackJAX NUTS is the most accurate sampler for posterior moments (RMS $z = 0.019$, SD err $0.024$), and BlackJAX SMC outperforms Adaptive Lévy-Curl on moments (RMS $z = 0.312$ vs. $0.720$) despite Adaptive Lévy-Curl reporting terminal $khat = -0.16$, again illustrating the frequent-cloning diagnostic caveat; both evidence estimates differ by $1.3$ nats ($-32.8$ vs. $-31.6$). Because ground-truth $log Z$ is unknown on these `posteriordb` models, agreement within $1.3$ to $1.8$ nats does not establish evidence accuracy.
3. *T4 GPU wall-clock timing check.* In an auxiliary sequential timing check after XLA warmup on a dedicated NVIDIA T4 (16 GB) GPU (3 seeds, $N_"plan" = 256$ pilot particles per planning iteration, archived in `papers/results/colab_walltime_bench.json`), Adaptive Lévy-Curl ran in $1.23$ s end-to-end ($0.034$ s in frozen Phase 2 execution) on `student_t_10d` vs. $4.12$ s for BlackJAX SMC ($N = 512$), and $1.29$ s end-to-end ($0.036$ s in Phase 2) on `gmm_4mode_10d` vs. $4.37$ s for BlackJAX SMC. Because that benchmark reports residual-weight ESS/s for Adaptive Lévy-Curl ($539.5$ and $225.6$ ESS/s end-to-end; $19{,}257$ and $8{,}052$ ESS/s in Phase 2) against nominal post-resampling particle rate $512 / "wall"_s$ ($124.4$ and $117.1$ particles/s) for BlackJAX SMC, those throughput figures are not on a common statistical-efficiency scale and should be read strictly as warmed wall-clock timing checks.
4. *Diagnostic honesty on sharp likelihoods.* On `blr`, NUTS recovers the concentrated regression posterior accurately (RMS $z = 0.034$, SD err $0.011$), whereas both origin-centered bridges fail to reach the sharp likelihood from an uninformative origin base (RMS $z = 90.2$ for Adaptive Lévy-Curl and $100.6$ for BlackJAX SMC). Adaptive Lévy-Curl flags this failure directly through Pareto $khat = 2.19 > 0.70$ @vehtari2024pareto (and terminal ESS $0.3%$), showing that a Laplace or variational warm start is needed before trusting finite-step bridge weights on sharp regression posteriors.

= Conclusion

Adaptive Lévy-Curl Transport combines dynamic-$alpha_k$ subordinated Lévy bridges, calibrated Student-$t$ base initialization, empirical Fisher-Rao annealing, whitened low-rank skew-symmetric curl gauges, antithetic coupling, and frozen proportional partial WFR cloning in a finite-$K$ Feynman-Kac path measure. Conditioning forward and backward kernels on the same Chambers-Mallows-Stuck subordinator draw yields exact discrete-time Girsanov-Jarzynski weights for the unclipped target at any finite $K$ for arbitrary frozen bases, schedules, and tamed drifts (Theorem 1). In the untamed regime, the bridge satisfies conditional-expectation Liouville cancellation and exact weighted-divergence curl invariance (Theorem 2), and partial WFR cloning with antithetic pairing preserves $EE[Zhat_N] = Z$ for every finite even $N$ (Theorem 3). Across five 10D benchmarks ($K = 24, N = 1024$), Adaptive Lévy-Curl Transport achieves the lowest $log Z$ RMSE on four of five targets in $approx 0.9$ to $1.0$ s post-JIT CPU wall time per seed. Important open directions include isolating `Adaptive Gaussian + WFR` in a fully de-confounded factorial study, adding genealogical diversity and step-wise tail diagnostics to avoid false confidence under frequent cloning, scaling the dense $O(K d^3)$ covariance controls to $d >= 100$ via diagonal or low-rank factors, and running multi-seed comparisons against matched-$N$ gradient-based SMC baselines.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
