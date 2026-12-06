#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Skew-Symmetric Curl Gauges",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Controlled diffusion samplers estimate expectations and normalizing constants $Z$ for strictly positive unnormalized densities $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ by reweighting finite-time stochastic bridges. At small step counts $K$, Gaussian Brownian bridges on fixed power-law schedules often suffer high path-weight variance on heavy-tailed targets, effective sample size (ESS) drops at phase transitions, and severe mismatch on sharply concentrated posteriors. We introduce Adaptive Lévy-Curl Transport, a finite-time subordinated Feynman-Kac bridge calibrated in a frozen planning phase that combines: (i) optional frozen Phase-1 Laplace affine preconditioning (MAP plus regularized inverse-Hessian Cholesky) via exact change of variables; (ii) Chambers-Mallows-Stuck $alpha_k$-stable subordination with an adaptive Student-$t$ base, subordinator cap, and dynamic $alpha_k$ ramp; (iii) empirical Fisher-Rao re-spacing of $beta_(1:K-1)$; (iv) a whitened low-rank skew-symmetric curl-gauge field; and (v) antithetic Gaussian pairing with frozen proportional partial Wasserstein-Fisher-Rao (WFR) birth-death cloning. For strictly positive target densities almost everywhere on $RR^d$, freezing the calibrated plan (including any Laplace preconditioner) before execution yields exact discrete-time Girsanov-Jarzynski weights for the true unclipped target density at any finite $K$ and $EE[Zhat_N] = Z$ for every finite even $N$. Across five 10-dimensional benchmarks ($K = 24$, $N = 1024$, 4 seeds), an 8-variant study including a matched $2 times 2$ adaptive control cross shows that the adaptive Student-$t$ base, Fisher-Rao scheduling, and proportional WFR package drives the largest accuracy gains over non-adaptive bridges (cutting Rosenbrock $log Z$ RMSE from $5.213$ to $1.978$--$2.331$ and GMM RMSE from $0.553$ to $0.202$--$0.305$ in $0.28$--$0.69$ s post-JIT CPU wall time per seed), while matched adaptive Gaussian bridges ($alpha_k equiv 2$) perform comparably on those five targets. A dedicated 4-seed stress suite further isolates the regimes where each component wins: on shifted anisotropic 10D Cauchy ($nu = 1$), the calibrated Student-$t$ base package cuts $log Z$ RMSE from $0.360$ (uncalibrated origin-centered Full-Gaussian + WFR) and $1.355$ (BlackJAX Adaptive SMC, different particle/kernel budget) to $0.077$--$0.152$ ($4/4$ paired wins for Adaptive Lévy-Curl at $0.144$ over both); on strongly anisotropic rotated 10D Gaussian ($kappa = 400$), dynamic $alpha_k < 2$ subordination (`Adapt. Lévy (No Curl)`, RMSE $0.057$) and the skew-symmetric curl gauge (`t-Base Gauss + Curl`, RMSE $0.077$) each achieve $4/4$ paired wins over the matched Gaussian no-curl control ($0.196$, vs. $0.420$ for BlackJAX SMC), acting as substitutes rather than additive complements. In a 4-seed external comparison against weighted BlackJAX Adaptive SMC and NUTS, Adaptive Lévy-Curl cuts $log Z$ RMSE by $6.4 times$ to $12.3 times$ over SMC on `student_t_10d`, `student_t_mix_10d`, and `gmm_4mode_10d` (where all 16 NUTS chains remain single-mode trapped, $Rhat = 7.36$). On applied `posteriordb` posteriors, frozen Phase-1 Laplace affine preconditioning reduces 4-seed `blr` RMSE from $256.5$ to $0.108$ nats (ESS $74.6%$, $khat = 0.14$; a 64-execution check at $N = 64$ on one frozen plan yields $overline(Zhat / Z) = 1.057 plus.minus 0.058$, $z = 0.98$, consistent with Theorem 3), and on non-Gaussian `eight_schools_noncentered` Laplace-preconditioned Lévy-Curl + WFR attains the lowest observed 4-seed RMSE ($0.474$) compared with $K = 0$ Laplace $t_5$ importance sampling ($0.857$, ESS $0.8%$, $khat = 1.22$), BlackJAX SMC ($1.056$), and Laplace + Adaptive Gaussian ($1.359$). Frequent partial cloning reduces initial-ancestor survival (to $6.7%$ on Rosenbrock and $8.5%$ on Neal's funnel) and attenuates terminal weight dispersion, so terminal Pareto $khat$ alone does not rule out multi-step evidence bias.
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

#show table: set text(size: 8.0pt)
#show table: set par(justify: false)

= Introduction

Sampling from an unnormalized strictly positive target density $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ and estimating its normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x$ are core problems in Bayesian computation. Annealed Importance Sampling (AIS) @neal2001annealed and Sequential Monte Carlo (SMC) samplers @delmoral2006sequential bridge a tractable reference distribution $p_0$ to $ptilde$ through a geometric sequence of intermediate potentials $tilde(gamma)_k (x) = p_0 (x)^(1 - beta_k) ptilde(x)^(beta_k)$. Neural transport samplers, including Path Integral Sampler (PIS) @zhang2022path, Denoising Diffusion Samplers (DDS) @vargas2023denoising, Controlled Monte Carlo Diffusions (CMCD) @vargas2024transport, Sequential Controlled Langevin Diffusions (SCLD) @chen2025sequential, Non-Equilibrium Transport Samplers (NETS) @albergo2025nets, Reverse Diffusion SMC (RDSMC) @wu2025reverse, and Diffusion Path Samplers via SMC @young2026diffusion, accelerate these bridges by learning time-dependent control drifts and reweighting paths with Jarzynski-Crooks or Girsanov importance weights @jarzynski1997nonequilibrium @crooks1999entropy.

At small step budgets $K$, controlled diffusion samplers still face two recurring failure modes:

1. *Heavy-tailed targets and tail-weight collapse.* Gaussian base measures and Brownian driving noise decay super-exponentially. When $ptilde$ has polynomial tails (such as a multivariate Student-$t$ posterior or heavy-tailed mixture), Gaussian bridges often undersample the tails or produce heavy-tailed importance weights, frequently exceeding practical Pareto tail-index warning levels @vehtari2024pareto.
2. *Curved ridges and barrier crossings at coarse $K$.* Reversible gradient drifts oscillate across narrow curved valleys (such as Rosenbrock) and stall at energy barriers between modes. Full SMC resampling ($lambda = 1$) removes dead trajectories, but aggressive resampling early in a coarse bridge can extinguish minority modes and collapse genealogy.

*Relation to heavy-tailed diffusion work.* Two recent lines of work apply $alpha$-stable Lévy processes to diffusion and sampling, with different goals. First, Denoising Lévy Probabilistic Models (DLPM) @shariatian2025heavy and the Lévy-Itô Model (LIM) @yoon2023score use $alpha$-stable Lévy noise for data-driven generative diffusion, where target samples are given and no unnormalized energy $ell(x)$ or path-space importance weight is required. DLPM @shariatian2025heavy already uses the Gaussian normal-scale subordination representation of $alpha$-stable noise in discrete-time diffusion; we do not claim subordination itself as new. Second, Lévy Langevin Monte Carlo (LLMC) @behme2026levy samples heavy-tailed unnormalized targets via compound-Poisson jump-driven Langevin SDEs in the asymptotic ergodic MCMC ($T -> infinity$) regime, without finite-$K$ bridge weights or normalizing constant estimators.

*Contributions.* We bring heavy-tailed subordination into finite-time controlled transport for unnormalized densities and pair it with two additional exact operators in the Feynman-Kac bridge:

1. *Exact finite-$K$ discrete Girsanov-Jarzynski weights for dynamic-$alpha_k$ subordinated Lévy bridges.* Coupling the forward controlled transition kernel $M_k$ and backward reference kernel $B_(k-1)$ on the same Chambers-Mallows-Stuck @chambers1976method @weron1996chambers positive $(alpha_k/2)$-stable subordinator draw $tau_k$ keeps both conditional kernels Gaussian with identical covariance $sigma_k^2 C_k$. Their normalizing constants cancel identically, yielding exact importance weights for any strictly positive unnormalized target density almost everywhere on $RR^d$ at any finite $K$ for any frozen schedule $alpha_(1:K) in (1, 2]^K$ and $beta_(0:K)$, regardless of step size, score taming, proposal gradient safeguards, or subordinator truncation (Theorem 1).
2. *Frozen Phase-1 Laplace affine preconditioning, adaptive base calibration, dynamic $alpha_k$ annealing, and empirical Fisher-Rao $beta_k$ scheduling.* Optionally, strictly inside Phase 1 (using planning randomness only), we compute a multi-start BFGS MAP estimate $mu_"pre"$ and regularized inverse-Hessian Cholesky factor $L_"pre"$ and run the bridge in whitened coordinates $x = mu_"pre" + L_"pre" z$ with exact Jacobian correction $log |det L_"pre"|$, preserving $EE[Zhat_N] = Z$ identically while resolving multi-order-of-magnitude scale disparities. During the first half of Phase 1, we calibrate and freeze a $1.25 times$-inflated Student-$t$ base $(mu_0, L_0, nu_0)$ from tempered pilot weights, temper the subordinator cap $tau_max$, anneal $alpha_k$ from $alpha_1 = 1.45$ toward $alpha_"light" = 2.0$ (exact Gaussian) on light-tailed targets or $alpha_"heavy" = 1.65$ on heavy-tailed targets via a radial tail diagnostic, and re-space $beta_(1:K-1)$ to equalize an empirical proxy for the Fisher-Rao step length $Delta beta_k sqrt(Var_(gamma_k)(ell(x) - log p_0(x)))$ @gelman1998simulating @syed2022nonreversible.
3. *Low-rank skew-symmetric curl-gauge straightening, antithetic coupling, and proportional partial WFR cloning.* We add a whitened skew-symmetric curl field $w_phi^"curl" (x, t_k; tilde(s)) = tilde(J)_k tilde(s)$ ($tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, with $O(d r)$ low-rank contraction and $O(d^2)$ dense $L_k$ multiplication). For the raw, untamed bridge score ($kappa_"tame" = 0$, no gradient clipping), this field satisfies exact weighted-divergence invariance $nabla dot (tilde(gamma)_k tilde(J)_k s_k) = 0$ and conditional-expectation Liouville cancellation (Theorem 2); under radial score taming and componentwise gradient safeguards, exact finite-$K$ reweighting (Theorem 1) still holds. We pair this with antithetic Gaussian increments $(epsilon, -epsilon)$ on shared subordinator draws and a frozen proportional partial WFR cloning schedule $lambda_k in [0, 0.75]$ that preserves $EE[Zhat_N] = Z$ for every finite even $N$ (Theorem 3).
4. *Zero-BPTT off-policy training, 8-variant ablation, stress isolation suite, and 4-seed external validation.* We train all drift and curl parameters in a strict two-phase planning-to-execution split using a detached log-variance and slot-wise displacement-smoothness objective @richter2020vargrad @nusken2021solving that never differentiates through target log-densities or scores. We evaluate 8 configurations (including a matched $2 times 2$ adaptive cross of Gaussian vs. dynamic Lévy noise and curl off vs. on) across 160 benchmark runs using weighted 1-Sliced Wasserstein Distance (sliced $W_1$), responsibility-based mode-mass TVD, validated PSIS Pareto $khat$, and initial-ancestor survival, plus a 4-seed stress suite (96 runs across shifted Cauchy, far-separated Student-$t$ mixture, strongly anisotropic rotated Gaussian, and twisted banana) and a 4-seed external comparison against weighted BlackJAX Adaptive Tempered SMC and NUTS.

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
    [SLIPS @grenioux2024stochastic], [Unnormalized $ptilde$], [Gaussian SL], [No path weights], [None], [None],
    [DLPM @shariatian2025heavy], [Data samples], [$alpha$-stable subord.], [N/A (generative)], [None], [None],
    [LLMC @behme2026levy], [Unnormalized $ptilde$], [Jump / compound-Poisson SDE], [Asymptotic MCMC], [None], [None],
    [*Lévy-Curl (Ours)*], [*Unnormalized $ptilde$*], [*Subordinated $alpha$-stable*], [*Exact finite-$K$ Girsanov*], [*Low-rank $tilde(J)_k tilde(s)_k$*], [*Unbiased partial WFR*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Comparison of Lévy-Curl Transport against direct controlled-diffusion, heavy-tailed diffusion, and jump-MCMC competitors.],
) <tab:competitors>

*Controlled bridges and stochastic localization.* CMCD @vargas2024transport, SCLD @chen2025sequential, and NETS @albergo2025nets connect optimal transport and stochastic control to Jarzynski-Crooks reweighting for unnormalized densities; SCLD in particular writes explicit ratios of discretized Gaussian transition kernels on the extended path space. SLIPS @grenioux2024stochastic applies iterative stochastic localization with MCMC-estimated denoisers and does not form path-space importance weights. All four rely on Gaussian driving noise. RDSMC @wu2025reverse and Diffusion Path Samplers @young2026diffusion embed reverse diffusions inside SMC frameworks to correct discretization and score error, again under Gaussian noise and standard full resampling. Thermodynamic-length and Fisher-Rao annealing schedules for bridging potentials go back to path sampling @gelman1998simulating and non-reversible parallel tempering @syed2022nonreversible.

*Heavy-tailed diffusions and jump MCMC.* Normal-scale subordination of isotropic $alpha$-stable processes is classical @samorodnitsky1994stable @sato1999levy, with exact simulation given by Chambers, Mallows, and Stuck @chambers1976method and proved by Weron @weron1996chambers. LIM @yoon2023score and DLPM @shariatian2025heavy bring $alpha$-stable noise to generative modeling from data. LLMC @behme2026levy proves exponential ergodicity of jump-driven Langevin MCMC on heavy-tailed unnormalized targets, but does not construct finite-time bridges or partition-function estimators.

*Non-reversible diffusions and WFR-inspired tempered resampling.* Adding a divergence-free, measure-preserving skew-symmetric drift accelerates overdamped Langevin diffusions @hwang1993accelerating @hwang2005accelerating @lelievre2013optimal @ma2015complete and reduces asymptotic variance @reybellet2015irreversible @duncan2016variance. In dynamic optimal transport and stochastic interpolants @benamou2000computational @albergo2023stochastic, adding any field $u_t$ with $nabla dot (rho_t u_t) = 0$ leaves the marginal path $rho_t$ unchanged while altering particle trajectories. Wasserstein-Fisher-Rao (WFR) unbalanced optimal transport @chizat2018unbalanced @chizat2018interpolating and birth-death Langevin flows @lu2019accelerating @lu2023birth @rotskoff2019global @domingoenrich2023explicit achieve barrier-independent convergence in the mean-field limit $N -> infinity$. Our partial cloning operator is a WFR-inspired finite-$N$ tempered SMC resampling step @liu1998sequential @delmoral2004feynman @chopin2020introduction (rather than a discretization of a continuous WFR PDE or metric flow) that preserves the weighted measure in conditional expectation and maintains finite-$N$ unbiasedness for $Zhat_N$.

= Mathematical Formulation

Let $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ be a strictly positive unnormalized target density with finite log-density $ell(x) in RR$ a.e. and finite unknown normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x in (0, infinity)$. We choose a normalized heavy-tailed multivariate Student-$t$ base distribution $p_0 (x) = t_(nu_0)(x | mu_0, L_0 L_0^top) > 0$ with degrees of freedom $nu_0 > 0$ (recovering a Gaussian base as $nu_0 -> infinity$). On a uniform time grid $t_k = k / K$ with step size $Delta t_k = t_k - t_(k-1) = 1 / K$ and a strictly increasing annealing schedule $0 = beta_0 < beta_1 < dots.c < beta_K = 1$, define the unnormalized geometric bridge potentials, normalized bridge densities $gamma_k (x) := tilde(gamma)_k (x) / Z_k$, and bridge scores:
$
  log tilde(gamma)_k (x) = (1 - beta_k) log p_0 (x) + beta_k ell(x),
  wide
  s_k (x) := nabla_x log tilde(gamma)_k (x).
$ <eq:bridge>

== Three-Operator Bridge Decomposition

At each discrete step $k in {1, dots, K}$, Lévy-Curl Transport acts through three distinct exact operators:

1. *Dynamic-$alpha_k$ subordinated jump-diffusion operator.* For a frozen per-step tail-index schedule $alpha_k in (1, 2]$, draw a positive $(alpha_k/2)$-stable subordinator $tau_k > 0$ (independently per particle when antithetic pairing is off, or shared across each antithetic pair when pairing is on) via the Chambers-Mallows-Stuck identity @chambers1976method @weron1996chambers with $U ~ Unif(0, pi)$, $E ~ op("Exp")(1)$, and $rho_k = alpha_k / 2$:
   $
     tau_k = frac(sin(rho_k U), (sin U)^(1/rho_k)) (frac(sin((1 - rho_k) U), E))^((1 - rho_k)/rho_k),
     wide
     sigma_k^2 := 2 (Delta t_k)^(2/alpha_k) tau_k^"cap",
   $ <eq:cms>
   where $tau_k^"cap" = clip(tau_k, tau_min, tau_max)$ bounds extreme float64 draws ($tau_min = 10^(-4)$) without breaking exactness. In implementation, the CMS sampler trims uniform endpoints to $[10^(-5), pi - 10^(-5)]$, offsets the exponential by $+10^(-12)$, clamps $rho_k$ to $[0.505, 0.9995]$, and triggers the exact Brownian branch $tau_k equiv 1$ whenever $alpha_k >= 1.999$ (while the dynamic schedule builder snaps $alpha_k >= 1.995$ to $2.0$ so the variance exponent $2 / alpha_k$ equals $1$ whenever Brownian motion is selected; a directly supplied constant $alpha$ bypasses that snap). Marginalizing an ideal uncapped centered innovation over $Normal(0, sigma_k^2 C_k)$ yields an exact elliptical $alpha_k$-stable Lévy increment with characteristic function $exp(-Delta t_k norm(C_k^(1/2) omega)_2^(alpha_k))$ @samorodnitsky1994stable @sato1999levy. Because $tau_k^"cap" <= tau_max$ is bounded in every experiment, the realized transition kernel is a bounded Gaussian scale mixture with finite exponential moments rather than an uncapped stable law; its role is to widen finite-step exploration across scales while keeping discrete weights tractable.

   Here $C_k = L_k L_k^top succ 0$ is an anisotropic covariance control matrix adapted during Phase 1 from Huber-damped weighted bridge covariances. Specifically, at each planning step we compute the weighted mean $hat(mu)_k$, damp radial deviations $d_i = norm(x_i - hat(mu)_k)_2$ by $min(1, 12 / max(d_i, 10^(-6)))$ in the covariance term only, form the ridge-regularized weighted covariance $hat(Sigma)_k + 10^(-2) I_d$, clamp its eigenvalues to $[10^(-2), 12]$, raise them to an early eigen-boost exponent $zeta_k$ (linearly decaying from $1.12$ to $1.0$), take the Cholesky factor $L_k$, and update $(mu_k, L_k)$ by an exponential moving average (rate $0.5$). Applying dense $L_k$ costs $O(d^2)$ per particle and Phase-1 eigendecomposition and Cholesky factorization cost $O(K d^3)$, which is fast for moderate dimensions ($d <= 50$) but would require diagonal or low-rank factors for $d >= 100$.

2. *Antisymmetric curl-gauge transport operator.* To prevent proposal-drift overflow during large $tau_k$ jumps or near steep ridges, we safeguard target gradients componentwise to $[-10^4, 10^4]$ (mapping non-finite gradients to $0$) in the proposal only and softly tame any whitened bridge score $s$ using the current step's $(L_k, eta_k, Delta t_k)$:
   $
     tilde(s)(x; L_k, sigma_k^2) := psi_k (x; sigma_k^2) s(x),
     wide
     psi_k (x; sigma_k^2) := frac(1, 1 + kappa_"tame" (eta_k + Delta t_k) norm(L_k^top s(x))_2),
     wide
     eta_k := frac(1, 2) sigma_k^2.
   $ <eq:tame>
   We parameterize the controlled velocity as $v_phi (x, t_k; tilde(s)) = v_phi^"mlp" (x, t_k; tilde(s)) + w_phi^"curl" (x, t_k; tilde(s))$, where $v_phi^"mlp"$ is a lightweight whitened neural drift (one hidden layer of 24 `tanh` units on whitened coordinates clipped to $[-20, 20]$) plus a scalar score multiplier $tanh(alpha_s) C_k tilde(s)$, and $w_phi^"curl"$ is a whitened low-rank skew-symmetric curl gauge ($U_k, V_k in RR^(d times r)$, $r <= 8$, parameterized via $0.5 tanh(dot)$ with $O(d r)$ low-rank contraction and $O(d^2)$ dense $L_k$ multiplication):
   $
     w_phi^"curl" (x, t_k; tilde(s)) := tilde(J)_k tilde(s),
     wide
     tilde(J)_k := L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top.
   $ <eq:curl>

3. *Feynman-Kac partial WFR reaction operator.* Given a frozen intensity schedule $lambda_k in [0, 1]$ (with $lambda_K = 0$), whenever $lambda_k > 10^(-6)$ we form tempered cloning probabilities $bar(a)_i prop exp(lambda_k log w_k^((i)))$, draw systematic ancestor indices $I_1, dots, I_N$ satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$, accumulate the block evidence increment, and carry the attenuated residual log-weight:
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
using matched forward and backward displacements evaluated with the departure score $tilde(s)_(k-1) (x_(k-1); L_k, sigma_k^2)$ forward and arrival score $tilde(s)_k (x_k; L_k, sigma_k^2)$ backward (both tamed with the current step's $(L_k, eta_k, Delta t_k)$):
$
  Delta mu_k^+ (x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_(k-1) (x; L_k, sigma_k^2) + Delta t_k v_phi (x, t_k; tilde(s)_(k-1) (x; L_k, sigma_k^2)), \
  Delta mu_k^- (x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_k (x; L_k, sigma_k^2) - Delta t_k v_phi (x, t_k; tilde(s)_k (x; L_k, sigma_k^2)).
$ <eq:displacements>
Because $M_k$ and $B_(k-1)$ share the exact same covariance $sigma_k^2 C_k$, their Gaussian normalizing constants $(2 pi sigma_k^2)^(-d/2) |det L_k|^(-1)$ cancel identically in the Radon-Nikodym ratio, giving the discrete Girsanov-Jarzynski incremental log-weight:
$
  log G_k (x_(k-1), x_k, tau_k) = log tilde(gamma)_k (x_k) - log tilde(gamma)_(k-1) (x_(k-1)) + frac(1, 2 sigma_k^2) (norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2),
$ <eq:logg>
where $r_k^+ = x_k - x_(k-1) - Delta mu_k^+ (x_(k-1), tau_k)$ and $r_k^- = x_(k-1) - x_k - Delta mu_k^- (x_k, tau_k)$. Note that $L_k^(-1) r_k^+ = sigma_k epsilon_k$ is already known from the forward Gaussian draw $epsilon_k ~ Normal(0, I_d)$.

== Adaptive Base Calibration, Frozen Laplace Preconditioning, and Proportional WFR

*Frozen Phase-1 Laplace affine preconditioning.* On applied regression and hierarchical posteriors, unconstrained target scales can span several orders of magnitude (for example, $sigma_j approx 10^(-3)$ on `blr`), falling far below the eigenvalue floors ($0.01$--$0.25$) of an origin-centered bridge. When Laplace preconditioning is enabled, Phase 1 first uses planning randomness $omega_"plan"$ alone to locate a MAP point $mu_"pre"$ via multi-start BFGS (3 restarts: origin plus two $Normal(0, 0.5^2 I_d)$ draws, up to 200 iterations each) and computes the symmetrized negative Hessian $-nabla^2 ell(mu_"pre")$. Clamping its precision eigenvalues to $[10^(-6), 10^(10)]$ yields a positive-definite covariance approximation and Cholesky factor $L_"pre"$, which are frozen in the plan $Pi$. Both Phase 1 and Phase 2 then operate on the exact change-of-variables whitened target density
$
  ell_z (z) := ell(mu_"pre" + L_"pre" z) + log |det L_"pre"|,
  wide
  nabla_z ell_z (z) = L_"pre"^top nabla_x ell(mu_"pre" + L_"pre" z),
$ <eq:laplace_precond>
mapping terminal particles back to original coordinates via $x_K = mu_"pre" + L_"pre" z_K$. By exact change of variables, $Z_z = integral_(RR^d) exp(ell_z (z)) thin dif z = Z$ identically, and safeguarding gradients in whitened $z$-space avoids prematurely clipping sharp $x$-space gradients before rescaling by $L_"pre"^top$. Because $(mu_"pre", L_"pre")$ depends solely on $omega_"plan" perp omega_"exec"$, Theorems 1 and 3 apply directly to $ell_z$, preserving exact finite-$K$, finite-$N$ unbiasedness $EE[Zhat_N] = Z$.

During the first half of Phase 1 ($t <= T_"plan"/2$), we adapt the base distribution, tail-index schedule, and annealing grid with no extra target evaluations and freeze them before the second half of Phase 1 so all controls converge on the exact execution grid.

*Adaptive base calibration and subordinator tempering.* From the terminal pilot cloud $(x_K^((i)), log w_K^((i)))$, we temper the log-weights by $T_"cal" = max(1, op("std")(log w_K) / 2)$ (which damps extreme weight concentration without guaranteeing coverage of any mode absent from the pilot cloud). We compute the weighted mean $hat(mu)$ and the Huber-damped weighted covariance $hat(Sigma)$ (damping radial deviations by $min(1, 16 / max(norm(x_i - hat(mu))_2, 10^(-6)))$ in the covariance term only), inflate its eigenvalues by $1.25^2$ (clamped to $[0.25, 36.0]$), and update $(mu_0, L_0)$ by an EMA of rate $0.5$. Using the pilot tail fraction $h in [0, 1]$ below, we define update targets $nu_"tgt" = 3.5 - 1.3 h in [2.2, 3.5]$ and $tau_"tgt" = 6.0 - 2.5 h in [3.5, 6.0]$ and apply a $0.4 / 0.6$ EMA recursion:
$
  nu_0^((t)) = 0.4 nu_0^((t-1)) + 0.6 nu_"tgt",
  wide
  tau_max^((t)) = 0.4 tau_max^((t-1)) + 0.6 tau_"tgt".
$
(Starting from $tau_max^((0)) = 8$, four updates toward $6$ yield $6.0512$, slightly above the target interval.) Note that $nu_0 >= 2.2$ maintains finite base variance, which still has lighter asymptotic radial tails than a $nu = 1.5$ target regardless of scale inflation.

*Dynamic $alpha_k$ Lévy-to-Gaussian annealing.* From the terminal pilot particles $(x_K^((i)), w_K^((i)))$ and adapted metric $(mu_K, L_K)$, we compute whitened radii $r_i = norm(L_K^(-1)(x_K^((i)) - mu_K))_2$ and their weighted 95th-to-50th percentile ratio $q_(0.95)(r) / q_(0.50)(r)$. Normalizing by the approximate Wilson-Hilferty $d$-dimensional Gaussian reference ratio $rho_"gauss"(d) = ((1 - frac(2, 9 d) + z_(0.95) sqrt(frac(2, 9 d))) / (1 - frac(2, 9 d)))^(3/2)$ gives a scale- and dimension-normalized tail diagnostic and update target:
$
  r_"tail" := frac(q_(0.95)(r) / q_(0.50)(r), rho_"gauss"(d)),
  wide
  h := clip(frac(r_"tail" - 1.25, 0.60), 0, 1),
  wide
  alpha_"est" := (1 - h) alpha_"light" + h alpha_"heavy",
$ <eq:alpha_diag>
with $alpha_"light" = 2.0$ and $alpha_"heavy" = 1.65$. We update the terminal exponent by the $0.4 / 0.6$ EMA recursion $alpha_"end"^((t)) = 0.4 alpha_"end"^((t-1)) + 0.6 alpha_"est"$ and form a cosine ramp reaching $alpha_"end"$ at $85%$ of the bridge ($u_k = clip(frac(k-1, 0.85(K-1)), 0, 1)$), snapping values $>= 1.995$ to $2.0$:
$
  tilde(alpha)_k = alpha_1 + (alpha_"end" - alpha_1) dot frac(1 - cos(pi u_k), 2),
  wide
  alpha_k = cases(2.0 & "if" tilde(alpha)_k >= 1.995, tilde(alpha)_k & "otherwise.")
$ <eq:alpha_sched>

*Empirical Fisher-Rao / thermodynamic-length $beta_k$ schedule.* Along the normalized geometric bridge $gamma_beta (x) = tilde(gamma)_beta (x) / Z_beta$, whenever $Delta E(x) := ell(x) - log p_0(x)$ has finite variance under $gamma_beta$ and differentiation under the integral sign holds on an interior interval, the Fisher information equals $I(beta) = Var_(gamma_beta)(Delta E(x)) =: V(beta)$ @gelman1998simulating @syed2022nonreversible. (At $beta = 0$, a heavy-tailed base against a quartic Rosenbrock potential need not have finite energy variance, so our planner excludes raw $beta = 0$ prior draws and uses a Winsorized empirical statistic.) Specifically, we form $hat(s)_k$ from weighted, 10th to 90th percentile Winsorized energy differences $Delta E(x_k)$, clamp $hat(s)$ to $[0.4, 2.5] times op("median")(hat(s)) + 10^(-3)$, compute the trapezoidal cumulative length $Theta_k = Theta_(k-1) + frac(1, 2)(hat(s)_(k-1) + hat(s)_k)(beta_k - beta_(k-1))$, linearly interpolate the knot pairs $(Theta_k, beta_k)$ on the uniform grid $u_k = (k/K) Theta_K$, blend with the previous schedule via EMA (rate $0.4$), floor each spacing at $0.35 / K$, and renormalize the spacings to sum to $1$ (so final spacings after renormalization can fall slightly below $0.35 / K$).

*Antithetic noise coupling and step-wise proportional WFR intensity.* For any even particle count $N = 2 M$, we pair adjacent particles $(2m - 1, 2m)$ on a shared subordinator draw $tau_k^((2m-1)) = tau_k^((2m)) = tilde(tau)_k^((m))$ and antithetic Gaussian increments $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$, pairing initial base draws $(g_0^((m)), -g_0^((m)))$ on shared $chi^2$ draws in the same way. Because systematic resampling places cloned siblings in adjacent slots, antithetic pairing drives cloned copies in opposite directions while preserving the exact marginal kernel for every particle. We compute the raw proportional WFR intensity from pilot pre-clone ESS fractions $"ess"_k$, threshold at $0.05$ with $lambda_K = 0$, apply a $0.5 / 0.5$ EMA during the second half of Phase 1 ($t > T_"plan"/2$), and re-apply the $0.05$ threshold after the EMA:
$
  tilde(lambda)_k := lambda_max (clip(frac(rho_"ESS" - "ess"_k, rho_"ESS"), 0, 1))^(0.75),
  wide
  lambda_k^"raw" = tilde(lambda)_k ind[tilde(lambda)_k >= 0.05],
  wide
  lambda_K = 0,
$ <eq:prop_wfr>
with $rho_"ESS" = 0.65$ and $lambda_max = 0.75$.

= Theoretical Guarantees

We now establish the three theoretical properties of Lévy-Curl Transport.

#theorem(title: "Zero Finite-K Discretization Bias")[
  Let $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ be a finite, strictly positive unnormalized target density (so $ell(x) in RR$ a.e.) with $Z = integral_(RR^d) ptilde(x) thin dif x in (0, infinity)$, and let $p_0 (x) > 0$ be a normalized base density on $RR^d$. Fix any finite step count $K >= 1$, any annealing schedule $0 = beta_0 < dots.c < beta_K = 1$, any per-step tail-index schedule $alpha_(1:K) in (1, 2]^K$ frozen prior to execution, any positive-definite controls $C_k = L_k L_k^top$, any per-step subordinator probability measures $P_k (dif tau_k)$ on $(0, infinity)$ (covering both continuous capped CMS laws and the Dirac atom $delta_1$ when $alpha_k = 2$), any taming parameter $kappa_"tame" >= 0$, and any measurable drift and curl fields $(v_phi^"mlp", tilde(J)_k)$ such that the forward and backward Gaussian means $x_(k-1) + Delta mu_k^+$ and $x_k + Delta mu_k^-$ are finite and measurable on $RR^d times (0, infinity)$ (using safeguarded proposal scores where target gradients are undefined). Let $(x_0, x_(1:K), tau_(1:K))$ be drawn from the forward path measure
  $
    PP_F (dif x_(0:K), dif tau_(1:K)) = p_0 (x_0) thin dif x_0 product_(k=1)^K P_k (dif tau_k) M_k (x_k | x_(k-1), tau_k) thin dif x_k.
  $
  Then for every test function $f in L^1(ptilde)$ (i.e., $integral_(RR^d) |f(x)| ptilde(x) thin dif x < infinity$),
  $
    EE_(PP_F)[ f(x_K) product_(k=1)^K G_k (x_(k-1), x_k, tau_k) ] = integral_(RR^d) f(x) ptilde(x) thin dif x.
  $
  In particular, choosing $f equiv 1$ gives $EE_(PP_F)[product_(k=1)^K G_k] = Z$ identically at any finite $K$.
]

#proof[
  Because $ptilde(x) > 0$ almost everywhere and $p_0 (x) > 0$ everywhere on $RR^d$, every intermediate potential satisfies $tilde(gamma)_k (x) = p_0 (x)^(1 - beta_k) ptilde(x)^(beta_k) in (0, infinity)$ almost everywhere on $RR^d$ for $k = 0, dots, K$. Under the product measure $dif x_0 dots.c dif x_K product_(k=1)^K P_k (dif tau_k)$, the set of paths visiting the null set ${x : ptilde(x) = 0}$ at any step has measure zero. On the complementary full-measure set, @eq:logg and @eq:kernels give
  $
    G_k (x_(k-1), x_k, tau_k) = frac(tilde(gamma)_k (x_k) B_(k-1) (x_(k-1) | x_k, tau_k), tilde(gamma)_(k-1) (x_(k-1)) M_k (x_k | x_(k-1), tau_k))
  $
  for every $k = 1, dots, K$. Multiplying across $k = 1, dots, K$, the intermediate potentials $tilde(gamma)_1, dots, tilde(gamma)_(K-1)$ telescope almost everywhere, $tilde(gamma)_0 (x_0) = p_0 (x_0)$ cancels the initial density, and $tilde(gamma)_K (x_K) = ptilde(x_K)$:
  $
    PP_F (dif x_(0:K), dif tau_(1:K)) product_(k=1)^K G_k (x_(k-1), x_k, tau_k)
    = ptilde(x_K) thin dif x_K product_(k=1)^K P_k (dif tau_k) B_(k-1) (x_(k-1) | x_k, tau_k) thin dif x_(k-1)
  $
  almost everywhere. Because $x_k + Delta mu_k^- (x_k, tau_k)$ is finite for every $(x_k, tau_k)$, $B_(k-1) (dot | x_k, tau_k)$ is a normalized Gaussian density on $RR^d$ with $integral_(RR^d) B_(k-1) (x_(k-1) | x_k, tau_k) thin dif x_(k-1) = 1$, and $integral_0^infinity P_k (dif tau_k) = 1$. Applying Tonelli's theorem to $|f(x_K)|$ confirms integrability because $f in L^1(ptilde)$, and integrating sequentially over $(x_0, tau_1), dots, (x_(K-1), tau_K)$ by Fubini's theorem yields $integral_(RR^d) f(x_K) ptilde(x_K) thin dif x_K$.
]

Theorem 1 establishes that for strictly positive full-support targets on $RR^d$, neither dynamic $alpha_k$ annealing, nor Fisher-Rao $beta_k$ re-spacing, nor subordinator capping $tau_k^"cap"$, nor score taming $kappa_"tame"$, nor proposal gradient safeguards, nor approximation error in the learned velocity fields biases unnormalized expectations or $Z$, provided all schedules and parameters are frozen prior to Phase 2. (If instead $ptilde$ vanished on a set of positive measure, the reverse Gaussian kernel $B_(k-1)$ would assign positive mass to that zero-density region and the telescoping identity would lose mass.) All reported models have strictly positive density in their unconstrained coordinates. Unlike earlier prototype code that clipped target log-densities, our implementation passes the raw unclipped target log-density $ell(x)$ directly into @eq:logg, safeguards only the proposal gradient $nabla ell(x)$ to $[-10^4, 10^4]$, and checks the non-finite target-evaluation counter directly in both Phase-1 and Phase-2 bridge rollouts so any `NaN`, `+inf`, or `-inf` target evaluation during rollouts raises a `FloatingPointError` without silent masking (during optional Phase-1 BFGS Laplace mode finding, non-finite line-search trials return a finite penalty with zero gradient). We verified on Rosenbrock that shifting $ell(x)$ by $-2 times 10^6$ shifts $log Zhat_N$ by $-2 times 10^6$ to within $5 times 10^(-10)$ for a frozen plan. Self-normalized posterior expectations $sum_(i=1)^N bar(w)_i f(x_K^((i)))$ are consistent as $N -> infinity$ whenever the particle system satisfies a law of large numbers (which holds under independent or antithetically paired transitions without arbitrary degenerate inter-particle couplings).

#theorem(title: "Conditional-Expectation Liouville Cancellation and Untamed Curl-Gauge Invariance")[
  Let $beta in C^2 ([0, 1])$ be an annealing schedule with $beta_k = beta(t_k)$, $t_k = k / K$, and $h = Delta t_k = 1 / K -> 0$. Suppose $log p_0, ell in C^4 (RR^d)$ have bounded derivatives of orders $1$ through $4$, the untamed ($kappa_"tame" = 0$, unclipped) control velocity $v(x, t; s)$ is smooth with bounded value and bounded derivatives up to order $3$ in $(x, t, s)$, and the covariance controls $C_k = L_k L_k^top$ satisfy $c_0 I_d prec.eq C_k prec.eq c_1 I_d$ uniformly in $K$ for constants $0 < c_0 <= c_1 < infinity$. Fix a departure state $x = x_(k-1)$, evaluation time $t = t_(k-1)$ (writing $v_t (x) := v(x, t_k; s_t (x))$), tail index $alpha_k in (1, 2]$, and subordinator value $tau_k > 0$, with $sigma_k^2 = 2 h^(2/alpha_k) tau_k$. Then:
  1. *Pathwise score cancellation and conditional-expectation Liouville identity.* The leading score-displacement terms $plus.minus frac(1, 2) Delta x^top (s_(k-1) (x_(k-1)) + s_k (x_k))$ cancel identically in $log G_k$ for every draw of $tau_k$. Pathwise, writing $Delta x = sigma_k L_k epsilon_k + Delta mu_k^+$ with $epsilon_k ~ Normal(0, I_d)$,
     $
       log G_k = h (partial_t log tilde(gamma)_t (x) + nabla dot v_t (x) + v_t (x)^top s_t (x))
       + h (epsilon_k^top L_k^(-1) (nabla v_t (x)) L_k epsilon_k - nabla dot v_t (x))
       + O_p (h^(2 - 1/alpha_k)).
     $
     Taking the conditional expectation over $epsilon_k$ eliminates the zero-mean quadratic fluctuation and all odd Gaussian moments, yielding for fixed $(x, tau_k)$:
     $
       EE[log G_k | x_(k-1) = x, tau_k] = h (partial_t log tilde(gamma)_t (x) + nabla dot v_t (x) + v_t (x)^top s_t (x)) + O(h^(3 - 2/alpha_k)),
     $
     where $3 - 2/alpha_k in (1, 2]$ for $alpha_k in (1, 2]$ (recovering $O(h^2)$ at $alpha_k = 2$).
  2. *Exact weighted-divergence invariance of the untamed curl gauge.* For the whitened low-rank skew-symmetric curl field $w_k^"curl" (x) = tilde(J)_k s_k (x)$ acting on the raw untamed score $s_k = nabla log tilde(gamma)_k$ with $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, both
     $
       nabla dot (tilde(J)_k s_k (x)) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k (x)) equiv 0
       quad "and" quad
       (tilde(J)_k s_k (x))^top s_k (x) equiv 0
     $
     hold identically for all $x in RR^d$, so $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$.
]

#proof[
  Write $Delta x = x_k - x$, $A_k = C_k^(-1)$, $s^+ = s_(k-1) (x)$, $s^- = s_k (x_k)$, $v^+ = v(x, t_k; s^+)$, and $v^- = v(x_k, t_k; s^-)$. Because $alpha_k in (1, 2]$, we have $sigma_k = O(h^(1/alpha_k))$ and $sigma_k^2 = O(h^(2/alpha_k)) = O(h)$, so $Delta mu_k^+ = frac(1, 2) sigma_k^2 C_k s^+ + h v^+ = O(h)$ deterministically given $(x, tau_k)$, and every moment $EE[norm(Delta x)^p | x, tau_k] = O(sigma_k^p)$ for $p >= 1$. Expanding the quadratic form difference in @eq:logg gives
  $
    frac(norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2, 2 sigma_k^2)
    = -frac(1, 2) Delta x^top (s^+ + s^-) + frac(h, sigma_k^2) Delta x^top A_k (v^- - v^+)
    + frac(norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2, 2 sigma_k^2).
  $
  First, apply the fourth-order trapezoidal Taylor expansion to $log tilde(gamma)_(t+h) (x + Delta x) - log tilde(gamma)_t (x)$. Since $beta in C^2([0, 1])$ and $log p_0, ell in C^4(RR^d)$ have bounded derivatives of orders $1$ to $4$,
  $
    log tilde(gamma)_(t+h) (x + Delta x) - log tilde(gamma)_t (x)
    = frac(1, 2) Delta x^top (s^+ + s^-) + h partial_t log tilde(gamma)_t (x)
    - frac(1, 12) D_x^3 log tilde(gamma)_t (x)[Delta x, Delta x, Delta x] + R_"trap",
  $
  where $|R_"trap"| <= C (h^2 + h norm(Delta x) + norm(Delta x)^4)$ with a constant $C$ depending on the uniform derivative bounds. The $plus.minus frac(1, 2) Delta x^top (s^+ + s^-)$ terms cancel identically pathwise. In the cubic term, substituting $Delta x = sigma_k L_k epsilon_k + Delta mu_k^+$ yields an odd cubic form in $epsilon_k$ (whose conditional expectation is $0$) plus terms bounded by $O(sigma_k^2 norm(Delta mu_k^+) + norm(Delta mu_k^+)^3) = O(h^(1 + 2/alpha_k))$; likewise $EE[norm(Delta x)^4 | x, tau_k] = O(sigma_k^4) = O(h^(4/alpha_k)) = O(h^2)$, and the cross-term $h Delta x^top nabla partial_t log tilde(gamma)_t (x)$ has expectation $O(h norm(Delta mu_k^+)) = O(h^2)$.

  Second, let $g(y) := v(y, t_k; s_t (y))$. Because $s_(t+h)(x_k) - s_t(x_k) = h beta'(t) nabla (ell - log p_0)(x_k) + O(h^2)$ with bounded derivatives, expanding $v^- - v^+ = (nabla g(x)) Delta x + frac(1, 2) D^2 g(x)[Delta x, Delta x] + h u(x) + O(norm(Delta x)^3 + h norm(Delta x) + h^2)$ (where $u(x)$ is bounded) and multiplying by $frac(h, sigma_k^2) Delta x^top A_k$ gives:
  - from $(nabla g(x)) Delta x$: $h (nabla dot v_t (x)) + h (epsilon_k^top L_k^(-1) (nabla v_t (x)) L_k epsilon_k - nabla dot v_t (x)) + O_p (h^2 / sigma_k)$, whose conditional expectation is $h (nabla dot v_t (x)) + O(h^3 / sigma_k^2) = h (nabla dot v_t (x)) + O(h^(3 - 2/alpha_k))$;
  - from $frac(1, 2) D^2 g(x)[Delta x, Delta x]$: an odd cubic form in $epsilon_k$ of order $O_p (h sigma_k) = O_p (h^(1 + 1/alpha_k))$ with zero expectation plus $O(h^2)$;
  - from $h u(x)$: a linear-in-$epsilon_k$ term of order $O_p (h^2 / sigma_k) = O_p (h^(2 - 1/alpha_k))$ with zero expectation plus $O(h^3 / sigma_k^2) = O(h^(3 - 2/alpha_k))$;
  - from $O(norm(Delta x)^3 + h norm(Delta x) + h^2)$: expectation bounded by $O(h sigma_k^2 + h^2 + h^3 / sigma_k^2) = O(h^(3 - 2/alpha_k))$.

  Third, expanding the remaining drift-norm difference gives
  $
    frac(norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2, 2 sigma_k^2)
    = frac(sigma_k^2, 8)(norm(L_k^top s^+)_2^2 - norm(L_k^top s^-)_2^2)
    + frac(h, 2)((s^+)^top v^+ + (s^-)^top v^-)
    + frac(h^2, 2 sigma_k^2)(norm(L_k^(-1) v^+)_2^2 - norm(L_k^(-1) v^-)_2^2).
  $
  Expanding $s^-$, $v^-$ around $x$ using the bounded derivatives shows the first piece has expectation $O(sigma_k^2 (h + sigma_k^2)) = O(h^(1 + 2/alpha_k))$, the second contributes $h (s^+)^top v^+ + O_p (h sigma_k)$ with expectation $h (s^+)^top v^+ + O(h^2)$, and the third is $O_p (h^2 / sigma_k) = O_p (h^(2 - 1/alpha_k))$ with zero-mean linear-$epsilon_k$ part and expectation $O(h^2 (h + sigma_k^2) / sigma_k^2) = O(h^(3 - 2/alpha_k))$. Collecting all exponents ($3 - 2/alpha_k <= 2 <= 1 + 2/alpha_k$ and $2 - 1/alpha_k <= 1 + 1/alpha_k$ for all $alpha_k in (1, 2]$) establishes both bounds. Note that this expansion holds for fixed $tau_k > 0$ and is not uniform over an uncapped stable law (for which $EE[tau_k] = infinity$ when $alpha_k < 2$).

  For part (2), skew-symmetry holds directly: $tilde(J)_k^top = L_k (V_k U_k^top - U_k V_k^top) L_k^top = -tilde(J)_k$. Because $tilde(J)_k$ is constant in $x$ at step $k$, $nabla dot (tilde(J)_k s_k) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k) equiv 0$ (Frobenius inner product of a skew-symmetric and a symmetric matrix), and $s_k^top tilde(J)_k s_k = -s_k^top tilde(J)_k s_k = 0$, hence $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$.
]

#remark(title: "Effect of Score Taming and Gradient Clipping on Curl Invariance")[
  In the implemented algorithm, radial score taming $tilde(s)_k (x) = psi_k (x) s_k (x)$ with $kappa_"tame" = 0.35$ preserves pointwise orthogonality to the *input* score, $(tilde(J)_k tilde(s)_k)^top s_k = psi_k s_k^top tilde(J)_k s_k equiv 0$, but breaks exact divergence-freeness because $nabla dot (tilde(J)_k tilde(s)_k) = (nabla psi_k)^top (tilde(J)_k s_k) != 0$. Moreover, because target gradients are clipped componentwise to $[-10^4, 10^4]$ before combining with the base score, orthogonality to the *unclipped* bridge score can also fail wherever a target-gradient component saturates. Neither continuous divergence-freeness nor orthogonality makes an Euler step preserve the target distribution; exactness at every finite $K$ is guaranteed solely by Theorem 1.
]

#theorem(title: "Finite-N Unbiasedness of Zhat_N Under Partial WFR Cloning and Antithetic Coupling")[
  Fix a finite, strictly positive target density $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ and a common frozen forward/reverse transport plan $Pi$ satisfying the hypotheses of Theorem 1, and let $lambda_1, dots, lambda_K in [0, 1]$ be a cloning schedule with $lambda_K = 0$ such that each $lambda_k$ is measurable with respect to the pre-cloning filtration $cal(F)_k$ (which includes any schedule frozen in $Pi$). Suppose initial particles $x_0^((1:N))$ have exact marginal law $p_0$, and at each step $k$, transitions $(x_k^((i)), tau_k^((i)))$ conditional on the post-cloning filtration $cal(F)_(k-1)^+$ have exact marginal law $P_k (dif tau_k) M_k (x_k | x_(k-1)^((i)), tau_k)$ (allowing arbitrary inter-particle coupling within each step, including antithetic pairs $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$ on shared $tau_k$). At each step $k$ where $lambda_k > 0$, apply the partial WFR cloning map @eq:wfr using any unbiased resampling scheme satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$ (including systematic resampling). Let
  $
    Zhat_N := exp(sum_(k=1)^K Delta log Zhat_k) dot frac(1, N) sum_(m=1)^N w_K^((m))
  $
  be the resulting normalizing constant estimator. Then partial selection preserves the weighted empirical measure in conditional expectation at every step, and for every finite particle count $N >= 1$ (even $N$ under antithetic coupling),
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
  (At intermediate $lambda_k in (0, 1)$, the realized total weight generally changes; equality holds in conditional expectation.) Next, for any step $k$ and any nonnegative measurable $f_k >= 0$, factoring out $Z_(k-1)^+$ and applying linearity of expectation term-by-term gives
  $
    EE[ Z_(k-1)^+ dot frac(1, N) sum_(m=1)^N w_k^((m)) f_k (x_k^((m))) | cal(F)_(k-1)^+ ]
    = Z_(k-1)^+ dot frac(1, N) sum_(m=1)^N w_(k-1)^(+(m)) EE[ G_k (x_(k-1)^(+(m)), x_k^((m)), tau_k^((m))) f_k (x_k^((m))) | x_(k-1)^(+(m)) ].
  $
  Because $-epsilon_k^((m)) attach(=, t: d) epsilon_k^((m))$ independently of $(tau_k^((m)), cal(F)_(k-1)^+)$, every particle $m$ obeys the exact marginal transition kernel $P_k (dif tau_k) M_k (x_k | x_(k-1)^(+(m)), tau_k)$, and $f_(k-1)(x) := EE[G_k (x, x_k, tau_k) f_k (x_k) | x] >= 0$ is nonnegative measurable by Tonelli's theorem. Starting from $f_K equiv 1$ at $k = K$ (where $lambda_K = 0$) and proceeding backwards to $k = 0$ via the tower property together with Theorem 1 yields $EE[Zhat_N] = Z$ for every finite $N$.
]

#remark(title: "Jensen Bias of Log-Evidence, Consistency, and Two-Phase Freezing")[
  Theorem 3 guarantees strict finite-$N$ unbiasedness for $Zhat_N$ (and unnormalized expectations), not for $log Zhat_N$: by Jensen's inequality, $EE[log Zhat_N] <= log Z$ (allowing $-infinity$ if $log Zhat_N$ is not integrable), with a downward bias governed by weight variance and inter-particle dependence. Consistency of self-normalized expectations as $N -> infinity$ remains conditional on a particle-system law of large numbers, since independent transitions alone do not guarantee one under Theorem 3's arbitrary initial coupling and general unbiased resampling. Freezing the entire transport plan $Pi$ during Phase 1 on planning randomness $omega_"plan"$ and executing without adaptation on independent randomness $omega_"exec" perp omega_"plan"$ prevents adaptive bias from updating future transition kernels and control parameters.
]

= Algorithm and Zero-BPTT Off-Policy Training

We split inference into two strictly separated phases: Phase 1 (planning, consuming only the planning PRNG key $omega_"plan"$) and Phase 2 (execution, consuming only an independent execution key $omega_"exec" perp omega_"plan"$).

During Phase 1, we optimize the control parameters $phi = (W_1, b_1, W_2, b_2, alpha_s, U_(1:K), V_(1:K))$ using zero target samples and zero backpropagation through time (BPTT). Given a pilot rollout trace $(x_(0:K), s_(0:K), log tilde(gamma)_(0:K), tau_(1:K))$ with stop-gradient detachment, we minimize a detached log-variance divergence @richter2020vargrad @nusken2021solving plus a slot-wise whitened displacement-smoothness penalty (set to $0$ when $K = 1$) and $L_2$ weight decay:
$
  cal(L)(phi) = cal(L)_"LV" (phi) + lambda_"curv" EE_("sg"(M_phi))[ frac(1, K - 1) sum_(k=1)^(K-1) norm(L_(k+1)^(-1) Delta mu_(k+1)^+ - L_k^(-1) Delta mu_k^+)_2^2 ] + lambda_"reg" (norm(W_2)_F^2 + norm(U)_F^2 + norm(V)_F^2),
$ <eq:loss>
where $cal(L)_"LV" (phi) = sum_(k=1)^K Var(log G_k^((phi)))$ when partial WFR cloning is active and $frac(1, 2) Var(sum_k log G_k^((phi))) + frac(1, 2) sum_k Var(log G_k^((phi)))$ otherwise, with $lambda_"curv" = 10^(-2)$ and $lambda_"reg" = 10^(-4)$. Because `curv_loss` is computed slot-wise across particle indices without ancestor re-indexing after cloning, it acts as a slot-wise smoothness regularizer during Phase 1 only and does not affect Phase 2 exactness. Each planning iteration runs 4 Adam updates ($"lr" = 2 times 10^(-2)$, $beta_1 = 0.9$, $beta_2 = 0.99$, gradient clipping to $[-5, 5]$) on the detached trace with $kappa_"tame" = 0.35$. Carrying $(ell(x_k), nabla ell(x_k))$ in the scan state requires exactly $K + 1$ target value-and-gradient evaluations per particle per rollout, totaling $N_"plan" T_"plan" (K + 1) + N_"exec" (K + 1) = 51{,}200$ target gradient evaluations across both phases in our default setup.

#algorithm(title: "Two-Phase Adaptive Lévy-Curl Transport")[
  *Input:* Unnormalized strictly positive target $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ (finite $ell(x)$), dimension $d$, step count $K$, bounds $(alpha_1, alpha_"light", alpha_"heavy")$, independent PRNG keys $(omega_"plan", omega_"exec")$. \
  *Phase 1 (Planning, uses $omega_"plan"$ only):* \
  1. *(Optional Laplace preconditioning)* If enabled, compute MAP $mu_"pre"$ via 3-restart BFGS using $omega_"plan"$, form regularized inverse-Hessian Cholesky $L_"pre"$, and operate on whitened density @eq:laplace_precond; otherwise set $(mu_"pre", L_"pre") = (0, I_d)$. Initialize Student-$t_(nu_0)$ base $p_0$, initial grid $beta_k = (k/K)^(1.5)$, initial ramp $alpha_k$ from $alpha_1 = 1.45$ to $alpha_"light" = 2.0$, isotropic $L_k$, $lambda_k = 0$, and zero-output controls $phi$ ($W_2 = 0$, $V = 0$ so $tilde(J)_k = 0$ initially). \
  2. *For* $t = 1$ *to* $T_"plan"$: \
     #h(1.2em) a. Roll out $N_"plan"$ particles along the subordinated bridge on raw target log-densities (aborting if any target log-density is non-finite), recording the detached trace, per-step pre-cloning ESS fractions $"ess"_k$, and energy differences $Delta E_k = ell(x_k) - log p_0 (x_k)$. \
     #h(1.2em) b. Update anisotropic covariance controls $(mu_k, L_k)$ via EMA of Huber-damped weighted covariances with early eigen-boost. \
     #h(1.2em) c. *If* $t <= T_"plan" / 2$: calibrate the $1.25 times$-inflated base $(mu_0, L_0, nu_0)$ and subordinator cap $tau_max$ from tempered pilot weights, re-space $beta_(1:K-1)$ via empirical Fisher-Rao inversion, and update $alpha_(1:K)$ via @eq:alpha_diag and @eq:alpha_sched. \
     #h(1.2em) d. Update proportional partial WFR schedule $lambda_k in [0, 0.75]$ via @eq:prop_wfr (with $0.5/0.5$ EMA and re-thresholding after midpoint freeze, and $lambda_K = 0$). \
     #h(1.2em) e. Run 4 zero-BPTT Adam updates on $phi$ minimizing @eq:loss on the detached trace. \
  3. Freeze the immutable transport plan $Pi = (mu_"pre", L_"pre", mu_0, L_0, nu_0, tau_max, beta_(0:K), alpha_(1:K), L_(1:K), mu_(1:K), lambda_(1:K), phi)$. \
  *Phase 2 (Execution, uses $omega_"exec"$ only):* \
  4. Run one compiled rollout of $N_"exec"$ antithetically paired particles under the frozen plan $Pi$ on raw unclipped target log-densities with fresh key $omega_"exec"$ and zero adaptation, raising an error if any target log-density is non-finite, and map terminal draws $x_K = mu_"pre" + L_"pre" z_K$. \
  5. *Return* particles $x_K$, normalized log-weights $log w_K$, log-evidence estimate $log Zhat_N$ (with $EE[Zhat_N] = Z$), initial-ancestor survival, and diagnostics.
]

= Experiments

== Benchmark Setup and Ablation Design

We evaluate Lévy-Curl Transport on five normalized 10-dimensional analytical targets ($log Z = 0$, each strictly positive on $RR^(10)$) with exact reference samplers:
- `student_t_10d`: 10D multivariate Student-$t$ ($nu = 2.5$, AR(1) correlation $rho = 0.5$);
- `student_t_mix_10d`: four-mode asymmetric 10D Student-$t$ mixture with centers $(plus.minus 4, plus.minus 4, 0, dots, 0)$, weights $(0.15, 0.25, 0.35, 0.25)$, $nu = 1.5$ (finite first moment, infinite variance), and scale $0.8$;
- `gmm_4mode_10d`: four-mode asymmetric 10D Gaussian mixture with the same centers and weights and isotropic $sigma = 0.6$;
- `rosenbrock_10d`: five independent 2D banana pairs $x_(2j-1) ~ Normal(1, 1)$, $x_(2j) | x_(2j-1) ~ Normal(x_(2j-1)^2, 1/25)$ for $j = 1, dots, 5$;
- `neals_funnel_10d`: 10D hierarchical funnel with $v ~ Normal(0, 3^2)$ and $x_j | v ~ Normal(0, e^v)$ for $j = 1, dots, 9$.

All runs use $K = 24$ steps, $N_"plan" = 128$ over 8 planning iterations, $N_"exec" = 1024$ execution particles, and 4 independent seeds per target in float64 on CPU (`cpu:0`, JAX `0.12.1`). Across all 160 execution runs ($4{,}096{,}000$ target evaluations), zero non-finite target log-densities occurred (`n_nonfinite_lp = 0`), while the proposal gradient safeguard activated $14{,}884$ times (primarily on Rosenbrock and Neal's funnel; $0$ times on Student-$t$, Student-$t$ Mix, and GMM). To separate the adaptive scheduling/base package from dynamic subordination and curl gauges, we evaluate 8 configurations:

- *Four base-to-fixed variants:* `Gaussian Bridge` (internal baseline: $Normal(0, 1.6^2 I_d)$, $alpha = 2.0$, fixed $beta_k = (k/K)^(1.5)$, anisotropic covariance control, 24-unit neural drift, no curl, no WFR), `Lévy Only` (Student-$t$ base $nu_0 = 2.5$, constant $alpha = 1.75$, $tau_"cap" = 8.0$), `Lévy + Curl` (adds $r = 6$ skew-symmetric curl gauge), and `Fixed Lévy-Curl + WFR` (adds binary partial WFR cloning with $rho_"ESS" = 0.50$, $lambda_0 = 0.50$).
- *Four matched adaptive controls ($2 times 2$ cross):* all share the exact same adaptive Student-$t$ base calibration ($1.25 times$ scale inflation, adapted $nu_0, tau_max$), Fisher-Rao $beta_k$ re-spacing, antithetic pairing, and proportional partial WFR cloning ($rho_"ESS" = 0.65$, $lambda_max = 0.75$), crossing Gaussian noise ($alpha equiv 2.0$) vs. dynamic Lévy subordination ($alpha_1 = 1.45$, $alpha_"light" = 2.0$, $alpha_"heavy" = 1.65$) with curl gauge off vs. on: `Adapt. Gauss (No Curl)`, `Adapt. Gauss + Curl`, `Adapt. Lévy (No Curl)`, and `Adaptive Lévy-Curl + WFR`.

We score weighted empirical measures directly using: terminal ESS percentage, initial-ancestor survival percentage (`Anc. %`), $log Z$ RMSE and bias against $log Z = 0$, exact weighted 1-Sliced Wasserstein Distance (`1-SWD`, 64 projections) against 1,024 exact draws (compared against independent exact-vs-exact 1-SWD baselines of $0.152 plus.minus 0.029$ on `student_t_10d`, $0.375 plus.minus 0.058$ on `student_t_mix_10d`, $0.080 plus.minus 0.015$ on `gmm_4mode_10d`, $0.102 plus.minus 0.013$ on `rosenbrock_10d`, and $0.745 plus.minus 0.091$ on `neals_funnel_10d`), weighted posterior-responsibility mode-mass TVD $frac(1, 2) sum_j |sum_i w_i r_j (x_i) - pi_j|$ (for which the population mean responsibility $EE_pi [r_j (X)]$ equals the mixture coefficient $pi_j$ identically even when mixture components overlap, whereas the finite-sample TVD has positive expectation in general), and validated PSIS Pareto $khat$ @vehtari2024pareto matching BlackJAX `psis_weights` tail selection (using the Zhang-Stephens empirical Bayes grid on tail exceedances without modifying the lower-quartile scale and empirical Bayes prior shrinkage toward $0.5$, reporting failed fits separately rather than inserting numeric sentinels).

== Results and Ablation Analysis

@tab:ablation reports the 8-variant study across all five targets, and @tab:multimodal details responsibility mode-mass TVD and matched post-JIT CPU wall time (seeds 1 to 3) on both multimodal targets. @fig:ess, @fig:khat, and @fig:frontier visualize terminal ESS, terminal Pareto $khat$, and the relationship between terminal diagnostics and multi-step evidence error across all 160 runs.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Eight-variant ablation and matched $2 times 2$ adaptive control cross across five 10D targets ($K = 24$, $N = 1024$, 4 seeds, unclipped target potential; ESS, 1-SWD, and terminal Pareto $khat$ report mean $plus.minus$ SD; `Anc. (%)` is mean initial-ancestor survival). True $log Z = 0$ for all targets.],
) <tab:ablation>

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal Effective Sample Size (%) across all five 10D targets ($K = 24, N = 1024$). Adaptive Lévy-Curl + WFR raises terminal ESS by $1.5 times$ to $68 times$ over the internal Gaussian bridge baseline.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_pareto_khat.svg", width: 96%),
  caption: [Mean terminal Pareto $khat$ (validated PSIS estimator matching BlackJAX `psis_weights`) across all five targets relative to the single-step IS sample-size rule $khat = 0.67$ at $N = 1024$ @vehtari2024pareto. No single-step IS cutoff validates a correlated, repeatedly cloned population.],
) <fig:khat>

#figure(
  image("../results/figures/fig3_reliability_frontier.svg", width: 96%),
  caption: [Terminal ESS vs. terminal Pareto $khat$ across all 160 runs (8 variants $times$ 5 targets $times$ 4 seeds), colored by single-run $|log Zhat_N|$ error. Red points to the left of $khat = 0.67$ show directly that low terminal $khat$ and high terminal ESS coexist with large individual log-evidence errors when cloning is frequent.],
) <fig:frontier>

#figure(
  include "../results/tables/multimodal_tvd.typ",
  caption: [Multimodal accuracy (weighted posterior-responsibility Mode TVD and weighted 1-SWD), terminal weight diagnostics, and matched post-JIT combined planning-plus-execution CPU wall time (mean over seeds 1 to 3) on `student_t_mix_10d` ($nu = 1.5$) and `gmm_4mode_10d`. Seed 0 of `Gaussian Bridge` recorded first-call elapsed times of $6.67$ s and $10.59$ s (including XLA compilation and inference) and is excluded uniformly from `Post-JIT (s)` for all variants.],
) <tab:multimodal>

Five findings stand out from the unclipped 8-variant study:

1. *What the matched $2 times 2$ adaptive cross separates.* Comparing the four adaptive variants against the four non-adaptive variants shows that the adaptive Student-$t$ base, Fisher-Rao $beta_k$ grid, antithetic pairing, and proportional WFR package drives the dominant improvement over non-adaptive bridges: on `gmm_4mode_10d`, all four adaptive variants cut $log Z$ RMSE from $0.553$ (`Gaussian Bridge`) and $1.491$ (`Fixed Lévy-Curl + WFR`) to $0.202$--$0.305$ and Mode TVD to $0.092$--$0.123$; on `rosenbrock_10d`, all four cut $log Z$ RMSE from $5.213$ (`Gaussian Bridge`) and $3.408$ (`Fixed`) to $1.978$--$2.331$. Within the adaptive cross, dynamic $alpha_k$ subordination and curl gauges show clear target-dependent trade-offs rather than uniform dominance:
   - On `student_t_10d`, adding curl improves $log Z$ RMSE under both Gaussian ($0.110 -> 0.069$) and Lévy ($0.102 -> 0.072$) noise, with `Adapt. Gauss + Curl` and `Adaptive Lévy-Curl + WFR` matching closely on 1-SWD ($0.13$ and $0.15$, right at the $0.152$ exact-vs-exact baseline).
   - On `student_t_mix_10d` ($nu = 1.5$), `Adapt. Gauss (No Curl)` achieves the lowest $log Z$ RMSE ($0.119$, 1-SWD $0.96$), whereas `Adaptive Lévy-Curl + WFR` achieves the lowest 1-SWD among adaptive variants ($0.72$ vs. $0.96$--$0.97$ for adaptive Gaussian controls; exact baseline $0.375$) alongside $0.144$ $log Z$ RMSE (a $47%$ reduction vs. $0.273$ for `Gaussian Bridge`, winning $3/4$ paired seeds against both `Gaussian Bridge` and `Adapt. Gauss + Curl`).
   - On `gmm_4mode_10d`, `Adapt. Gauss + Curl` achieves the best $log Z$ RMSE ($0.202$, beating `Adaptive Lévy-Curl + WFR` at $0.305$ on $4/4$ paired seeds, mean paired $|log Zhat|$ difference $+0.115 plus.minus 0.058$) while both tie on 1-SWD ($0.24$) and nearly tie on Mode TVD ($0.092$ vs. $0.098$).
   - On `rosenbrock_10d`, `Adapt. Gauss (No Curl)` achieves the lowest $log Z$ RMSE ($1.978$), while `Adaptive Lévy-Curl + WFR` ($2.252$) beats `Fixed Lévy-Curl + WFR` ($3.408$) on $4/4$ paired seeds (mean paired difference $-1.207 plus.minus 1.373$) and splits $2/4$ paired seeds with both `Adapt. Gauss + Curl` ($2.331$) and `Adapt. Lévy (No Curl)` ($2.254$).
   - On `neals_funnel_10d`, `Fixed Lévy-Curl + WFR` achieves the lowest $log Z$ RMSE ($0.402$, ancestor survival $26.2%$), whereas all four adaptive variants suffer larger evidence RMSE ($1.015$--$1.774$) with lower ancestor survival ($8.5%$--$13.0%$), though within the adaptive Lévy pair adding curl improves RMSE from $1.774$ to $1.109$ ($4/4$ paired wins, mean paired difference $-0.812 plus.minus 0.451$).

2. *Genealogy, pre-clone diagnostics, and the terminal $khat$ caveat.* Partial cloning carries $(1 - lambda_k) log w$ down the selected ancestry rather than erasing all prior history, so terminal weights retain attenuated pre-clone history whenever $lambda_k < 1$ while shifting earlier path-weight variance into the evidence accumulator and particle genealogy. For `Adaptive Lévy-Curl + WFR`, active cloning steps average $11.8$ (`student_t_10d`), $15.2$ (`student_t_mix_10d`), $20.5$ (`gmm_4mode_10d`), $22.8$ (`rosenbrock_10d`), and $22.0$ (`neals_funnel_10d`). Initial-ancestor survival drops to $6.7%$ on `rosenbrock_10d` (mean minimum pre-clone ESS $5.5%$, mean max pre-clone step $khat = 0.88$) and $8.5%$ on `neals_funnel_10d` (min pre-clone ESS $15.6%$, max pre-clone $khat = 0.62$). Consequently, even when mean terminal $khat$ sits at or below the nominal single-step IS rule ($1 - 1 / log_(10)(1024) approx 0.668$ at $N = 1024$; individual seeds still cross $0.668$ on `student_t_mix_10d` at $0.686$, `rosenbrock_10d` at $0.876$, and `neals_funnel_10d` at $0.687$), multi-step evidence bias persists ($-2.153$ nats on Rosenbrock, $-0.543$ nats on Neal's funnel), as shown directly by the red points at low $khat$ in @fig:frontier.

3. *Paired uncertainty on the primary endpoint.* Because 4-seed RMSE can mask seed-to-seed variability, we report paired per-seed $|log Zhat|$ comparisons for `Adaptive Lévy-Curl + WFR`: it wins $4/4$ seeds vs. `Gaussian Bridge` on `student_t_10d` (mean paired difference $-0.055 plus.minus 0.039$) and $3/4$ seeds on each of the other four targets ($-0.135 plus.minus 0.144$ on `student_t_mix_10d`, $-0.211 plus.minus 0.266$ on `gmm_4mode_10d`, $-2.383 plus.minus 3.566$ on `rosenbrock_10d`, and $-0.092 plus.minus 0.781$ on `neals_funnel_10d`). Against `Fixed Lévy-Curl + WFR`, it wins $4/4$ on `rosenbrock_10d` and $3/4$ on `gmm_4mode_10d`, splits $2/4$ on `student_t_10d`, and wins only $1/4$ on `student_t_mix_10d` and `neals_funnel_10d`.

4. *Automatic schedule adaptation and matched post-JIT timing.* Without target-specific tuning, Phase 1 sets mean terminal $alpha_K = 1.677$ on `student_t_10d`, $1.673$ on `student_t_mix_10d`, $1.986$ on `gmm_4mode_10d` (two seeds reaching exact Gaussian $2.0$ and two finishing at $1.989$ and $1.956$), $2.000$ on `rosenbrock_10d` (all four seeds), and $1.758$ on `neals_funnel_10d`. Fisher-Rao re-spacing shifts $beta_(K/2)$ from $0.354$ to $0.486$--$0.548$ on the Student-$t$ targets and to $0.269$--$0.301$ on GMM and Rosenbrock. Across all five targets, matched post-JIT combined Phase 1 + Phase 2 CPU wall time (seeds 1 to 3) is $0.27$--$0.76$ s for `Gaussian Bridge` and $0.32$--$0.69$ s for `Adaptive Lévy-Curl + WFR` ($0.69$ s on `student_t_mix_10d` and $0.35$ s on `gmm_4mode_10d` vs. $0.32$ s and $0.76$ s for `Gaussian Bridge`, whose seed 0 recorded $6.67$ s and $10.59$ s first-call elapsed times including XLA compilation and inference).

5. *Uncalibrated fixed-schedule configurations.* Comparing the uncalibrated fixed-$alpha = 1.75$ configurations (`Lévy Only` and `Lévy + Curl`) against the WFR and adaptive configurations shows that the uncalibrated non-cloning variants suffer severe weight concentration on `gmm_4mode_10d` and `rosenbrock_10d` (terminal ESS $0.1%$--$0.4%$, with Rosenbrock terminal Pareto $khat = 6.86$ for `Lévy Only` and $7.73$ for `Lévy + Curl`), whereas the full adaptive + proportional WFR configurations raise terminal ESS by $1.5 times$ to $68 times$ over `Gaussian Bridge` (a configuration-level contrast that does not isolate jumps or pruning individually).

== Heavy-Tailed, Anisotropy, and Curl-Isolation Stress Suite

To sharpen the separation between heavy-tailed base distributions, dynamic $alpha_k < 2$ subordination, and the skew-symmetric curl gauge at $K = 24, N = 1024$ (4 seeds), we add a four-target 10D stress suite (each normalized with exact $log Z = 0$ and exact ground-truth samplers):
- `cauchy_shifted_10d`: 10D shifted anisotropic Multivariate Cauchy ($nu = 1.0$, infinite mean and variance, location $(3.5, -3.5, 2.5, -2.5, 1.5, -1.5, 0, 0, 0, 0)$, diagonal scales $0.5$ to $2.0$);
- `student_t_far6_10d`: four-mode asymmetric 10D Student-$t$ ($nu = 1.5$, scale $0.8$) mixture with wider barrier separation at $(plus.minus 6, plus.minus 6, 0, dots, 0)$ and weights $(0.15, 0.25, 0.35, 0.25)$;
- `aniso_rot_gauss_10d`: 10D rotated Gaussian with condition number $kappa = 400$ (eigenvalues geometrically spaced on $[1/20, 20]$);
- `twisted_banana_10d`: 10D Haario-style curved banana ($x_0 ~ Normal(0, 4^2)$, $x_1 | x_0 ~ Normal(0.08(x_0^2 - 16), 0.35^2)$, $x_j | x_0 ~ Normal(0.04(-1)^j (x_0^2 - 16), 0.5^2)$ for $j >= 2$).

We compare six methods over 4 seeds: an uncalibrated origin-centered `Full-Gaussian + WFR` baseline (Gaussian base $Normal(0, 1.6^2 I_d)$, $alpha_k equiv 2$, curl on, Fisher-Rao $beta_k$, antithetic pairing, proportional WFR), the strictly matched $2 times 2$ calibrated Student-$t$-base factorial cross (`t-Base Gauss (No Curl)`, `t-Base Gauss + Curl`, `Adapt. Lévy (No Curl)`, `Adaptive Lévy-Curl + WFR`), and weighted 4-seed `BlackJAX SMC` ($N = 512$, 5 RWMH steps per temperature, target ESS $0.75$). @tab:stress and @fig:stress summarize all 96 runs.

#figure(
  include "../results/tables/stress_suite.typ",
  caption: [Four-seed ($K = 24, N = 1024$ for bridges; $N = 512$ for weighted BlackJAX SMC) heavy-tail, anisotropy, and curl-isolation stress suite across four normalized 10D targets ($log Z = 0$). Exact-vs-exact finite-sample 1-SWD reference diagnostics (comparing $1{,}024$-draw clouds; note that Cauchy has infinite population first moment, so its 1-SWD is strictly a finite-sample diagnostic) are $4.674 plus.minus 1.323$ (`cauchy_shifted_10d`), $0.396 plus.minus 0.056$ (`student_t_far6_10d`), $0.093 plus.minus 0.008$ (`aniso_rot_gauss_10d`), and $0.075 plus.minus 0.005$ (`twisted_banana_10d`).],
) <tab:stress>

#figure(
  image("../results/figures/fig4_stress_suite.svg", width: 96%),
  caption: [Four-seed $log Z$ RMSE across the heavy-tailed, separated-mode, anisotropic, and curved-ridge stress targets. Heavy-tailed Student-$t$ bases dominate on shifted Cauchy and far-separated Student-$t$ mixtures, while dynamic $alpha_k < 2$ subordination and the skew-symmetric curl gauge each deliver $4/4$ paired wins over the matched Gaussian no-curl control on strongly anisotropic rotated Gaussian ($kappa = 400$).],
) <fig:stress>

Four clear findings emerge from @tab:stress and @fig:stress:

1. *Calibrated Student-$t$ base package vs. origin-centered Full-Gaussian and BlackJAX SMC (`cauchy_shifted_10d` and `student_t_far6_10d`).* On shifted anisotropic 10D Cauchy ($nu = 1.0$), the four calibrated Student-$t$-base configurations achieve $log Z$ RMSE $0.077$--$0.152$ (`Adaptive Lévy-Curl + WFR` at $0.144$, bias $-0.030$, cutting RMSE vs. uncalibrated `Full-Gaussian + WFR` at $0.360$ with $4/4$ paired wins, diff $-0.205 plus.minus 0.084$, and vs. `BlackJAX SMC` at $1.355$ with $4/4$ paired wins, diff $-1.017 plus.minus 0.831$). Crossing against the matched Student-$t$-base Gaussian controls isolates the mechanism honestly: `t-Base Gauss (No Curl)` achieves $0.077$ RMSE (finite-sample 1-SWD $5.14 plus.minus 1.00$), showing that on shifted Cauchy the calibrated Student-$t$ base package (combining location/scale adaptation and heavy tails) drives the dominant RMSE gain over origin-centered Full-Gaussian, while dynamic $alpha_k < 2$ further reduces bias ($-0.117 -> -0.030$ with curl) at comparable RMSE ($0.144$ vs. $0.133$). On `student_t_far6_10d` ($plus.minus 6$ separation), `Adaptive Lévy-Curl + WFR` cuts RMSE by $4.0 times$ vs. `BlackJAX SMC` ($0.342$ vs. $1.376$, $3/4$ paired wins), 1-SWD by $2.0 times$ ($0.93$ vs. $1.85$), and Mode TVD by $2.5 times$ ($0.151$ vs. $0.377$), achieving the highest bridge ESS ($30.9%$) and lowest terminal $khat$ ($0.57$), while `t-Base Gauss + Curl` attains the lowest RMSE ($0.216$) and TVD ($0.147$).
2. *Decisive multi-scale isolation of both dynamic $alpha_k < 2$ and curl (`aniso_rot_gauss_10d`, $kappa = 400$).* On the strongly anisotropic rotated Gaussian, starting from the matched `t-Base Gauss (No Curl)` control (RMSE $0.196$, 1-SWD $0.23 plus.minus 0.11$), enabling dynamic $alpha_k < 2$ subordination alone (`Adapt. Lévy (No Curl)`) cuts $log Z$ RMSE by $3.4 times$ to $0.057$ ($4/4$ paired wins, diff $-0.126 plus.minus 0.108$, 1-SWD $0.18 plus.minus 0.06$), and enabling the skew-symmetric curl gauge alone (`t-Base Gauss + Curl`) cuts RMSE by $2.5 times$ to $0.077$ ($4/4$ paired wins, diff $-0.098 plus.minus 0.088$, 1-SWD $0.17 plus.minus 0.06$). Both decisively outperform `Full-Gaussian + WFR` ($0.337$) and `BlackJAX SMC` ($0.420$, 1-SWD $1.00 plus.minus 0.44$). However, combining both (`Adaptive Lévy-Curl + WFR`, RMSE $0.212$) increases variance relative to either alone ($1/4$ paired wins vs. `Adapt. Lévy (No Curl)`), demonstrating that multi-scale $alpha_k < 2$ step-size diversity and skew-symmetric curl act as substitutes rather than additive complements on this target.
3. *Honest curved-ridge boundary (`twisted_banana_10d`).* On the light-tailed curved banana, `Full-Gaussian + WFR` attains the lowest RMSE ($0.440$, 1-SWD $0.53 plus.minus 0.06$). All Student-$t$ and Lévy bridge variants incur higher RMSE ($0.721$--$1.383$, still outperforming `BlackJAX SMC` at $1.473$), and enabling curl under Lévy noise wins $3/4$ paired seeds with lower bias ($-0.851$ vs. $-1.176$) while one outlier seed raises RMSE ($1.305 -> 1.383$); under Gaussian noise, curl degrades RMSE ($0.721 -> 1.185$, $1/4$ wins).
4. *Why conditional-on-$tau_k$ jumps trade weight variance against exploration.* Because @eq:logg evaluates the discrete Girsanov ratio conditionally on each realized subordinator $tau_k$, large jumps incur $O(sigma_k^3)$ Langevin discretization variance. Consequently, dynamic $alpha_k < 2$ excels on the strongly anisotropic rotated Gaussian (`aniso_rot_gauss_10d`) and improves terminal ESS and tail $khat$ on `student_t_far6_10d` (while on `eight_schools_noncentered` below, `Laplace + Lévy-Curl` changes both noise and curl jointly relative to `Laplace + Adapt. Gauss`), whereas a calibrated Student-$t$ base with Gaussian transitions ($alpha_k equiv 2$) often achieves lower $log Z$ variance on well-covered unimodal heavy-tailed targets.

== Multi-Seed External Comparison and `posteriordb` Validation

We run a 4-seed external comparison (`seeds = 0, 1, 2, 3`) evaluating Adaptive Lévy-Curl Transport ($K = 24$, $N = 1024$, $51{,}200$ rollout target value-and-gradient evaluations, excluding optional BFGS and Hessian evaluations when Laplace preconditioning is enabled) alongside BlackJAX Adaptive Tempered SMC ($N = 512$ particles, 5 gradient-free RWMH steps per temperature, target ESS $0.75$, isotropic Gaussian prior $Normal(0, 2.5^2 I_d)$, evaluated using its *weighted* terminal empirical measure after verifying $beta_"final" = 1.0$) @delmoral2006sequential @chopin2020introduction and BlackJAX Window-Adapted NUTS (4 parallel chains, 300 warmup and 400 sampling steps per chain). We evaluate four 10D analytical targets (`student_t_10d`, `student_t_mix_10d`, `gmm_4mode_10d`, and `neals_funnel_10d`, true $log Z = 0$) and three domain-matched `posteriordb` posteriors (`low_dim_gauss_mix`, $d = 5$; `eight_schools_noncentered`, $d = 10$; and `blr`, $d = 6$). On the three `posteriordb` models, we additionally evaluate Frozen Phase-1 Laplace affine preconditioning across three matched 4-seed controls: $K = 0$ Laplace Student-$t_5$ importance sampling (`Laplace t5 IS`), `Laplace + Adapt. Gauss` ($alpha_k equiv 2.0$, curl off), and `Laplace + Lévy-Curl` (dynamic $alpha_k$, curl on), reported jointly in @tab:sota_pdb and detailed with bias in @tab:laplace_pdb. For the `posteriordb` models, we score weighted draws against `posteriordb` reference posterior means $mu_j^"ref"$ and standard deviations $sigma_j^"ref"$ via $"RMS " z = sqrt(frac(1, d) sum_(j=1)^d ((hat(mu)_j - mu_j^"ref") / sigma_j^"ref")^2)$ and $"SD err" = sqrt(frac(1, d) sum_(j=1)^d ((hat(sigma)_j - sigma_j^"ref") / sigma_j^"ref")^2)$.

*Exact 1D quadrature evidence references and normalizing-constant convention.* For `eight_schools_noncentered` and `blr`, marginalizing the linear-Gaussian parameters reduces $Z$ to a 1D integral over the positive scale parameter. Using `scipy.integrate.quad` (tolerance $10^(-12)$) under the exact shipped JAX log-densities, we obtain reference values $log Z = -32.004495$ (`eight_schools_noncentered`) and $log Z = -195.660736$ (`blr`). Note the normalizing-constant convention of the shipped JAX ports: the positive-scale priors evaluate full `Cauchy(0, 5)` and `Normal(0, 10^2)` densities on $(0, infinity)$ (omitting the factor of $2$ relative to normalized half-distributions), and `low_dim_gauss_mix` omits the `Beta(5, 5)` normalizing constant; all samplers evaluate these exact functions.

*Budget and kernel scope note.* While all entries in @tab:sota_pdb now report 4-seed means $plus.minus$ SD and 4-seed $log Z$ RMSE, Adaptive Lévy-Curl uses gradient-informed transitions at $N = 1024$ whereas BlackJAX Adaptive SMC uses gradient-free RWMH transitions at $N = 512$ with adaptive step count; @tab:laplace_pdb and @tab:stress provide strictly budget- and kernel-matched bridge controls.

#figure(
  include "../results/tables/sota_posteriordb.typ",
  caption: [Four-seed external comparison of origin-centered Adaptive Lévy-Curl Transport ($K = 24, N = 1024$), Frozen Phase-1 Laplace-preconditioned controls (`Laplace t5 IS`, `Laplace + Adapt. Gauss`, `Laplace + Lévy-Curl`), weighted gradient-free RWMH BlackJAX Adaptive Tempered SMC ($N = 512$, completed to $beta = 1$), and BlackJAX Window-Adapted NUTS. Top four targets report 4-seed mean $plus.minus$ SD weighted 1-SWD, responsibility Mode TVD, and $log Z$ RMSE against exact $log Z = 0$. Bottom three `posteriordb` models report 4-seed mean $plus.minus$ SD weighted `RMS z`, `SD err`, and mean $log Zhat_N$ with 4-seed RMSE against exact 1D quadrature in parentheses for `eight_schools_nc` ($-32.004$) and `blr` ($-195.661$) and mean $plus.minus$ SD for `low_dim_gauss_mix`.],
) <tab:sota_pdb>

#figure(
  include "../results/tables/laplace_posteriordb.typ",
  caption: [Four-seed ($N_"exec" = 1024$) comparison of Frozen Phase-1 Laplace affine preconditioning across `posteriordb` models: $K = 0$ Laplace $t_5$ importance sampling vs. $K = 24$ whitened adaptive bridges (`Laplace + Adapt. Gauss` and `Laplace + Lévy-Curl`). Columns report $log Z$ RMSE and bias against exact 1D quadrature (`blr`: $-195.661$, `eight_schools_nc`: $-32.004$; mean $plus.minus$ SD for `low_dim_gauss_mix`), mean terminal ESS, Pareto $khat$, `RMS z`, and `SD err`.],
) <tab:laplace_pdb>

Five observations emerge from @tab:sota_pdb and @tab:laplace_pdb:

1. *Heavy-tailed and multimodal analytical targets (4 seeds).* On `gmm_4mode_10d`, Adaptive Lévy-Curl achieves 1-SWD $0.24 plus.minus 0.09$, Mode TVD $0.098 plus.minus 0.040$, and $log Z$ RMSE $0.305$ ($khat = 0.41$, ESS $38%$). Per-chain mode occupancy confirms that all 16 BlackJAX NUTS chains across all 4 seeds stayed 100% trapped in single modes ($400/400$ draws per chain; mean $Rhat = 7.36$, TVD $0.269 plus.minus 0.112$, 1-SWD $0.59 plus.minus 0.29$), while weighted RWMH BlackJAX SMC incurs $log Z$ RMSE $2.133$ ($7.0 times$ worse), 1-SWD $1.04 plus.minus 0.26$, and TVD $0.464 plus.minus 0.163$. On `student_t_mix_10d` ($nu = 1.5$), heavy tails allow NUTS chains to traverse all four modes ($Rhat = 1.02$, 1-SWD $0.51 plus.minus 0.06$, TVD $0.085 plus.minus 0.028$); Adaptive Lévy-Curl obtains 1-SWD $0.72 plus.minus 0.30$, TVD $0.147 plus.minus 0.051$, and $log Z$ RMSE $0.144$ ($khat = 0.61$, ESS $21%$), cutting RMSE by $6.4 times$ vs. weighted SMC ($0.921$, 1-SWD $1.20 plus.minus 0.35$, TVD $0.287 plus.minus 0.214$). On `student_t_10d`, Adaptive Lévy-Curl matches NUTS on 1-SWD ($0.15 plus.minus 0.01$ vs. $0.15 plus.minus 0.01$) with $log Z$ RMSE $0.072$ ($12.3 times$ lower than SMC's $0.888$, 1-SWD $0.54 plus.minus 0.17$). On `neals_funnel_10d`, Adaptive Lévy-Curl trails both weighted SMC and NUTS (1-SWD $5.35 plus.minus 2.08$, $log Z$ RMSE $1.109$ vs. $1.89 plus.minus 0.03$ and $0.896$ for SMC and $1.00 plus.minus 0.09$ for NUTS with 23 total divergences across 4 seeds), despite reporting mean $khat = 0.27$ under heavy cloning.
2. *Frozen Laplace preconditioning resolves the sharply concentrated `blr` scale mismatch (4 seeds).* On `blr`, the posterior has $sigma_j in [0.001, 0.077]$ with $ell(0) = -653{,}514$, so both origin-centered bridges fail severely across all 4 seeds (`Adaptive Lévy-Curl`: RMS $z = 75.1 plus.minus 3.1$, $log Zhat_N = -452.0$, 4-seed RMSE $256.5$ nats, flagged directly by $khat = 4.34$; weighted BlackJAX SMC: RMS $z = 91.9 plus.minus 9.3$, RMSE $248.2$ nats). Enabling Frozen Phase-1 Laplace preconditioning (note that the tested origin-centered configuration uses base scale $1.6$ and $nu_0 = 2.5$ while the preconditioned configuration uses $1.25$ and $nu_0 = 3.0$) reduces `Laplace + Lévy-Curl`'s 4-seed RMSE on `blr` from $256.5$ to $0.108$ nats (@tab:laplace_pdb: bias $+0.027$, ESS $74.6%$, $khat = 0.14$, RMS $z = 0.062 plus.minus 0.050$, SD err $0.045 plus.minus 0.024$). On `low_dim_gauss_mix` (whose posterior scales $0.015$--$0.055$ also sit below origin-centered floors, and for which no quadrature reference $log Z$ is computed), preconditioning stabilizes $log Zhat_N$ from the origin-centered 4-seed mean $-2227.70 plus.minus 206.20$ to $-2123.49 plus.minus 0.04$ while cutting RMS $z$ from $21.6 plus.minus 42.2$ to $0.040 plus.minus 0.024$ (SD err $0.037 plus.minus 0.025$, ESS $55.3%$, $khat = 0.09$, vs. BlackJAX SMC at RMS $z = 0.476 plus.minus 0.303$, $log Z = -2125.82 plus.minus 1.38$). As an honest control caveat, because `blr` and `low_dim_gauss_mix` are locally nearly Gaussian around their MAP modes, $K = 0$ `Laplace t5 IS` alone achieves $0.015$ RMSE on `blr` (ESS $73.0%$, $khat = -0.68$) and $83.0%$ ESS on `low_dim_gauss_mix`, and `Laplace + Adapt. Gauss` achieves $0.057$ RMSE on `blr`.
3. *Why the transport bridge is still necessary: non-Gaussian `eight_schools_noncentered`.* On the non-Gaussian hierarchical posterior `eight_schools_noncentered` (exact $log Z = -32.004$), $K = 0$ `Laplace t5 IS` collapses across all 4 seeds (ESS $0.8%$, $khat = 1.22$, $log Z$ RMSE $0.857$, RMS $z = 0.352 plus.minus 0.116$, SD err $0.168 plus.minus 0.058$). Adding the $K = 24$ bridge restores high terminal ESS, and `Laplace + Lévy-Curl` attains the lowest observed 4-seed $log Z$ RMSE ($0.474$, bias $-0.352$, ESS $39.6%$, terminal $khat = 0.11$, RMS $z = 0.128 plus.minus 0.040$, SD err $0.100 plus.minus 0.035$) compared with $K = 0$ `Laplace t5 IS` ($0.857$), `BlackJAX SMC` ($1.056$, RMS $z = 0.490 plus.minus 0.157$), origin-centered `Adaptive Lévy-Curl` ($1.163$), and `Laplace + Adapt. Gauss` ($1.359$, bias $-0.887$, RMS $z = 0.156 plus.minus 0.073$; note that seed 1 drives $92.8%$ of `Laplace + Adapt. Gauss`'s squared error, that the two bridges also differ in curl, and that terminal $khat$ remains subject to our cloning caveat). NUTS remains most accurate on posterior moments (RMS $z = 0.023 plus.minus 0.009$, SD err $0.036 plus.minus 0.009$, 3 total divergences) when normalizing constants are not needed.
4. *Consistency check for finite-$K$, finite-$N$ unbiasedness under Laplace preconditioning.* Freezing Phase 1 (both Laplace preconditioning and bridge planning) once on `blr` and executing 64 independent Phase-2 replicates at small $N = 64$ yields $overline(Zhat / Z) = 1.0570 plus.minus 0.0582$ ($z = 0.98$, $|log overline(Zhat) - log Z| = 0.0554$ nats, single-run RMSE $0.341$ nats), consistent with Theorems 1 and 3 for this frozen plan (exact unbiasedness rests on the proof).
5. *Scope of archived GPU wall-clock check.* An auxiliary historical timing run on `cuda:0` (`papers/results/colab_walltime_bench.json`, 3 seeds, using `base_scale = 1.8`, `tau_cap = 15`, and $N_"plan" = 256$ for $76{,}800$ target gradient evaluations) recorded $1.23$ s and $1.29$ s end-to-end for Adaptive Lévy-Curl on `student_t_10d` and `gmm_4mode_10d` vs. $4.12$ s and $4.37$ s for BlackJAX SMC ($N = 512$). Because that historical driver started its Phase 2 timer before synchronizing the Phase 1 plan and recreated SMC step closures per seed, those numbers should be read strictly as historical end-to-end timing checks under those settings rather than an isolated Phase 2 or compilation-free GPU comparison.

= Conclusion

Adaptive Lévy-Curl Transport combines optional frozen Phase-1 Laplace affine preconditioning, dynamic-$alpha_k$ subordinated Lévy bridges, calibrated Student-$t$ base initialization, empirical Fisher-Rao annealing, whitened low-rank skew-symmetric curl gauges, antithetic coupling, and frozen proportional partial WFR cloning in a finite-$K$ Feynman-Kac path measure. For strictly positive target densities almost everywhere on $RR^d$ (matching all reported models in unconstrained coordinates), executing on the true unclipped target potential with direct non-finite evaluation checks yields exact discrete-time Girsanov-Jarzynski weights at any finite $K$ (Theorem 1), conditional-expectation Liouville cancellation and exact untamed curl invariance under explicit $C^2$/$C^4$ regularity (Theorem 2), and exact finite-$N$ unbiasedness $EE[Zhat_N] = Z$ under partial WFR cloning, antithetic pairing, and frozen Phase-1 Laplace preconditioning (Theorem 3, verified over 64 replicates on `blr` with $overline(Zhat / Z) = 1.057 plus.minus 0.058$). Our 8-variant study shows that the adaptive Student-$t$ base, Fisher-Rao scheduling, and proportional WFR package drives the primary accuracy gains over non-adaptive bridges in $0.28$--$0.69$ s post-JIT CPU wall time per seed, while matched adaptive Gaussian bridges ($alpha_k equiv 2$) perform comparably on the five 10D analytical targets. On applied `posteriordb` posteriors, frozen Phase-1 Laplace affine preconditioning reduces 4-seed `blr` RMSE from $256.5$ to $0.108$ nats, and on non-Gaussian `eight_schools_noncentered` Laplace-preconditioned Lévy-Curl + WFR attains the lowest observed 4-seed RMSE ($0.474$) relative to $K = 0$ Laplace $t_5$ IS ($0.857$, $khat = 1.22$), BlackJAX SMC ($1.056$), and Laplace + Adaptive Gaussian ($1.359$). Our dedicated 4-seed stress suite and 4-seed external comparison further sharpen the exact operating regimes: the calibrated Student-$t$ base package cuts shifted-Cauchy RMSE from $0.360$ (uncalibrated Full-Gaussian + WFR) and $1.355$ (BlackJAX SMC) to $0.077$--$0.152$; on strongly anisotropic rotated 10D Gaussian ($kappa = 400$), dynamic $alpha_k < 2$ subordination ($0.057$ RMSE) and the skew-symmetric curl gauge ($0.077$ RMSE) each achieve $4/4$ paired wins over the matched Gaussian no-curl control ($0.196$) and decisively beat BlackJAX SMC ($0.420$); and across 4 seeds on `student_t_10d`, `student_t_mix_10d`, and `gmm_4mode_10d`, Adaptive Lévy-Curl cuts $log Z$ RMSE by $6.4 times$ to $12.3 times$ over weighted BlackJAX SMC. Open directions include scaling the dense $O(K d^3)$ covariance controls to $d >= 100$ via diagonal or low-rank factors, designing genealogy-preserving cloning triggers, and conducting matched-budget comparisons against gradient-based SMC baselines.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
