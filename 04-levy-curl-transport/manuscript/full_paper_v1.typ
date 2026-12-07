#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Lévy-Curl Transport: Adaptive Subordinated Bridges with Skew-Symmetric Drift Terms",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Controlled diffusion samplers estimate expectations and normalizing constants $Z$ for positive unnormalized densities $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ by reweighting finite-time stochastic bridges. At small step counts $K$, fixed Gaussian bridges suffer high weight variance on heavy-tailed or poorly scaled targets. We evaluate Adaptive Lévy-Curl Transport, a two-phase bridge that calibrates a Student-$t$ base, an energy-spread annealing schedule, partial tempered resampling, optional Phase-1 Laplace affine preconditioning, truncated $alpha_k$-stable subordination, and a skew-symmetric drift term in a frozen planning phase, yielding unbiased discrete-time Girsanov-Jarzynski weights at any finite $K$ and $EE[Zhat_N] = Z$ for even $N$ (without guaranteeing finite weight variance). Across five 10D analytical targets and a four-target stress suite ($K = 24$, $N = 1024$, 4 seeds), the adaptive base, annealing schedule, and partial resampling package account for the main gains over fixed bridges (for example, cutting Rosenbrock $log Z$ RMSE from $5.213$ to $1.978$--$2.331$). In the matched $2 times 2$ factorial cross over all nine targets, neither truncated subordination (24/72 paired wins, with 0/4 cells on `student_t_far6_10d`, `twisted_banana_10d`, and `neals_funnel_10d`) nor the skew-symmetric drift (36/72 wins) improves accuracy overall, and the bridge trails BlackJAX SMC and NUTS on `neals_funnel_10d`. On `posteriordb`, Laplace preconditioning stabilizes `blr` ($256.5$ to $0.108$ nats), though $K = 0$ Laplace $t_5$ importance sampling reaches $0.015$ RMSE at $1/50$ the cost; on non-Gaussian `eight_schools_noncentered`, the preconditioned bridge reaches $0.474$ RMSE vs. $0.857$ for Laplace $t_5$ IS and $1.359$ for Gaussian-noise bridges (driven by one outlier seed).
  ],
  keywords: (
    "Bayesian inference",
    "normalizing constants",
    "subordinated bridges",
    "non-reversible diffusions",
    "tempered resampling",
    "Sequential Monte Carlo",
  ),
  bib-path: "/04-levy-curl-transport/manuscript/references.bib",
)

#show table: set text(size: 8.0pt)
#show table: set par(justify: false)

= Introduction

Sampling from an unnormalized positive target density $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ and estimating its normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x$ are core problems in Bayesian computation. Annealed Importance Sampling (AIS) @neal2001annealed and Sequential Monte Carlo (SMC) samplers @delmoral2006sequential bridge a tractable reference distribution $p_0$ to $ptilde$ through a geometric sequence of intermediate potentials $tilde(gamma)_k (x) = p_0 (x)^(1 - beta_k) ptilde(x)^(beta_k)$. Neural transport samplers, including Path Integral Sampler (PIS) @zhang2022path, Denoising Diffusion Samplers (DDS) @vargas2023denoising, Controlled Monte Carlo Diffusions (CMCD) @vargas2024transport, Sequential Controlled Langevin Diffusions (SCLD) @chen2025sequential, Non-Equilibrium Transport Samplers (NETS) @albergo2025nets, Reverse Diffusion SMC (RDSMC) @wu2025reverse, and Diffusion Path Samplers via SMC @young2026diffusion, accelerate these bridges by learning time-dependent control drifts and reweighting paths with Jarzynski-Crooks or Girsanov importance weights @jarzynski1997nonequilibrium @crooks1999entropy.

At small step budgets $K$, controlled diffusion samplers still face two recurring failure modes:

1. *Heavy-tailed targets and tail-weight collapse.* Gaussian base measures and Brownian driving noise decay super-exponentially. When $ptilde$ has polynomial tails (such as a multivariate Student-$t$ posterior or heavy-tailed mixture), Gaussian bridges often undersample the tails or produce heavy-tailed importance weights, frequently exceeding practical Pareto tail-index warning levels @vehtari2024pareto.
2. *Curved ridges and barrier crossings at coarse $K$.* Reversible gradient drifts oscillate across narrow curved valleys (such as Rosenbrock) and stall at energy barriers between modes. Full SMC resampling ($lambda = 1$) removes dead trajectories, but aggressive resampling early in a coarse bridge can extinguish minority modes and collapse genealogy.

*Relation to heavy-tailed diffusion work.* Two recent lines of work apply $alpha$-stable Lévy processes to diffusion and sampling, with different goals. First, Denoising Lévy Probabilistic Models (DLPM) @shariatian2025heavy and the Lévy-Itô Model (LIM) @yoon2023score use $alpha$-stable Lévy noise for data-driven generative diffusion, where target samples are given and no unnormalized energy $ell(x)$ or path-space importance weight is required. DLPM @shariatian2025heavy already uses the Gaussian normal-scale subordination representation of $alpha$-stable noise in discrete-time diffusion; we do not claim subordination itself as new. Second, Lévy Langevin Monte Carlo (LLMC) @behme2026levy samples heavy-tailed unnormalized targets via compound-Poisson jump-driven Langevin SDEs in the asymptotic ergodic MCMC ($T -> infinity$) regime, without finite-$K$ bridge weights or normalizing constant estimators.

*Contributions.* We integrate bounded Gaussian scale-mixture subordination into finite-time controlled transport as an instance of the extended-space AIS/SMC-sampler identity @neal2001annealed @delmoral2006sequential, alongside two other bridge operators:

1. *Unbiased finite-$K$ discrete Girsanov-Jarzynski weights for subordinated bridges.* Coupling the forward and backward conditional Gaussian kernels on the same Chambers-Mallows-Stuck @chambers1976method @weron1996chambers positive $(alpha_k/2)$-stable subordinator draw $tau_k$ cancels their normalizing constants, instantiating the extended-space AIS identity at any finite $K$ regardless of score taming, gradient clipping, or subordinator truncation (Theorem 1).
2. *Frozen Phase-1 Laplace preconditioning, adaptive base calibration, and energy-spread annealing.* Using planning randomness only, we optionally whiten coordinates via a BFGS MAP and regularized inverse-Hessian Cholesky factor $L_"pre"$, calibrate a $1.25 times$-inflated Student-$t$ base $(mu_0, L_0, nu_0)$ and subordinator cap $tau_max$, anneal $alpha_k$ toward $2.0$ or $1.65$, and re-space $beta_(1:K-1)$ via a robust energy-spread heuristic @gelman1998simulating @syed2022nonreversible.
3. *Skew-symmetric drift terms, antithetic pairing, and partial tempered resampling.* We add a low-rank skew-symmetric drift term $tilde(J)_k tilde(s)$ (whose untamed divergence-freeness and mean log-weight expansion are analyzed in Appendix A) alongside antithetic Gaussian pairing and a frozen partial tempered resampling step @liu1998sequential @chopin2020introduction that preserves $EE[Zhat_N] = Z$ for even $N$ (Theorem 2).
4. *Detached-rollout training and matched $2 times 2$ empirical evaluation.* We train controls in a two-phase planning-to-execution split without differentiating through target log-densities @richter2020vargrad @nusken2021solving and evaluate 8 variants across 160 benchmark runs, 96 stress-suite runs, and external BlackJAX SMC and NUTS baselines.

= Related Work

@tab:competitors compares Lévy-Curl Transport with six related methods across target access, driving noise, finite-$K$ weights, non-reversible drift, and mass transport.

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
    [*Lévy-Curl (Ours)*], [*Unnormalized $ptilde$*], [*Bounded scale mixture*], [*Discrete Girsanov*], [*Low-rank $tilde(J)_k tilde(s)_k$*], [*Partial tempered resamp.*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Comparison of Lévy-Curl Transport against related controlled-diffusion, heavy-tailed diffusion, and jump-MCMC methods.],
) <tab:competitors>

*Controlled bridges and stochastic localization.* CMCD @vargas2024transport, SCLD @chen2025sequential, and NETS @albergo2025nets connect optimal transport and stochastic control to Jarzynski-Crooks reweighting for unnormalized densities; SCLD in particular writes explicit ratios of discretized Gaussian transition kernels on the extended path space. SLIPS @grenioux2024stochastic applies iterative stochastic localization with MCMC-estimated denoisers and does not form path-space importance weights. All four rely on Gaussian driving noise. RDSMC @wu2025reverse and Diffusion Path Samplers @young2026diffusion embed reverse diffusions inside SMC frameworks to correct discretization and score error, again under Gaussian noise and standard full resampling. Thermodynamic-length and Fisher-Rao annealing schedules for bridging potentials go back to path sampling @gelman1998simulating and non-reversible parallel tempering @syed2022nonreversible.

*Heavy-tailed diffusions and jump MCMC.* Normal-scale subordination of isotropic $alpha$-stable processes is classical @samorodnitsky1994stable @sato1999levy, with exact simulation given by Chambers, Mallows, and Stuck @chambers1976method and proved by Weron @weron1996chambers. LIM @yoon2023score and DLPM @shariatian2025heavy bring $alpha$-stable noise to generative modeling from data. LLMC @behme2026levy proves exponential ergodicity of jump-driven Langevin MCMC on heavy-tailed unnormalized targets, but does not construct finite-time bridges or partition-function estimators.

*Non-reversible diffusions and WFR-inspired tempered resampling.* Adding a divergence-free, measure-preserving skew-symmetric drift accelerates overdamped Langevin diffusions @hwang1993accelerating @hwang2005accelerating @lelievre2013optimal @ma2015complete and reduces asymptotic variance @reybellet2015irreversible @duncan2016variance. In dynamic optimal transport and stochastic interpolants @benamou2000computational @albergo2023stochastic, adding any field $u_t$ with $nabla dot (rho_t u_t) = 0$ leaves the marginal path $rho_t$ unchanged while altering particle trajectories. Wasserstein-Fisher-Rao (WFR) unbalanced optimal transport @chizat2018unbalanced @chizat2018interpolating and birth-death Langevin flows @lu2019accelerating @lu2023birth @rotskoff2019global @domingoenrich2023explicit achieve barrier-independent convergence in the mean-field limit $N -> infinity$. Our partial cloning operator is a WFR-inspired finite-$N$ tempered SMC resampling step @liu1998sequential @delmoral2004feynman @chopin2020introduction (rather than a discretization of a continuous WFR PDE or metric flow) that preserves the weighted measure in conditional expectation and maintains finite-$N$ unbiasedness for $Zhat_N$.

= Mathematical Formulation

Let $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ be a positive unnormalized target density with finite log-density $ell(x) in RR$ a.e. and finite unknown normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x in (0, infinity)$. We choose a normalized heavy-tailed multivariate Student-$t$ base distribution $p_0 (x) = t_(nu_0)(x | mu_0, L_0 L_0^top) > 0$ everywhere on $RR^d$ with degrees of freedom $nu_0 > 0$ (recovering a Gaussian base as $nu_0 -> infinity$). On a uniform time grid $t_k = k / K$ with step size $Delta t_k = t_k - t_(k-1) = 1 / K$ and an increasing annealing schedule $0 = beta_0 < beta_1 < dots.c < beta_K = 1$, define the unnormalized geometric bridge potentials, normalized bridge densities $gamma_k (x) := tilde(gamma)_k (x) / Z_k$, and bridge scores:
$
  log tilde(gamma)_k (x) = (1 - beta_k) log p_0 (x) + beta_k ell(x),
  wide
  s_k (x) := nabla_x log tilde(gamma)_k (x).
$ <eq:bridge>

== Three-Operator Bridge Decomposition

At each discrete step $k in {1, dots, K}$, Lévy-Curl Transport acts through three bridge operators:

1. *Dynamic-$alpha_k$ subordinated scale-mixture operator.* For a frozen per-step tail-index schedule $alpha_k in (1, 2]$, draw a positive $(alpha_k/2)$-stable subordinator $tau_k > 0$ (independently per particle when antithetic pairing is off, or shared across each antithetic pair when pairing is on) via the Chambers-Mallows-Stuck identity @chambers1976method @weron1996chambers with $U ~ Unif(0, pi)$, $E ~ op("Exp")(1)$, and $rho_k = alpha_k / 2$:
   $
     tau_k = frac(sin(rho_k U), (sin U)^(1/rho_k)) (frac(sin((1 - rho_k) U), E))^((1 - rho_k)/rho_k),
     wide
     sigma_k^2 := 2 (Delta t_k)^(2/alpha_k) tau_k^"cap",
   $ <eq:cms>
   where $tau_k^"cap" = clip(tau_k, tau_min, tau_max)$ bounds extreme float64 draws ($tau_min = 10^(-4)$) without introducing bias. In implementation, the CMS sampler trims uniform endpoints to $[10^(-5), pi - 10^(-5)]$, offsets the exponential by $+10^(-12)$, clamps $rho_k$ to $[0.505, 0.9995]$, and triggers the Brownian branch $tau_k equiv 1$ whenever $alpha_k >= 1.999$ (while the dynamic schedule builder snaps $alpha_k >= 1.995$ to $2.0$ so the variance exponent $2 / alpha_k$ equals $1$ whenever Brownian motion is selected; a constant $alpha$ bypasses that snap). Marginalizing an uncapped centered innovation over $Normal(0, sigma_k^2 C_k)$ yields an elliptical $alpha_k$-stable increment @samorodnitsky1994stable @sato1999levy. However, because $tau_k^"cap" <= tau_max in [3.5, 6.0]$ is bounded and $Delta t_k^(2/alpha_k - 1)$ shrinks the step factor at $K = 24$ ($0.30$ at $alpha_k = 1.45$ and $0.51$ at $alpha_k = 1.65$), the realized kernel is a bounded Gaussian scale mixture that shrinks typical step variance relative to Brownian motion: at $alpha = 1.45$, median $sigma_k^2$ is $0.27 times$ Brownian (mean $0.41 times$ at $tau_max = 3.5$ and $0.50 times$ at $tau_max = 6.0$, with $P(tau > tau_max) = 14.7%$ and $9.4%$); at $alpha = 1.65$, median $sigma_k^2$ is $0.45 times$ Brownian (mean $0.64 times$–$0.72 times$). Thus, the dynamic $alpha_k < 2$ schedule does not take heavy-tailed jumps and is confounded with a step-size reduction relative to $alpha_k = 2$.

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

3. *Partial tempered resampling operator.* Given a frozen intensity schedule $lambda_k in [0, 1]$ (with $lambda_K = 0$), whenever $lambda_k > 10^(-6)$ we form tempered cloning probabilities $bar(a)_i prop exp(lambda_k log w_k^((i)))$, draw systematic ancestor indices $I_1, dots, I_N$ satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$, accumulate the block evidence increment, and carry the attenuated residual log-weight:
   $
     Delta log Zhat_k = logsumexp(lambda_k log w_k) - log N,
     wide
     x_k^((m)) <- x_k^((I_m)),
     wide
     log w_k^((m)) <- (1 - lambda_k) log w_k^((I_m)).
   $ <eq:wfr>

== Unbiased Discrete Girsanov-Jarzynski Weights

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
Because $M_k$ and $B_(k-1)$ share the same covariance $sigma_k^2 C_k$, their Gaussian normalizing constants $(2 pi sigma_k^2)^(-d/2) |det L_k|^(-1)$ cancel in the Radon-Nikodym ratio, giving the discrete Girsanov-Jarzynski incremental log-weight:
$
  log G_k (x_(k-1), x_k, tau_k) = log tilde(gamma)_k (x_k) - log tilde(gamma)_(k-1) (x_(k-1)) + frac(1, 2 sigma_k^2) (norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2),
$ <eq:logg>
where $r_k^+ = x_k - x_(k-1) - Delta mu_k^+ (x_(k-1), tau_k)$ and $r_k^- = x_(k-1) - x_k - Delta mu_k^- (x_k, tau_k)$ (with $L_k^(-1) r_k^+ = sigma_k epsilon_k$ known from the forward Gaussian draw $epsilon_k ~ Normal(0, I_d)$).

== Adaptive Base Calibration, Frozen Laplace Preconditioning, and Partial Resampling

*Frozen Phase-1 Laplace affine preconditioning.* On applied regression and hierarchical posteriors, unconstrained target scales can span several orders of magnitude (for example, $sigma_j approx 10^(-3)$ on `blr`), falling far below the eigenvalue floors ($0.01$--$0.25$) of an origin-centered bridge. When Laplace preconditioning is enabled, Phase 1 first uses planning randomness $omega_"plan"$ alone to locate a MAP point $mu_"pre"$ via multi-start BFGS (3 restarts: origin plus two $Normal(0, 0.5^2 I_d)$ draws, up to 200 iterations each) and computes the symmetrized negative Hessian $-nabla^2 ell(mu_"pre")$. Clamping its precision eigenvalues to $[10^(-6), 10^(10)]$ yields a positive-definite covariance approximation and Cholesky factor $L_"pre"$, which are frozen in the plan $Pi$. Both Phase 1 and Phase 2 then operate on the change-of-variables whitened target density
$
  ell_z (z) := ell(mu_"pre" + L_"pre" z) + log |det L_"pre"|,
  wide
  nabla_z ell_z (z) = L_"pre"^top nabla_x ell(mu_"pre" + L_"pre" z),
$ <eq:laplace_precond>
mapping terminal particles back to original coordinates via $x_K = mu_"pre" + L_"pre" z_K$. By change of variables, $Z_z = integral_(RR^d) exp(ell_z (z)) thin dif z = Z$, and safeguarding gradients in whitened $z$-space avoids prematurely clipping sharp $x$-space gradients before rescaling by $L_"pre"^top$. Because $(mu_"pre", L_"pre")$ depends solely on $omega_"plan" perp omega_"exec"$, Theorems 1 and 2 apply to $ell_z$, preserving finite-$K$, finite-$N$ unbiasedness $EE[Zhat_N] = Z$.

During the first half of Phase 1 ($t <= T_"plan"/2$), we adapt the base distribution, tail-index schedule, and annealing grid with no extra target evaluations and freeze them before the second half of Phase 1 so all controls converge on the execution grid.

*Adaptive base calibration and subordinator tempering.* From the terminal pilot cloud $(x_K^((i)), log w_K^((i)))$, we temper the log-weights by $T_"cal" = max(1, op("std")(log w_K) / 2)$ (which damps extreme weight concentration without guaranteeing coverage of any mode absent from the pilot cloud). We compute the weighted mean $hat(mu)$ and the Huber-damped weighted covariance $hat(Sigma)$ (damping radial deviations by $min(1, 16 / max(norm(x_i - hat(mu))_2, 10^(-6)))$ in the covariance term only), add a $0.1 I_d$ ridge, inflate its eigenvalues by $1.25^2$ (clamped to $[0.25, 36.0]$), and update $(mu_0, L_0)$ by an EMA of rate $0.5$. Using the pilot tail fraction $h in [0, 1]$ below, we define update targets $nu_"tgt" = 3.5 - 1.3 h in [2.2, 3.5]$ and $tau_"tgt" = 6.0 - 2.5 h in [3.5, 6.0]$ and apply a $0.4 / 0.6$ EMA recursion:
$
  nu_0^((t)) = 0.4 nu_0^((t-1)) + 0.6 nu_"tgt",
  wide
  tau_max^((t)) = 0.4 tau_max^((t-1)) + 0.6 tau_"tgt".
$
(Starting from $tau_max^((0)) = 8$, four updates toward $6$ yield $6.0512$, slightly above the target interval.) Because $nu_0 >= 2.2$ and the forward kernel has bounded scale and tamed bounded drift, the terminal marginal $q_K$ keeps tail index $nu_0$. When the target has tail index $nu$ with $nu_0 >= 2 nu$ (such as Cauchy $nu = 1$ with $nu_0 >= 2.2$), $EE[W^2]$ diverges (yielding infinite population variance for $Zhat_N$, consistent with the observed $khat in [0.46, 0.71]$ on shifted Cauchy); similarly, $nu_0 >= 2.2$ has lighter tails than $nu = 1.5$ targets, though $nu_0 < 3.0$ preserves finite variance there.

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

*Robust energy-spread $beta_k$ schedule.* Along the normalized geometric bridge $gamma_beta (x) = tilde(gamma)_beta (x) / Z_beta$, whenever $Delta E(x) := ell(x) - log p_0(x)$ has finite variance under $gamma_beta$ and differentiation under the integral sign holds on an interior interval, the Fisher information equals $I(beta) = Var_(gamma_beta)(Delta E(x)) =: V(beta)$ @gelman1998simulating @syed2022nonreversible. At $beta = 0$, a heavy-tailed base against a quartic Rosenbrock potential need not have finite energy variance, so our planner excludes raw $beta = 0$ prior draws and uses a robust energy-spread heuristic rather than exact Fisher-Rao length. Specifically, we form $hat(s)_k$ from weighted, 10th to 90th percentile Winsorized energy differences $Delta E(x_k)$, clamp $hat(s)$ to $[0.4, 2.5] times op("median")(hat(s)) + 10^(-3)$, compute the trapezoidal cumulative length $Theta_k = Theta_(k-1) + frac(1, 2)(hat(s)_(k-1) + hat(s)_k)(beta_k - beta_(k-1))$, linearly interpolate the knot pairs $(Theta_k, beta_k)$ on the uniform grid $u_k = (k/K) Theta_K$, blend with the previous schedule via EMA (rate $0.4$), floor each spacing at $0.35 / K$, and renormalize the spacings to sum to $1$ (so final spacings after renormalization can fall slightly below $0.35 / K$).

*Antithetic noise coupling and step-wise partial resampling intensity.* For any even particle count $N = 2 M$, we pair adjacent particles $(2m - 1, 2m)$ on a shared subordinator draw $tau_k^((2m-1)) = tau_k^((2m)) = tilde(tau)_k^((m))$ and antithetic Gaussian increments $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$, pairing initial base draws $(g_0^((m)), -g_0^((m)))$ on shared $chi^2$ draws in the same way. Because systematic resampling often places cloned siblings in adjacent slots (when the first copy lands in an odd slot), antithetic pairing frequently drives cloned copies in opposite directions while preserving the marginal kernel for every particle. We compute the raw partial resampling intensity from pilot pre-clone ESS fractions $"ess"_k$, threshold at $0.05$ with $lambda_K = 0$, apply a $0.5 / 0.5$ EMA during the second half of Phase 1 ($t > T_"plan"/2$), and re-apply the $0.05$ threshold after the EMA:
$
  tilde(lambda)_k := lambda_max (clip(frac(rho_"ESS" - "ess"_k, rho_"ESS"), 0, 1))^(0.75),
  wide
  lambda_k^"raw" = tilde(lambda)_k ind[tilde(lambda)_k >= 0.05],
  wide
  lambda_K = 0,
$ <eq:prop_wfr>
with $rho_"ESS" = 0.65$ and $lambda_max = 0.75$.

= Theoretical Guarantees

We establish finite-$K$, finite-$N$ unbiasedness of $Zhat_N$ as an instantiation of extended-space AIS/SMC-sampler identities @neal2001annealed @delmoral2006sequential @liu1998sequential @chopin2020introduction. Neither theorem guarantees finite second moments of $Zhat_N$. (An asymptotic mean log-weight expansion and untamed skew-symmetric drift identity under bounded-gradient hypotheses are given in Appendix A.)

#theorem(title: "Zero Finite-K Discretization Bias")[
  Let $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ be a finite, positive unnormalized target density (so $ell(x) in RR$ a.e.) with $Z = integral_(RR^d) ptilde(x) thin dif x in (0, infinity)$, and let $p_0 (x) > 0$ everywhere on $RR^d$ be a normalized base density. Fix any finite step count $K >= 1$, any annealing schedule $0 = beta_0 < dots.c < beta_K = 1$, any per-step tail-index schedule $alpha_(1:K) in (1, 2]^K$ frozen prior to execution, any positive-definite controls $C_k = L_k L_k^top$, any per-step subordinator probability measures $P_k (dif tau_k)$ on $(0, infinity)$ (covering both continuous capped CMS laws and the Dirac atom $delta_1$ when $alpha_k = 2$), any taming parameter $kappa_"tame" >= 0$, and any measurable drift and curl fields $(v_phi^"mlp", tilde(J)_k)$ such that the forward and backward Gaussian means $x_(k-1) + Delta mu_k^+$ and $x_k + Delta mu_k^-$ are finite and measurable on $RR^d times (0, infinity)$ (using safeguarded proposal scores where target gradients are undefined). Let $(x_0, x_(1:K), tau_(1:K))$ be drawn from the forward path measure
  $
    PP_F (dif x_(0:K), dif tau_(1:K)) = p_0 (x_0) thin dif x_0 product_(k=1)^K P_k (dif tau_k) M_k (x_k | x_(k-1), tau_k) thin dif x_k.
  $
  Then for every test function $f in L^1(ptilde)$ (i.e., $integral_(RR^d) |f(x)| ptilde(x) thin dif x < infinity$),
  $
    EE_(PP_F)[ f(x_K) product_(k=1)^K G_k (x_(k-1), x_k, tau_k) ] = integral_(RR^d) f(x) ptilde(x) thin dif x.
  $
  In particular, choosing $f equiv 1$ gives $EE_(PP_F)[product_(k=1)^K G_k] = Z$ at any finite $K$.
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

Theorem 1 establishes that for positive full-support targets on $RR^d$, neither dynamic $alpha_k$ annealing, nor $beta_k$ re-spacing, nor subordinator capping $tau_k^"cap"$, nor score taming $kappa_"tame"$, nor proposal gradient safeguards, nor approximation error in the learned velocity fields biases unnormalized expectations or $Z$, provided all schedules and parameters are frozen prior to Phase 2. (If instead $ptilde$ vanished on a set of positive measure, the reverse Gaussian kernel $B_(k-1)$ would assign positive mass to that zero-density region and the telescoping identity would lose mass.) All reported models have positive density in their unconstrained coordinates. Our implementation passes the raw unclipped target log-density $ell(x)$ into @eq:logg, safeguards only the proposal gradient $nabla ell(x)$ to $[-10^4, 10^4]$, and aborts with a `FloatingPointError` if any non-finite target evaluation occurs during Phase-1 or Phase-2 bridge rollouts (during optional Phase-1 BFGS Laplace mode finding, non-finite line-search trials return a finite penalty with zero gradient). Consistency of self-normalized posterior expectations $sum_(i=1)^N bar(w)_i f(x_K^((i)))$ as $N -> infinity$ is assumed whenever the coupled particle system satisfies a law of large numbers.

#theorem(title: "Finite-N Unbiasedness of Zhat_N Under Partial Resampling and Antithetic Coupling")[
  Fix a finite, positive target density $ptilde(x) = exp(ell(x)) > 0$ almost everywhere on $RR^d$ and a common frozen forward/reverse transport plan $Pi$ satisfying the hypotheses of Theorem 1, and let $lambda_1, dots, lambda_K in [0, 1]$ be a cloning schedule with $lambda_K = 0$ such that each $lambda_k$ is measurable with respect to the pre-cloning filtration $cal(F)_k$ (which includes any schedule frozen in $Pi$). Suppose initial particles $x_0^((1:N))$ have marginal law $p_0$, and at each step $k$, transitions $(x_k^((i)), tau_k^((i)))$ conditional on the post-cloning filtration $cal(F)_(k-1)^+$ have marginal law $P_k (dif tau_k) M_k (x_k | x_(k-1)^((i)), tau_k)$ (allowing arbitrary inter-particle coupling within each step, including antithetic pairs $(epsilon_k^((2m-1)), epsilon_k^((2m))) = (tilde(epsilon)_k^((m)), -tilde(epsilon)_k^((m)))$ on shared $tau_k$). At each step $k$ where $lambda_k > 0$, apply the partial tempered resampling map @eq:wfr using any unbiased resampling scheme satisfying $EE[op("count")(i) | cal(F)_k] = N bar(a)_i$ (including systematic resampling). Let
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
  Theorem 2 guarantees finite-$N$ unbiasedness for $Zhat_N$ (and unnormalized expectations), not for $log Zhat_N$ or finite second moments: by Jensen's inequality, $EE[log Zhat_N] <= log Z$ (allowing $-infinity$ if $log Zhat_N$ is not integrable), with a downward bias governed by weight variance and inter-particle dependence. Consistency of self-normalized expectations as $N -> infinity$ is assumed rather than proved here, as systematic resampling under general couplings requires regularity conditions on particle ordering. Freezing the entire transport plan $Pi$ during Phase 1 on planning randomness $omega_"plan"$ and executing without adaptation on independent randomness $omega_"exec" perp omega_"plan"$ prevents adaptive bias from updating future transition kernels and control parameters.
]

= Algorithm and Detached-Rollout Off-Policy Training

We split inference into two separated phases: Phase 1 (planning, consuming only the planning PRNG key $omega_"plan"$) and Phase 2 (execution, consuming only an independent execution key $omega_"exec" perp omega_"plan"$).

During Phase 1, we optimize the control parameters $phi = (W_1, b_1, W_2, b_2, alpha_s, U_(1:K), V_(1:K))$ without backpropagation through time (BPTT). Given a pilot rollout trace $(x_(0:K), s_(0:K), log tilde(gamma)_(0:K), tau_(1:K))$ with stop-gradient detachment, we minimize a detached log-variance divergence @richter2020vargrad @nusken2021solving plus a slot-wise whitened displacement-smoothness penalty (set to $0$ when $K = 1$) and $L_2$ weight decay:
$
  cal(L)(phi) = cal(L)_"LV" (phi) + lambda_"curv" EE_("sg"(M_phi))[ frac(1, K - 1) sum_(k=1)^(K-1) norm(L_(k+1)^(-1) Delta mu_(k+1)^+ - L_k^(-1) Delta mu_k^+)_2^2 ] + lambda_"reg" (norm(W_2)_F^2 + norm(U)_F^2 + norm(V)_F^2),
$ <eq:loss>
where $cal(L)_"LV" (phi) = sum_(k=1)^K Var(log G_k^((phi)))$ when partial resampling is active and $frac(1, 2) Var(sum_k log G_k^((phi))) + frac(1, 2) sum_k Var(log G_k^((phi)))$ otherwise, with $lambda_"curv" = 10^(-2)$ and $lambda_"reg" = 10^(-4)$. Because the smoothness penalty is computed slot-wise across particle indices without ancestor re-indexing after cloning, it acts as a Phase-1 regularizer and does not affect Phase-2 unbiasedness. Each planning iteration runs 4 Adam updates ($"lr" = 2 times 10^(-2)$, $beta_1 = 0.9$, $beta_2 = 0.99$, gradient clipping to $[-5, 5]$) on the detached trace with $kappa_"tame" = 0.35$. Carrying $(ell(x_k), nabla ell(x_k))$ in the scan state requires $K + 1$ target value-and-gradient evaluations per particle per rollout, totaling $N_"plan" T_"plan" (K + 1) + N_"exec" (K + 1) = 51{,}200$ target gradient evaluations across both phases in our default setup.

#algorithm(title: "Two-Phase Adaptive Lévy-Curl Transport")[
  *Input:* Unnormalized positive target $ptilde(x) = exp(ell(x)) > 0$ on $RR^d$ (finite $ell(x)$), dimension $d$, step count $K$, bounds $(alpha_1, alpha_"light", alpha_"heavy")$, independent PRNG keys $(omega_"plan", omega_"exec")$. \
  *Phase 1 (Planning, uses $omega_"plan"$ only):* \
  1. *(Optional Laplace preconditioning)* If enabled, compute MAP $mu_"pre"$ via 3-restart BFGS using $omega_"plan"$, form regularized inverse-Hessian Cholesky $L_"pre"$, and operate on whitened density @eq:laplace_precond; otherwise set $(mu_"pre", L_"pre") = (0, I_d)$. Initialize Student-$t_(nu_0)$ base $p_0$, initial grid $beta_k = (k/K)^(1.5)$, initial ramp $alpha_k$ from $alpha_1 = 1.45$ to $alpha_"light" = 2.0$, isotropic $L_k$, $lambda_k = 0$, and zero-output controls $phi$ ($W_2 = 0$, $V = 0$ so $tilde(J)_k = 0$ initially). \
  2. *For* $t = 1$ *to* $T_"plan"$: \
     #h(1.2em) a. Roll out $N_"plan"$ particles along the subordinated bridge on raw target log-densities (aborting if any target log-density is non-finite), recording the detached trace, per-step pre-cloning ESS fractions $"ess"_k$, and energy differences $Delta E_k = ell(x_k) - log p_0 (x_k)$. \
     #h(1.2em) b. Update anisotropic covariance controls $(mu_k, L_k)$ via EMA of Huber-damped weighted covariances with early eigen-boost. \
     #h(1.2em) c. *If* $t <= T_"plan" / 2$: calibrate the $1.25 times$-inflated base $(mu_0, L_0, nu_0)$ and subordinator cap $tau_max$ from tempered pilot weights, re-space $beta_(1:K-1)$ via @eq:prop_wfr's energy-spread heuristic, and update $alpha_(1:K)$ via @eq:alpha_diag and @eq:alpha_sched. \
     #h(1.2em) d. Update partial tempered resampling schedule $lambda_k in [0, 0.75]$ via @eq:prop_wfr (with $0.5/0.5$ EMA and re-thresholding after midpoint freeze, and $lambda_K = 0$). \
     #h(1.2em) e. Run 4 detached-rollout Adam updates on $phi$ minimizing @eq:loss. \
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

All runs use $K = 24$ steps, $N_"plan" = 128$ over 8 planning iterations (32 Adam steps total), $N_"exec" = 1024$ execution particles, and 4 independent seeds per target in float64 on CPU (JAX `0.12.1`), with all methods sharing the same planning and execution PRNG keys per seed. Over 30 algorithmic constants (Section 3) were fixed prior to the stress suite without sweeps over $K$, $N$, $d$, or planning hyperparameters, and learned norms of $tilde(J)_k$, the MLP drift, and $tanh(alpha_s)$ were not logged. Across all 160 execution runs ($4{,}096{,}000$ target evaluations), zero non-finite target log-densities occurred, while the proposal gradient safeguard activated $14{,}884$ times ($9{,}729$ from `Lévy Only` and `Lévy + Curl` on Rosenbrock, and roughly $100$ times per adaptive variant on Rosenbrock and $270$--$380$ times on Neal's funnel; $0$ times on Student-$t$, Student-$t$ Mix, and GMM). To separate the adaptive scheduling/base package from dynamic subordination and curl gauges, we evaluate 8 configurations:

- *Four base-to-fixed variants:* `Gaussian Bridge` (internal baseline: $Normal(0, 1.6^2 I_d)$, $alpha = 2.0$, fixed $beta_k = (k/K)^(1.5)$, anisotropic covariance control, 24-unit neural drift, no curl, no partial resampling), `Lévy Only` (Student-$t$ base $nu_0 = 2.5$, constant $alpha = 1.75$, $tau_"cap" = 8.0$), `Lévy + Curl` (adds $r = 6$ skew-symmetric drift), and `Fixed Lévy-Curl + WFR` (adds binary partial resampling with $rho_"ESS" = 0.50$, $lambda_0 = 0.50$).
- *Four matched adaptive controls ($2 times 2$ cross):* all share the same adaptive Student-$t$ base calibration ($1.25 times$ scale inflation, adapted $nu_0, tau_max$), energy-spread $beta_k$ re-spacing, antithetic pairing, and partial tempered resampling ($rho_"ESS" = 0.65$, $lambda_max = 0.75$), crossing Gaussian noise ($alpha equiv 2.0$) vs. dynamic truncated subordination ($alpha_1 = 1.45$, $alpha_"light" = 2.0$, $alpha_"heavy" = 1.65$) with curl off vs. on: `Adapt. Gauss (No Curl)`, `Adapt. Gauss + Curl`, `Adapt. Lévy (No Curl)`, and `Adaptive Lévy-Curl + WFR`.

We score weighted empirical measures using: terminal ESS percentage, initial-ancestor survival percentage (`Anc. %`), $log Z$ RMSE and bias against $log Z = 0$, weighted 1-Sliced Wasserstein Distance (`1-SWD`, 64 projections) against 1,024 reference draws (with independent exact-vs-exact 1-SWD baselines of $0.152 plus.minus 0.029$ on `student_t_10d`, $0.375 plus.minus 0.058$ on `student_t_mix_10d`, $0.080 plus.minus 0.015$ on `gmm_4mode_10d`, $0.102 plus.minus 0.013$ on `rosenbrock_10d`, and $0.745 plus.minus 0.091$ on `neals_funnel_10d`; note 1-SWD on infinite-variance `student_t_mix_10d` is noisy with method SDs up to $0.70$ and should not be used to rank methods there), weighted posterior-responsibility mode-mass TVD $frac(1, 2) sum_j |sum_i w_i r_j (x_i) - pi_j|$, and PSIS Pareto $khat$ @vehtari2024pareto matching BlackJAX `psis_weights`.

== Results and Ablation Analysis

@tab:ablation reports the 8-variant study across all five targets, and @tab:multimodal details responsibility mode-mass TVD and matched post-JIT CPU wall time (seeds 1 to 3) on both multimodal targets. @fig:ess, @fig:khat, and @fig:frontier visualize terminal ESS, terminal Pareto $khat$, and the relationship between terminal diagnostics and multi-step evidence error across all 160 runs.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Eight-variant ablation and matched $2 times 2$ adaptive control cross across five 10D targets ($K = 24$, $N = 1024$, 4 seeds, unclipped target potential; ESS, 1-SWD, and terminal Pareto $khat$ report mean $plus.minus$ SD; `Anc. (%)` is mean initial-ancestor survival). True $log Z = 0$ for all targets.],
) <tab:ablation>

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal Effective Sample Size (%) across all five 10D targets ($K = 24, N = 1024$). Partial resampling raises terminal ESS relative to non-cloning bridges, though high terminal ESS after cloning coexists with large evidence bias (for example, $12.5%$ ESS on Rosenbrock with $6.7%$ ancestor survival and $-2.15$ nats bias).],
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

Comparing the four adaptive variants against the four non-adaptive variants in @tab:ablation shows that the adaptive Student-$t$ base, energy-spread $beta_k$ grid, antithetic pairing, and partial resampling package is associated with the main improvement over non-adaptive bridges: on `gmm_4mode_10d`, all four adaptive variants cut $log Z$ RMSE from $0.553$ (`Gaussian Bridge`) and $1.491$ (`Fixed Lévy-Curl + WFR`) to $0.202$--$0.305$ and Mode TVD to $0.092$--$0.123$; on `rosenbrock_10d`, all four cut $log Z$ RMSE from $5.213$ (`Gaussian Bridge`) and $3.408$ (`Fixed`) to $1.978$--$2.331$ (though all 16 adaptive runs on Rosenbrock have negative $log Zhat$ errors with bias $-1.8$ to $-2.3$ nats, so $EE[Zhat] = Z$ holds only through rare large draws). Within the matched $2 times 2$ adaptive cross, dynamic $alpha_k$ subordination and curl show no consistent gain:
- On `student_t_10d`, adding curl lowers 4-seed $log Z$ RMSE under both Gaussian ($0.110 -> 0.069$, $2/4$ paired wins) and Lévy ($0.102 -> 0.072$, $2/4$ paired wins) noise, with `Adapt. Gauss + Curl` and `Adaptive Lévy-Curl + WFR` matching closely on 1-SWD ($0.13$ and $0.15$).
- On `student_t_mix_10d` ($nu = 1.5$), `Adapt. Gauss (No Curl)` achieves the lowest $log Z$ RMSE ($0.119$), whereas `Adaptive Lévy-Curl + WFR` reaches $0.144$ $log Z$ RMSE ($3/4$ paired wins against both `Gaussian Bridge` and `Adapt. Gauss + Curl`).
- On `gmm_4mode_10d`, `Adapt. Gauss + Curl` achieves the best $log Z$ RMSE ($0.202$, beating `Adaptive Lévy-Curl + WFR` at $0.305$ on $4/4$ paired seeds, mean paired $|log Zhat|$ difference $+0.115 plus.minus 0.058$) while both tie on 1-SWD ($0.24$) and nearly tie on Mode TVD ($0.092$ vs. $0.098$).
- On `rosenbrock_10d`, `Adapt. Gauss (No Curl)` achieves the lowest $log Z$ RMSE ($1.978$), while `Adaptive Lévy-Curl + WFR` ($2.252$) beats `Fixed Lévy-Curl + WFR` ($3.408$) on $4/4$ paired seeds (mean paired difference $-1.207 plus.minus 1.372$) and splits $2/4$ paired seeds with both `Adapt. Gauss + Curl` ($2.331$) and `Adapt. Lévy (No Curl)` ($2.254$).
- On `neals_funnel_10d`, `Fixed Lévy-Curl + WFR` achieves the lowest $log Z$ RMSE ($0.402$, ancestor survival $26.2%$), whereas all four adaptive variants suffer larger evidence RMSE ($1.015$--$1.774$) with lower ancestor survival ($8.5%$--$13.0%$): without curl, `Adapt. Lévy (No Curl)` loses $0/4$ paired seeds to `Adapt. Gauss (No Curl)` (mean difference $+0.755 plus.minus 0.217$), though adding curl under Lévy noise improves RMSE from $1.774$ to $1.109$ ($4/4$ paired wins, mean paired difference $-0.812 plus.minus 0.451$).

Partial cloning carries $(1 - lambda_k) log w$ down the selected ancestry instead of erasing all prior history, so terminal weights retain attenuated pre-clone history whenever $lambda_k < 1$ while shifting earlier path-weight variance into the evidence accumulator and particle genealogy. For `Adaptive Lévy-Curl + WFR`, active cloning steps average $11.8$ (`student_t_10d`), $15.25$ (`student_t_mix_10d`), $20.5$ (`gmm_4mode_10d`), $22.8$ (`rosenbrock_10d`), and $22.0$ (`neals_funnel_10d`). Initial-ancestor survival drops to $6.7%$ on `rosenbrock_10d` (mean minimum pre-clone ESS $5.5%$, mean max pre-clone step $khat = 0.88$) and $8.5%$ on `neals_funnel_10d` (min pre-clone ESS $15.6%$, max pre-clone $khat = 0.62$). Consequently, even when mean terminal $khat$ sits at or below the nominal single-step IS rule ($1 - 1 / log_(10)(1024) approx 0.668$ at $N = 1024$; individual seeds still cross $0.668$ on `student_t_mix_10d` at $0.686$, `rosenbrock_10d` at $0.876$, and `neals_funnel_10d` at $0.687$), multi-step evidence bias persists ($-2.153$ nats on Rosenbrock, $-0.543$ nats on Neal's funnel), as shown by the red points at low $khat$ in @fig:frontier.

Because 4-seed RMSE can mask seed-to-seed variability, we also check paired per-seed $|log Zhat|$ comparisons for `Adaptive Lévy-Curl + WFR`: it wins $4/4$ seeds vs. `Gaussian Bridge` on `student_t_10d` (mean paired difference $-0.055 plus.minus 0.039$) and $3/4$ seeds on each of the other four targets ($-0.135 plus.minus 0.144$ on `student_t_mix_10d`, $-0.211 plus.minus 0.266$ on `gmm_4mode_10d`, $-2.383 plus.minus 3.566$ on `rosenbrock_10d`, and $-0.092 plus.minus 0.781$ on `neals_funnel_10d`). Against `Fixed Lévy-Curl + WFR`, it wins $4/4$ on `rosenbrock_10d` and $3/4$ on `gmm_4mode_10d`, splits $2/4$ on `student_t_10d`, and wins only $1/4$ on `student_t_mix_10d` and `neals_funnel_10d`.

Without target-specific tuning, Phase 1 sets mean terminal $alpha_K = 1.677$ on `student_t_10d`, $1.673$ on `student_t_mix_10d`, $1.986$ on `gmm_4mode_10d` (two seeds reaching Gaussian $2.0$ and two finishing at $1.989$ and $1.956$), $2.000$ on `rosenbrock_10d` (all four seeds), and $1.758$ on `neals_funnel_10d`. For `Adaptive Lévy-Curl + WFR`, mean $beta_(K/2)$ shifts from $0.354$ to $0.486$--$0.548$ on the Student-$t$ targets, $0.373$ on `neals_funnel_10d`, and $0.269$--$0.301$ on GMM and Rosenbrock. Across all five targets and all four adaptive variants, indicative post-JIT combined Phase 1 + Phase 2 CPU wall time (mean of three single-shot runs, seeds 1 to 3, excluding $6.7$--$10.7$ s of XLA compilation) is $0.28$--$0.69$ s ($0.32$--$0.69$ s for `Adaptive Lévy-Curl + WFR`, varying $2 times$ across targets, vs. $0.27$--$0.76$ s for `Gaussian Bridge`).

Finally, comparing the uncalibrated fixed-$alpha = 1.75$ configurations (`Lévy Only` and `Lévy + Curl`) against the partial-resampling and adaptive configurations shows that the uncalibrated non-cloning variants suffer severe weight concentration on `gmm_4mode_10d` and `rosenbrock_10d` (terminal ESS $0.1%$--$0.4%$, with Rosenbrock terminal Pareto $khat = 6.86$ for `Lévy Only` and $7.73$ for `Lévy + Curl`).

== Heavy-Tailed, Anisotropy, and Curl-Isolation Stress Suite

To sharpen the separation between heavy-tailed base distributions, dynamic $alpha_k < 2$ subordination, and the skew-symmetric curl gauge at $K = 24, N = 1024$ (4 seeds), we add a four-target 10D stress suite (each normalized with exact $log Z = 0$ and exact ground-truth samplers):
- `cauchy_shifted_10d`: 10D shifted anisotropic Multivariate Cauchy ($nu = 1.0$, infinite mean and variance, location $(3.5, -3.5, 2.5, -2.5, 1.5, -1.5, 0, 0, 0, 0)$, diagonal scales $0.5$ to $2.0$);
- `student_t_far6_10d`: four-mode asymmetric 10D Student-$t$ ($nu = 1.5$, scale $0.8$) mixture with wider barrier separation at $(plus.minus 6, plus.minus 6, 0, dots, 0)$ and weights $(0.15, 0.25, 0.35, 0.25)$;
- `aniso_rot_gauss_10d`: 10D rotated Gaussian with condition number $kappa = 400$ (eigenvalues geometrically spaced on $[1/20, 20]$);
- `twisted_banana_10d`: 10D Haario-style curved banana ($x_0 ~ Normal(0, 4^2)$, $x_1 | x_0 ~ Normal(0.08(x_0^2 - 16), 0.35^2)$, $x_j | x_0 ~ Normal(0.04(-1)^j (x_0^2 - 16), 0.5^2)$ for $j >= 2$).

We compare six methods over 4 seeds: an uncalibrated origin-centered `Full-Gaussian + WFR` baseline (Gaussian base $Normal(0, 1.6^2 I_d)$, $alpha_k equiv 2$, curl on, energy-spread $beta_k$, antithetic pairing, partial resampling; disabling base adaptation), the matched $2 times 2$ calibrated Student-$t$-base factorial cross (`t-Base Gauss (No Curl)`, which uses the same settings as `Adapt. Gauss (No Curl)` in @tab:ablation, `t-Base Gauss + Curl`, `Adapt. Lévy (No Curl)`, and `Adaptive Lévy-Curl + WFR`), and weighted 4-seed `BlackJAX SMC` ($N = 512$, 5 RWMH steps per temperature, target ESS $0.75$). Laplace preconditioning is omitted from the stress suite because a $kappa = 400$ Gaussian (`aniso_rot_gauss_10d`) is solved analytically by the Laplace preconditioner. @tab:stress and @fig:stress summarize all 96 runs.

#figure(
  include "../results/tables/stress_suite.typ",
  caption: [Four-seed ($K = 24, N = 1024$ for bridges; $N = 512$ for weighted BlackJAX SMC) heavy-tail, anisotropy, and curl-isolation stress suite across four normalized 10D targets ($log Z = 0$). Exact-vs-exact finite-sample 1-SWD reference diagnostics (comparing $1{,}024$-draw clouds; Cauchy has infinite population first moment, so its 1-SWD is a finite-sample diagnostic only, and 1-SWD on `student_t_far6_10d` is noisy) are $4.674 plus.minus 1.323$ (`cauchy_shifted_10d`), $0.396 plus.minus 0.056$ (`student_t_far6_10d`), $0.093 plus.minus 0.008$ (`aniso_rot_gauss_10d`), and $0.075 plus.minus 0.005$ (`twisted_banana_10d`).],
) <tab:stress>

#figure(
  image("../results/figures/fig4_stress_suite.svg", width: 96%),
  caption: [Four-seed $log Z$ RMSE across the heavy-tailed, separated-mode, anisotropic, and curved-ridge stress targets. Calibrated Student-$t$ bases outperform origin-centered `Full-Gaussian + WFR` (which disables base adaptation) on shifted Cauchy, while `t-Base Gauss + Curl` attains the lowest RMSE on `student_t_far6_10d` ($2/4$ wins for `Adaptive Lévy-Curl + WFR` vs. `Full-Gaussian + WFR`).],
) <fig:stress>

*Pooled $2 times 2$ factorial summary across all nine targets.* Pooling paired $|log Zhat|$ comparisons over all 9 targets (5 main + 4 stress, 4 seeds each $= 72$ comparisons per factor) shows no overall benefit from either truncated $alpha_k < 2$ subordination or the skew-symmetric drift term:
- *Truncated subordination vs. Gaussian ($alpha_k equiv 2$):* wins $24/72$ ($33%$) paired comparisons overall: $12/36$ without curl ($5/20$ main, $7/16$ stress) and $12/36$ with curl ($8/20$ main, $4/16$ stress). Besides `neals_funnel_10d` ($0/4$ without curl), subordination loses $0/4$ with curl on `student_t_far6_10d` (mean difference $+0.129$) and $0/4$ without curl on `twisted_banana_10d` (mean difference $+0.546$).
- *Skew-symmetric drift vs. no curl:* wins $36/72$ ($50%$) paired comparisons overall: $17/36$ under Gaussian noise ($9/20$ main, $8/16$ stress) and $19/36$ under truncated subordination ($11/20$ main, $8/16$ stress).

On shifted anisotropic 10D Cauchy ($nu = 1.0$) in @tab:stress and @fig:stress, the four calibrated Student-$t$-base configurations achieve 4-seed finite-sample $log Z$ RMSE $0.077$--$0.152$ (`Adaptive Lévy-Curl + WFR` at $0.144$, bias $-0.030$, vs. uncalibrated `Full-Gaussian + WFR` at $0.360$ and `BlackJAX SMC` at $1.355$). However, because $nu_0 >= 2.2 >= 2 nu = 2.0$, the population variance of $Zhat_N$ is infinite on this target (consistent with $khat in [0.46, 0.71]$), and within the calibrated $2 times 2$ cross `t-Base Gauss (No Curl)` achieves $0.077$ RMSE while dynamic $alpha_k < 2$ without curl worsens bias ($-0.016 -> -0.068$) and doubles RMSE ($0.077 -> 0.152$), winning $1/4$ paired seeds in both curl pairs. On `student_t_far6_10d` ($plus.minus 6$ separation), `Adaptive Lévy-Curl + WFR` has RMSE $0.342$ (vs. $1.376$ for `BlackJAX SMC`, $3/4$ wins, and $0.216$ for `t-Base Gauss + Curl`, $0/4$ wins).

On `aniso_rot_gauss_10d` ($kappa = 400$), relative to `t-Base Gauss (No Curl)` (RMSE $0.196$, 1-SWD $0.23 plus.minus 0.11$), `Adapt. Lévy (No Curl)` achieves $0.057$ RMSE ($4/4$ paired wins, one-sided sign-test $p = 0.0625$, diff $-0.126 plus.minus 0.108$) and `t-Base Gauss + Curl` achieves $0.077$ RMSE ($4/4$ paired wins, diff $-0.098 plus.minus 0.088$). Combining both (`Adaptive Lévy-Curl + WFR`, RMSE $0.212$) is indistinguishable from the control ($0.196$) and wins $1/4$ vs. `Adapt. Lévy (No Curl)`. Across 24 stress-suite paired contrasts with 4 seeds each, about three $4/4$ or $0/4$ outcomes are expected by chance; seven were observed (four favorable, three unfavorable).

On the light-tailed curved banana (`twisted_banana_10d`), `Full-Gaussian + WFR` attains the lowest RMSE ($0.440$, 1-SWD $0.53 plus.minus 0.06$), whereas all Student-$t$ and subordinated variants incur higher RMSE ($0.721$--$1.383$). Although `BlackJAX SMC` has a higher 4-seed RMSE ($1.473$) due to one outlier seed ($-2.71$), SMC has smaller mean bias ($-0.591$ vs. $-0.851$) and wins $3/4$ paired seeds against `Adaptive Lévy-Curl + WFR`.

Because the implemented truncated $alpha_k < 2$ kernel shrinks typical step variance ($0.27 times$--$0.45 times$ median Brownian at $K = 24$) rather than taking large jumps, any gain on `aniso_rot_gauss_10d` is confounded with smaller early step sizes, while a calibrated Student-$t$ base with Gaussian transitions ($alpha_k equiv 2$) matches or beats it on most targets.

== Multi-Seed External Comparison and `posteriordb` Validation

We run a 4-seed external comparison evaluating Adaptive Lévy-Curl Transport ($K = 24$, $N = 1024$, $51{,}200$ rollout target value-and-gradient evaluations, excluding optional BFGS and Hessian evaluations when Laplace preconditioning is enabled) alongside BlackJAX Adaptive Tempered SMC ($N = 512$ particles, 5 gradient-free isotropic RWMH steps per temperature with fixed step size $0.5 / sqrt(d) = 0.158$ at $d = 10$, target ESS $0.75$, isotropic Gaussian prior $Normal(0, 2.5^2 I_d)$, evaluated using its *weighted* terminal empirical measure after verifying $beta_"final" = 1.0$) @delmoral2006sequential @chopin2020introduction and BlackJAX Window-Adapted NUTS (4 parallel chains, 300 warmup and 400 sampling steps per chain). We evaluate four 10D analytical targets (`student_t_10d`, `student_t_mix_10d`, `gmm_4mode_10d`, and `neals_funnel_10d`, true $log Z = 0$) and three `posteriordb` posteriors (`low_dim_gauss_mix`, $d = 5$; `eight_schools_noncentered`, $d = 10$; and `blr`, $d = 6$). On the three `posteriordb` models, we also evaluate Frozen Phase-1 Laplace affine preconditioning across three matched 4-seed controls: $K = 0$ Laplace Student-$t_5$ importance sampling (`Laplace t5 IS`, $N = 1{,}024$ density evaluations), `Laplace + Adapt. Gauss` ($alpha_k equiv 2.0$, curl off), and `Laplace + Lévy-Curl` (dynamic $alpha_k$, curl on), reported in @tab:sota_pdb and @tab:laplace_pdb. For `posteriordb`, we score weighted draws against reference posterior means $mu_j^"ref"$ and standard deviations $sigma_j^"ref"$ via $"RMS " z = sqrt(frac(1, d) sum_(j=1)^d ((hat(mu)_j - mu_j^"ref") / sigma_j^"ref")^2)$ and $"SD err" = sqrt(frac(1, d) sum_(j=1)^d ((hat(sigma)_j - sigma_j^"ref") / sigma_j^"ref")^2)$.

*1D quadrature evidence references and normalizing-constant convention.* For `eight_schools_noncentered` and `blr`, marginalizing the linear-Gaussian parameters reduces $Z$ to a 1D integral over the positive scale parameter. Using `scipy.integrate.quad` (tolerance $10^(-12)$) under the JAX log-densities, we obtain reference values $log Z = -32.004495$ (`eight_schools_noncentered`) and $log Z = -195.660736$ (`blr`). In these implementations, the positive-scale priors evaluate full `Cauchy(0, 5)` and `Normal(0, 10^2)` densities on $(0, infinity)$ (omitting the factor of $2$ relative to normalized half-distributions), and `low_dim_gauss_mix` omits the `Beta(5, 5)` normalizing constant; all samplers evaluate these same functions.

*Budget and kernel scope note.* @tab:sota_pdb compares methods with unmatched budgets and transition kernels: Adaptive Lévy-Curl uses $51{,}200$ value-and-gradient evaluations, whereas BlackJAX Adaptive SMC uses gradient-free isotropic RWMH ($0.5 / sqrt(d)$ step size not scaled to the particle cloud, roughly $12{,}000$ density evaluations on `student_t_10d`), and `Laplace t5 IS` uses $1{,}024$ density evaluations. No gradient-based SMC or neural transport competitor (CMCD, NETS, SCLD) is run at matched budget. @tab:laplace_pdb and @tab:stress provide budget-matched bridge controls.

#figure(
  include "../results/tables/sota_posteriordb.typ",
  caption: [Four-seed external comparison of origin-centered Adaptive Lévy-Curl Transport ($K = 24, N = 1024$), Frozen Phase-1 Laplace-preconditioned controls (`Laplace t5 IS`, `Laplace + Adapt. Gauss`, `Laplace + Lévy-Curl`), weighted gradient-free RWMH BlackJAX Adaptive Tempered SMC ($N = 512$, completed to $beta = 1$), and BlackJAX Window-Adapted NUTS. Top four targets report 4-seed mean $plus.minus$ SD weighted 1-SWD, responsibility Mode TVD, and $log Z$ RMSE against exact $log Z = 0$. Bottom three `posteriordb` models report 4-seed mean $plus.minus$ SD weighted `RMS z`, `SD err`, and mean $log Zhat_N$ with 4-seed RMSE against exact 1D quadrature in parentheses for `eight_schools_nc` ($-32.004$) and `blr` ($-195.661$) and mean $plus.minus$ SD for `low_dim_gauss_mix`.],
) <tab:sota_pdb>

#figure(
  include "../results/tables/laplace_posteriordb.typ",
  caption: [Four-seed ($N_"exec" = 1024$) comparison of Frozen Phase-1 Laplace affine preconditioning across `posteriordb` models: $K = 0$ Laplace $t_5$ importance sampling vs. $K = 24$ whitened adaptive bridges (`Laplace + Adapt. Gauss` and `Laplace + Lévy-Curl`). Columns report $log Z$ RMSE and bias against exact 1D quadrature (`blr`: $-195.661$, `eight_schools_nc`: $-32.004$; mean $plus.minus$ SD for `low_dim_gauss_mix`), mean terminal ESS, Pareto $khat$, `RMS z`, and `SD err`.],
) <tab:laplace_pdb>

On `gmm_4mode_10d` (@tab:sota_pdb), Adaptive Lévy-Curl achieves 1-SWD $0.24 plus.minus 0.09$, Mode TVD $0.098 plus.minus 0.040$, and $log Z$ RMSE $0.305$ ($khat = 0.41$, ESS $38%$). Per-chain mode occupancy confirms that all 16 BlackJAX NUTS chains across all 4 seeds stayed trapped in single modes ($400/400$ draws per chain; mean $Rhat = 7.36$, TVD $0.269 plus.minus 0.112$, 1-SWD $0.59 plus.minus 0.29$), while un-tuned RWMH BlackJAX SMC incurs $log Z$ RMSE $2.133$, 1-SWD $1.04 plus.minus 0.26$, and TVD $0.464 plus.minus 0.163$. On `student_t_mix_10d` ($nu = 1.5$), heavy tails allow NUTS chains to traverse all four modes ($Rhat = 1.02$, 1-SWD $0.51 plus.minus 0.06$, TVD $0.085 plus.minus 0.028$); Adaptive Lévy-Curl obtains Mode TVD $0.147 plus.minus 0.051$ and $log Z$ RMSE $0.144$ ($khat = 0.61$, ESS $21%$, vs. $0.921$ for RWMH SMC). On `student_t_10d`, Adaptive Lévy-Curl matches NUTS on 1-SWD ($0.15 plus.minus 0.01$) with $log Z$ RMSE $0.072$ (vs. $0.888$ for RWMH SMC at ~12,000 density evals). On `neals_funnel_10d`, Adaptive Lévy-Curl trails both RWMH SMC and NUTS (1-SWD $5.35 plus.minus 2.08$, $log Z$ RMSE $1.109$ vs. $1.89 plus.minus 0.03$ and $0.896$ for SMC and $1.00 plus.minus 0.09$ for NUTS with 23 total divergences across 4 seeds), despite reporting mean $khat = 0.27$ under heavy cloning.

On `blr`, the posterior has $sigma_j in [0.001, 0.077]$ with $ell(0) = -653{,}514$, so both origin-centered bridges fail across all 4 seeds (`Adaptive Lévy-Curl`: RMS $z = 75.1 plus.minus 3.1$, $log Zhat_N = -452.0$, 4-seed RMSE $256.5$ nats, flagged by $khat = 4.34$; BlackJAX SMC: RMS $z = 91.9 plus.minus 9.3$, RMSE $248.2$ nats). Enabling Frozen Phase-1 Laplace preconditioning (which also changes base scale from $1.6$ to $1.25$ and $nu_0$ from $2.5$ to $3.0$) reduces `Laplace + Lévy-Curl`'s 4-seed RMSE on `blr` from $256.5$ to $0.108$ nats (@tab:laplace_pdb: bias $+0.027$, ESS $74.6%$, $khat = 0.14$, RMS $z = 0.062 plus.minus 0.050$, SD err $0.045 plus.minus 0.024$). However, because `blr` and `low_dim_gauss_mix` are locally nearly Gaussian around their MAP modes, $K = 0$ `Laplace t5 IS` alone reaches $0.015$ RMSE on `blr` (ESS $73.0%$, $khat = -0.68$) at $1/50$ the evaluation cost ($1{,}024$ vs. $51{,}200$), and `Laplace + Adapt. Gauss` reaches $0.057$ RMSE. On `low_dim_gauss_mix` (whose posterior scales $0.015$--$0.055$ also sit below origin-centered floors, and for which no quadrature reference $log Z$ is computed), preconditioning stabilizes $log Zhat_N$ from $-2227.70 plus.minus 206.20$ to $-2123.49 plus.minus 0.04$ while cutting RMS $z$ from $21.6 plus.minus 42.2$ to $0.040 plus.minus 0.024$ (`Laplace t5 IS` achieves $83.0%$ ESS).

On the non-Gaussian hierarchical posterior `eight_schools_noncentered` ($log Z = -32.004$), $K = 0$ `Laplace t5 IS` collapses across all 4 seeds (ESS $0.8%$, $khat = 1.22$, $log Z$ RMSE $0.857$, RMS $z = 0.352 plus.minus 0.116$, SD err $0.168 plus.minus 0.058$). Adding the $K = 24$ bridge restores high terminal ESS, and `Laplace + Lévy-Curl` attains $0.474$ 4-seed $log Z$ RMSE (bias $-0.352$, ESS $39.6%$, terminal $khat = 0.11$, RMS $z = 0.128 plus.minus 0.040$, SD err $0.100 plus.minus 0.035$) compared with `BlackJAX SMC` ($1.056$, RMS $z = 0.490 plus.minus 0.157$), origin-centered `Adaptive Lévy-Curl` ($1.163$), and `Laplace + Adapt. Gauss` ($1.359$, bias $-0.887$, RMS $z = 0.156 plus.minus 0.073$). Note that seed 1 drives $92.8%$ of `Laplace + Adapt. Gauss`'s squared error (on the other three seeds, `Laplace + Adapt. Gauss` has RMSE $0.42$ vs. $0.54$ for `Laplace + Lévy-Curl`, and paired wins are $2/4$), the two bridges also differ in curl, and terminal $khat$ remains unreliable after cloning. NUTS remains most accurate on posterior moments (RMS $z = 0.023 plus.minus 0.009$, SD err $0.036 plus.minus 0.009$, 3 total divergences) when normalizing constants are not needed.

To check finite-$K$, finite-$N$ unbiasedness under Laplace preconditioning, we freeze Phase 1 once on `blr` and run 64 independent Phase-2 replicates at $N = 64$. This yields $overline(Zhat / Z) = 1.0570 plus.minus 0.0582$ ($z = 0.98$, $|log overline(Zhat) - log Z| = 0.0554$ nats, single-run RMSE $0.341$ nats), consistent with Theorems 1 and 2 on this near-Gaussian target (excluding biases larger than roughly $12%$--$17%$, though not exercising frequent cloning, gradient clipping, taming, or $alpha_k < 2$ in a hard regime).

= Conclusion

Several limitations bound what these experiments establish. First, across the matched $2 times 2$ factorial cross over all nine 10D targets, neither truncated $alpha_k < 2$ subordination ($24/72$ paired wins, with $0/4$ cells on `student_t_far6_10d`, `twisted_banana_10d`, and `neals_funnel_10d`) nor the skew-symmetric drift ($36/72$ wins) improves accuracy overall, and the implemented kernel shrinks typical step variance ($0.27 times$--$0.45 times$ median Brownian) rather than taking heavy-tailed jumps. Second, external BlackJAX SMC uses an un-tuned isotropic RWMH kernel at a smaller evaluation budget, and no gradient-based SMC or neural transport competitor was run at matched budget. Third, Theorems 1 and 2 guarantee unbiasedness of $Zhat_N$ without guaranteeing finite second moments: on shifted Cauchy ($nu = 1$), clamping $nu_0 >= 2.2 >= 2 nu$ gives infinite population variance. Fourth, all runs use $d <= 10$, $K = 24$, $N = 1024$, and 4 seeds with fixed hyperparameters, and the 64-replicate unbiasedness check ($overline(Zhat / Z) = 1.057 plus.minus 0.058$) is consistent with Theorem 2 only in an easy near-Gaussian regime on `blr`.

Within those bounds, the adaptive Student-$t$ base, energy-spread annealing schedule, and partial tempered resampling package accounts for the main accuracy gains over fixed bridges (cutting Rosenbrock $log Z$ RMSE from $5.213$ to $1.978$--$2.331$ and GMM RMSE from $0.553$ to $0.202$--$0.305$ in $0.28$--$0.69$ s post-JIT CPU time, while trailing RWMH SMC and NUTS on Neal's funnel). On `posteriordb`, frozen Phase-1 Laplace preconditioning stabilizes `blr` ($256.5 -> 0.108$ nats), though $K = 0$ `Laplace t5 IS` reaches $0.015$ RMSE at $1/50$ the cost; on non-Gaussian `eight_schools_noncentered`, the preconditioned bridge reaches $0.474$ RMSE vs. $0.857$ for `Laplace t5 IS` and $1.359$ for Gaussian-noise bridges (driven by one outlier seed). Open directions include scaling the dense $O(K d^3)$ covariance controls to $d >= 100$, designing genealogy-preserving cloning triggers, and running matched-budget comparisons against gradient-based SMC and neural transport baselines with 20+ seeds.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#heading(numbering: none)[Appendix A: Mean Log-Weight Expansion and Skew-Symmetric Drift Invariance]

The following asymptotic result (not used by the algorithm or finite-$K$ unbiasedness proofs) analyzes the mean incremental log-weight under bounded-gradient regularity. Among our experimental targets, *only* the Student-$t$ family (`student_t_10d`, `student_t_mix_10d`, `student_t_far6_10d`, `cauchy_shifted_10d`) satisfies its bounded-gradient hypotheses; GMM, Rosenbrock, Neal's funnel, rotated Gaussians, twisted banana, `posteriordb` models, and Gaussian bases have unbounded gradients.

#theorem(title: "Mean Log-Weight Expansion and Untamed Skew-Symmetric Drift Invariance")[
  Let $beta in C^2 ([0, 1])$ be an annealing schedule with $beta_k = beta(t_k)$, $t_k = k / K$, and $h = Delta t_k = 1 / K -> 0$. Suppose $log p_0, ell in C^4 (RR^d)$ have bounded derivatives of orders $1$ through $4$, the untamed ($kappa_"tame" = 0$, unclipped) control velocity $v(x, t; s)$ is smooth with bounded value and bounded derivatives up to order $3$ in $(x, t, s)$, and the covariance controls $C_k = L_k L_k^top$ satisfy $c_0 I_d prec.eq C_k prec.eq c_1 I_d$ uniformly in $K$ for constants $0 < c_0 <= c_1 < infinity$. Fix a departure state $x = x_(k-1)$, evaluation time $t = t_(k-1)$ (writing $v_t (x) := v(x, t_k; s_t (x))$), tail index $alpha_k in (1, 2]$, and capped subordinator value $tau_k in [tau_min, tau_max]$, with $sigma_k^2 = 2 h^(2/alpha_k) tau_k$. Then:
  1. *Pathwise score cancellation and conditional-expectation expansion.* The leading score-displacement terms $plus.minus frac(1, 2) Delta x^top (s_(k-1) (x_(k-1)) + s_k (x_k))$ cancel in $log G_k$ for every draw of $tau_k$. Writing $Delta x = sigma_k L_k epsilon_k + Delta mu_k^+$ with $epsilon_k ~ Normal(0, I_d)$ and taking the conditional expectation over $epsilon_k$ eliminates the zero-mean quadratic fluctuation and all odd Gaussian moments, yielding for fixed $x$ (uniformly over $tau_k in [tau_min, tau_max]$):
     $
       EE[log G_k | x_(k-1) = x, tau_k] = h (partial_t log tilde(gamma)_t (x) + nabla dot v_t (x) + v_t (x)^top s_t (x)) + O(h^(3 - 2/alpha_k)),
     $
     where $3 - 2/alpha_k in (1, 2]$ for $alpha_k in (1, 2]$ (recovering $O(h^2)$ at $alpha_k = 2$).
  2. *Weighted-divergence invariance of the untamed skew-symmetric drift.* For $w_k^"curl" (x) = tilde(J)_k s_k (x)$ acting on the raw untamed score $s_k = nabla log tilde(gamma)_k$ with $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, both $nabla dot (tilde(J)_k s_k (x)) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k (x)) equiv 0$ and $(tilde(J)_k s_k (x))^top s_k (x) equiv 0$ hold for all $x in RR^d$, so $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$ and the skew-symmetric drift contributes zero to the leading-order mean of $log G_k$.
]

#proof[
  Write $Delta x = x_k - x$, $A_k = C_k^(-1)$, $s^+ = s_(k-1) (x)$, $s^- = s_k (x_k)$, $v^+ = v(x, t_k; s^+)$, and $v^- = v(x_k, t_k; s^-)$. Because $alpha_k in (1, 2]$ and $tau_k in [tau_min, tau_max]$, we have $sigma_k = O(h^(1/alpha_k))$ and $sigma_k^2 = O(h^(2/alpha_k)) = O(h)$, so $Delta mu_k^+ = frac(1, 2) sigma_k^2 C_k s^+ + h v^+ = O(h)$ given $(x, tau_k)$, and $EE[norm(Delta x)^p | x, tau_k] = O(sigma_k^p)$ for $p >= 1$. Expanding the quadratic form difference in @eq:logg and applying a fourth-order trapezoidal Taylor expansion to $log tilde(gamma)_(t+h)(x + Delta x) - log tilde(gamma)_t(x)$ gives remainder $|R_"trap"| <= C(x) (h^2 + h norm(Delta x) + norm(Delta x)^4)$ for fixed $x$ (since $ell - log p_0$ need not be globally bounded). The $plus.minus frac(1, 2) Delta x^top (s^+ + s^-)$ terms cancel pathwise; taking conditional expectation over $epsilon_k$ and expanding $v^- - v^+$ and the remaining drift-norm difference yields $EE[log G_k | x, tau_k] = h (partial_t log tilde(gamma)_t (x) + nabla dot v_t (x) + v_t (x)^top s_t (x)) + O(h^(3 - 2/alpha_k))$ uniformly over $tau_k in [tau_min, tau_max]$. For part (2), skew-symmetry $tilde(J)_k^top = -tilde(J)_k$ implies $tr(tilde(J)_k nabla^2 log tilde(gamma)_k) equiv 0$ and $s_k^top tilde(J)_k s_k equiv 0$, hence $nabla dot (tilde(gamma)_k tilde(J)_k s_k) equiv 0$.
]
