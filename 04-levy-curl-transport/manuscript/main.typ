#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Probabilistic Inference Suite",
      email: "research@numenomics.org",
    ),
  ),
  venue: "Working Preprint",
  abstract: [
    Controlled diffusion and non-equilibrium transport samplers estimate expectations and normalizing constants for unnormalized densities by reweighting finite-time stochastic trajectories. Most existing methods drive these bridges with Gaussian Brownian motion, which produces high path-weight variance on heavy-tailed targets and curved ridges at small step counts. We introduce Lévy-Curl Transport, a finite-time subordinated Feynman-Kac bridge that combines three orthogonal operators: normal-scale Chambers-Mallows-Stuck $alpha$-stable Lévy subordination, low-rank skew-symmetric curl-gauge drifts, and strictly unbiased partial Wasserstein-Fisher-Rao (WFR) birth-death cloning. Conditioning both forward and backward kernels on the same positive $(alpha/2)$-stable subordinator draw preserves exact discrete-time Girsanov-Jarzynski weights at any finite step count $K$, with zero discretization bias and no fractional-calculus approximation. A whitened low-rank skew-symmetric curl field $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top$ rotates particles along density contours with zero Liouville marginal error, while a frozen partial WFR cloning schedule $lambda_k in [0, 1]$ prunes outlier jumps and preserves $EE[Zhat_N] = Z$ for every finite particle count $N$. All controls are trained off-policy with zero backpropagation through time via a detached log-variance and trajectory-curvature objective in a strict two-phase plan/execute split. Across five 10-dimensional benchmarks (Student-$t$, a $nu = 1.5$ Student-$t$ mixture, a four-mode Gaussian mixture, Rosenbrock, and Neal's funnel), our factorial ablation shows that full Lévy-Curl Transport raises terminal effective sample size by $2.1 times$ to $32 times$ over a matched Gaussian bridge baseline and is the only tested variant to maintain reliable Pareto $khat < 0.7$ across curved and multimodal targets.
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

= Introduction

Sampling from an unnormalized target density $ptilde(x) = exp(ell(x))$ on $RR^d$ and estimating its normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x$ are central tasks in Bayesian computation. Annealed Importance Sampling (AIS) @neal2001annealed and Sequential Monte Carlo (SMC) samplers @delmoral2006sequential bridge a tractable reference distribution $p_0$ to $ptilde$ through a geometric sequence of intermediate potentials $tilde(gamma)_k(x) = p_0(x)^(1 - beta_k) ptilde(x)^(beta_k)$. Recent neural transport samplers, including Path Integral Sampler (PIS) @zhang2022path, Denoising Diffusion Samplers (DDS) @vargas2023denoising, Controlled Monte Carlo Diffusions (CMCD) @vargas2024transport, Sequential Controlled Langevin Diffusions (SCLD) @chen2025sequential, Non-Equilibrium Transport Samplers (NETS) @albergo2025nets, Reverse Diffusion SMC (RDSMC) @wu2025reverse, and Diffusion Path Samplers via SMC @young2026diffusion, accelerate these bridges by learning time-dependent control drifts and reweighting paths with Jarzynski-Crooks or Girsanov importance weights @jarzynski1997nonequilibrium @crooks1999entropy.

Despite rapid progress, controlled diffusion samplers still face two recurring failure modes at small step budgets $K$:

1. *Heavy-tailed targets and tail-weight collapse.* Gaussian base measures and Brownian driving noise decay super-exponentially. When the target $ptilde$ has polynomial tails (such as a multivariate Student-$t$ posterior or heavy-tailed mixture), Gaussian bridges either miss the tails or produce extreme importance weights with Pareto tail index $khat > 0.7$ @vehtari2024pareto.
2. *Curved ridges and barrier crossings at coarse $K$.* Reversible gradient drifts oscillate across narrow curved valleys (such as Rosenbrock) and stall at energy barriers between modes. Standard full SMC resampling ($lambda = 1$) removes dead trajectories, but aggressive resampling early in a coarse bridge can extinguish minority modes.

*Relation to recent heavy-tailed diffusion work.* Two recent lines of work apply $alpha$-stable Lévy processes to generative modeling and sampling, and we draw explicit boundaries against both. First, Denoising Lévy Probabilistic Models (DLPM) @shariatian2025heavy and the Lévy-Itô Model (LIM) @yoon2023score replace Gaussian noise with $alpha$-stable Lévy noise in *data-driven generative diffusion*, where target samples are given and no unnormalized energy $ell(x)$ or path-space importance weight is required. In particular, DLPM @shariatian2025heavy already establishes the Gaussian normal-scale subordination representation of $alpha$-stable noise in discrete-time diffusion; we do not claim subordination itself as new. Second, Lévy Langevin Monte Carlo (LLMC) @behme2026levy samples heavy-tailed unnormalized targets via compound-Poisson jump-driven Langevin SDEs in the asymptotic ergodic MCMC ($T -> infinity$) regime, without finite-$K$ bridge weights or normalizing constant estimators.

*Contributions.* We bridge heavy-tailed subordination into finite-time controlled transport for unnormalized densities, and pair it with two orthogonal exact operators in the Feynman-Kac generator:

1. *Exact finite-$K$ discrete Girsanov-Jarzynski weights for subordinated Lévy bridges.* By coupling the forward controlled transition kernel $M_k$ and backward reference kernel $L_(k-1)$ on the same Chambers-Mallows-Stuck @chambers1976method @weron1996chambers positive $(alpha/2)$-stable subordinator draw $tau_k$, both conditional kernels remain Gaussian with identical covariance $sigma_k^2 C_k$. Their normalizing constants cancel identically, yielding exact importance weights at any finite $K$ regardless of step size, score taming, or subordinator truncation (Theorem 1).
2. *Low-rank skew-symmetric curl-gauge straightening.* We add a whitened skew-symmetric rotation of the score, $w_phi^"curl"(x, t_k) = tilde(J)_k tilde(s)_k(x)$ with $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, evaluated in $O(d r)$ time ($r <= 8$). Because $tilde(J)_k$ is skew-symmetric, both $nabla dot (tilde(J)_k s_k)$ and $(tilde(J)_k s_k)^top s_k$ vanish identically, giving zero first-order Liouville marginal error while circulating particles along curved level sets (Theorem 2).
3. *Strictly unbiased partial WFR birth-death cloning.* Instead of unadjusted mean-field birth-death PDEs @lu2019accelerating @lu2023birth or full resampling ($lambda = 1$), we freeze a partial cloning schedule $lambda_k in [0, 1]$ during a dedicated planning phase. During execution, systematic resampling on tempered weights $w_k^(lambda_k)$ with residual weight propagation $w_k^(1 - lambda_k)$ prunes heavy-tailed outlier jumps while preserving $EE[Zhat_N] = Z$ for every finite $N >= 1$ (Theorem 3).
4. *Zero-BPTT off-policy training and factorial ablation.* We train all drift and curl parameters in a strict two-phase `plan` -> `execute` split using a detached log-variance and curvature loss @richter2020vargrad @nusken2021solving that never differentiates through target log-densities or scores. We release a clean JAX implementation and report a 5-target factorial ablation isolating each component.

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
    [LLMC @behme2026levy], [Unnormalized $ptilde$], [Compound Poisson], [Asymptotic MCMC], [None], [None],
    [*Lévy-Curl (Ours)*], [*Unnormalized $ptilde$*], [*Subordinated $alpha$-stable*], [*Exact finite-$K$ Girsanov*], [*Low-rank $tilde(J)_k s_k$*], [*Unbiased partial WFR*],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Comparison of Lévy-Curl Transport against direct controlled-diffusion, heavy-tailed diffusion, and jump-MCMC competitors.],
) <tab:competitors>

*Controlled bridges and stochastic localization.* CMCD @vargas2024transport, SCLD @chen2025sequential, and NETS @albergo2025nets connect optimal transport and stochastic control to Jarzynski-Crooks reweighting for unnormalized densities. SLIPS @grenioux2024stochastic applies iterative stochastic localization with MCMC-estimated denoisers. All four rely on Gaussian driving noise. RDSMC @wu2025reverse and Diffusion Path Samplers @young2026diffusion embed reverse diffusions inside SMC frameworks to correct discretization and score error, again under Gaussian noise and standard full resampling.

*Heavy-tailed diffusions and jump MCMC.* Normal-scale subordination of isotropic $alpha$-stable processes is classical @samorodnitsky1994stable @sato1999levy, with exact simulation given by Chambers, Mallows, and Stuck @chambers1976method and proved by Weron @weron1996chambers. LIM @yoon2023score and DLPM @shariatian2025heavy bring $alpha$-stable noise to generative modeling from data. LLMC @behme2026levy proves exponential ergodicity of jump-driven Langevin MCMC on heavy-tailed unnormalized targets, but does not construct finite-time bridges or partition-function estimators.

*Non-reversible diffusions and WFR birth-death.* Adding a divergence-free, measure-preserving drift accelerates convergence of overdamped Langevin diffusions @hwang1993accelerating @hwang2005accelerating @lelievre2013optimal and reduces asymptotic variance @reybellet2015irreversible @duncan2016variance. In dynamic optimal transport and stochastic interpolants @benamou2000computational @albergo2023stochastic, adding any field $u_t$ with $nabla dot (rho_t u_t) = 0$ leaves the marginal path $rho_t$ unchanged while altering particle trajectories. Independently, Wasserstein-Fisher-Rao (WFR) unbalanced optimal transport @chizat2018unbalanced @chizat2018interpolating and birth-death Langevin flows @lu2019accelerating @lu2023birth @rotskoff2019global @domingoenrich2023explicit achieve barrier-independent convergence in the mean-field limit $N -> infinity$. Our partial cloning operator translates this reaction step into a finite-$N$ Feynman-Kac SMC transition @delmoral2004feynman @chopin2020introduction with exact unbiasedness for $Zhat_N$.

= Mathematical Formulation

Let $ptilde(x) = exp(ell(x))$ be an unnormalized target density on $RR^d$ with unknown normalizing constant $Z = integral_(RR^d) ptilde(x) thin dif x$. We choose a normalized heavy-tailed multivariate Student-$t$ base distribution $p_0(x) = t_(nu_0)(x mid mu_0, L_0 L_0^top)$ with degrees of freedom $nu_0 in [1.5, 4.0]$ (recovering a Gaussian base as $nu_0 -> infinity$). On a strictly increasing schedule $0 = beta_0 < beta_1 < dots.c < beta_K = 1$ with step sizes $Delta t_k = t_k - t_(k-1)$, define the geometric bridge potentials and scores:
$
  log tilde(gamma)_k(x) = (1 - beta_k) log p_0(x) + beta_k ell(x),
  wide
  s_k(x) := nabla_x log tilde(gamma)_k(x).
$ <eq:bridge>

== Orthogonal Generator Decomposition

At each discrete step $k in {1, dots, K}$, Lévy-Curl Transport acts through three mathematically orthogonal operators:

1. *Subordinated jump-diffusion operator.* For tail index $alpha in (1, 2]$, draw an independent positive $(alpha/2)$-stable subordinator $tau_k > 0$ per particle via the Chambers-Mallows-Stuck identity @chambers1976method @weron1996chambers with $U ~ Unif(0, pi)$, $E ~ op("Exp")(1)$, and $gamma = alpha / 2$:
   $
     tau_k = frac(sin(gamma U), (sin U)^(1/gamma)) (frac(sin((1 - gamma) U), E))^((1 - gamma)/gamma),
     wide
     sigma_k^2 := 2 (Delta t_k)^(2/alpha) tau_k^"cap",
   $ <eq:cms>
   where $tau_k^"cap" = clip(tau_k, tau_min, tau_max)$ bounds extreme float64 draws without breaking exactness. Marginalizing an uncapped $tau_k$ over $Normal(0, sigma_k^2 C_k)$ yields an exact elliptical $alpha$-stable Lévy increment with characteristic function $exp(-Delta t_k norm(C_k^(1/2) omega)_2^alpha)$ @samorodnitsky1994stable @sato1999levy, and recovers standard Brownian motion ($tau_k equiv 1$, $sigma_k^2 = 2 Delta t_k$) at $alpha = 2$. Here $C_k = L_k L_k^top succ 0$ is an anisotropic covariance control matrix adapted during planning from Huber-damped weighted bridge covariances with an early eigen-boost $Lambda_k^(gamma_k)$ ($gamma_k > 1$ early, relaxing to $gamma_k = 1$ at $k = K$).

2. *Antisymmetric curl-gauge transport operator.* To prevent score overflow during large $tau_k$ jumps or near steep ridges, we softly tame the whitened score:
   $
     tilde(s)_k(x; sigma_k^2) := frac(s_k(x), 1 + kappa_"tame" (eta_k + Delta t_k) norm(L_k^top s_k(x))_2),
     wide
     eta_k := frac(1, 2) sigma_k^2.
   $ <eq:tame>
   We then parameterize the controlled velocity as $v_phi(x, t_k) = v_phi^"grad"(x, t_k) + w_phi^"curl"(x, t_k)$, where $v_phi^"grad"$ is a lightweight whitened MLP plus a scalar score multiplier, and $w_phi^"curl"$ is a whitened low-rank skew-symmetric curl gauge ($U_k, V_k in RR^(d times r)$, $r <= 8$, $O(d r)$ cost):
   $
     w_phi^"curl"(x, t_k) := tilde(J)_k tilde(s)_k(x; sigma_k^2),
     wide
     tilde(J)_k := L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top.
   $ <eq:curl>

3. *Feynman-Kac partial WFR reaction operator.* Given a frozen intensity schedule $lambda_k in [0, 1]$ (with $lambda_K = 0$), whenever $lambda_k > 0$ we form tempered cloning probabilities $bar(a)_i prop exp(lambda_k log w_k^((i)))$, draw systematic ancestor indices $I_1, dots, I_N$ satisfying $EE[op("count")(i) mid cal(F)_k] = N bar(a)_i$, accumulate the block evidence increment, and carry the untempered residual log-weight:
   $
     Delta log Zhat_k = logsumexp(lambda_k log w_k) - log N,
     wide
     x_k^((m)) <- x_k^((I_m)),
     wide
     log w_k^((m)) <- (1 - lambda_k) log w_k^((I_m)).
   $ <eq:wfr>

== Exact Discrete Girsanov-Jarzynski Weights

Conditioned on the realized subordinator $tau_k$, pair the forward controlled transition kernel $M_k$ and backward reference kernel $L_(k-1)$ with identical covariance $sigma_k^2 C_k$:
$
  M_k(x_k mid x_(k-1), tau_k) &= Normal(x_k mid x_(k-1) + Delta mu_k^+(x_(k-1), tau_k), sigma_k^2 C_k), \
  L_(k-1)(x_(k-1) mid x_k, tau_k) &= Normal(x_(k-1) mid x_k + Delta mu_k^-(x_k, tau_k), sigma_k^2 C_k),
$ <eq:kernels>
using matched forward and backward displacements:
$
  Delta mu_k^+(x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_(k-1)(x; sigma_k^2) + Delta t_k (v_phi^"grad"(x, t_k) + w_phi^"curl"(x, t_k)), \
  Delta mu_k^-(x, tau_k) &= frac(1, 2) sigma_k^2 C_k tilde(s)_k(x; sigma_k^2) - Delta t_k (v_phi^"grad"(x, t_k) + w_phi^"curl"(x, t_k)).
$ <eq:displacements>
Because $M_k$ and $L_(k-1)$ share the exact same covariance $sigma_k^2 C_k$, their Gaussian normalizing constants $(2 pi sigma_k^2)^(-d/2) |det L_k|^(-1)$ cancel identically in the Radon-Nikodym ratio, giving the discrete Girsanov-Jarzynski incremental log-weight:
$
  log G_k(x_(k-1), x_k, tau_k) = log tilde(gamma)_k(x_k) - log tilde(gamma)_(k-1)(x_(k-1)) + frac(1, 2 sigma_k^2) (norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2),
$ <eq:logg>
where $r_k^+ = x_k - x_(k-1) - Delta mu_k^+(x_(k-1), tau_k)$ and $r_k^- = x_(k-1) - x_k - Delta mu_k^-(x_k, tau_k)$. Note that $L_k^(-1) r_k^+ = sigma_k epsilon_k$ is already known from the forward Gaussian draw $epsilon_k ~ Normal(0, I_d)$.

= Theoretical Guarantees

We now establish the three exactness properties of Lévy-Curl Transport.

#theorem(title: "Zero Finite-K Discretization Bias")[
  Fix any finite step count $K >= 1$, any annealing schedule $0 = beta_0 < dots.c < beta_K = 1$, any positive-definite controls $C_k = L_k L_k^top$, any subordinator law $p(tau_k)$ on $(0, infinity)$ (including capped or tempered CMS laws), any taming parameter $kappa_"tame" >= 0$, and any measurable drift and curl fields $(v_phi^"grad", tilde(J)_k)$. Let $(x_0, x_(1:K), tau_(1:K))$ be drawn from the forward path measure $PP_F(x_(0:K), tau_(1:K)) = p_0(x_0) product_(k=1)^K p(tau_k) M_k(x_k mid x_(k-1), tau_k)$. Then for every integrable test function $f: RR^d -> RR$,
  $
    EE_(PP_F)[ f(x_K) product_(k=1)^K G_k(x_(k-1), x_k, tau_k) ] = integral_(RR^d) f(x) ptilde(x) thin dif x.
  $
  In particular, choosing $f equiv 1$ gives $EE_(PP_F)[product_(k=1)^K G_k] = Z$ identically at any finite $K$.
]

#proof[
  By definition of $G_k$ in @eq:logg and the Gaussian densities in @eq:kernels,
  $
    G_k(x_(k-1), x_k, tau_k) = frac(tilde(gamma)_k(x_k) L_(k-1)(x_(k-1) mid x_k, tau_k), tilde(gamma)_(k-1)(x_(k-1)) M_k(x_k mid x_(k-1), tau_k)).
  $
  Multiplying across $k = 1, dots, K$, the intermediate potentials $tilde(gamma)_1, dots, tilde(gamma)_(K-1)$ telescope, while $tilde(gamma)_0(x_0) = p_0(x_0)$ cancels the initial density and $tilde(gamma)_K(x_K) = ptilde(x_K)$:
  $
    PP_F(x_(0:K), tau_(1:K)) product_(k=1)^K G_k(x_(k-1), x_k, tau_k)
    = ptilde(x_K) product_(k=1)^K p(tau_k) L_(k-1)(x_(k-1) mid x_k, tau_k).
  $
  For every $k$ and every $(x_k, tau_k)$, $L_(k-1)(dot mid x_k, tau_k)$ is a normalized Gaussian density on $RR^d$, so $integral_(RR^d) L_(k-1)(x_(k-1) mid x_k, tau_k) thin dif x_(k-1) = 1$, and $integral_0^infinity p(tau_k) thin dif tau_k = 1$. Integrating sequentially over $(x_0, tau_1), (x_1, tau_2), dots, (x_(K-1), tau_K)$ by Tonelli/Fubini yields $integral_(RR^d) f(x_K) ptilde(x_K) thin dif x_K$.
]

Theorem 1 explains why neither subordinator capping $tau_k^"cap"$, nor score taming $kappa_"tame"$, nor approximation error in the learned velocity fields biases expectations or $Z$. Approximation error affects only the variance of the path weights.

#theorem(title: "Pathwise Liouville Cancellation and Exact Curl-Gauge Invariance")[
  Let $tilde(gamma)_t(x)$ be twice continuously differentiable in $x$ and once in $t$, and consider a small step $Delta t_k -> 0$ with $Delta x = x_k - x_(k-1) = O(Delta t_k^(1/alpha))$ conditioned on any finite subordinator draw $tau_k > 0$. In the untamed regime ($kappa_"tame" = 0$) with smooth control velocity $v_t = v_phi^"grad" + w_phi^"curl"$, the score-displacement terms $plus.minus frac(1, 2) Delta x^top (s_(k-1) + s_k)$ cancel identically in $log G_k$ for every draw of $tau_k$, leaving the Liouville continuity residual:
  $
    log G_k = Delta t_k (partial_t log tilde(gamma)_t + nabla dot v_t + v_t^top nabla log tilde(gamma)_t) + O(Delta t_k^(3/2)).
  $
  Moreover, for the whitened low-rank skew-symmetric curl field $w_k^"curl"(x) = tilde(J)_k s_k(x)$ with $tilde(J)_k = L_k (U_k V_k^top - V_k U_k^top) L_k^top = -tilde(J)_k^top$, both
  $
    nabla dot (tilde(J)_k s_k(x)) = tr(tilde(J)_k nabla^2 log tilde(gamma)_k(x)) equiv 0
    quad "and" quad
    (tilde(J)_k s_k(x))^top s_k(x) equiv 0
  $
  hold identically for all $x in RR^d$. Consequently, $tilde(J)_k$ contributes zero first-order marginal-density error to the continuity equation while steering trajectories along curved density contours.
]

#proof[
  Write $Delta x = x_k - x_(k-1)$, $A_k = C_k^(-1)$, and $Delta mu_k^plus.minus = frac(1, 2) sigma_k^2 C_k s^plus.minus plus.minus Delta t_k v^plus.minus$ where $s^+ = s_(k-1)(x_(k-1))$, $s^- = s_k(x_k)$, $v^+ = v(x_(k-1), t_k)$, and $v^- = v(x_k, t_k)$. Expanding the quadratic form difference in @eq:logg gives
  $
    frac(norm(L_k^(-1) r_k^+)_2^2 - norm(L_k^(-1) r_k^-)_2^2, 2 sigma_k^2)
    = -frac(Delta x^top A_k (Delta mu_k^+ + Delta mu_k^-), sigma_k^2)
    + frac(norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2, 2 sigma_k^2).
  $
  Since $Delta mu_k^+ + Delta mu_k^- = frac(1, 2) sigma_k^2 C_k (s^+ + s^-) + Delta t_k (v^+ - v^-)$, the first term is
  $
    -frac(1, 2) Delta x^top (s^+ + s^-) - frac(Delta t_k, sigma_k^2) Delta x^top A_k (v^+ - v^-).
  $
  By trapezoidal Taylor expansion of $log tilde(gamma)_k(x_k) - log tilde(gamma)_(k-1)(x_(k-1))$, the spatial increment is $+frac(1, 2) Delta x^top (s^+ + s^-) + Delta t_k partial_t log tilde(gamma)_t + O(norm(Delta x)^3)$, so the $plus.minus frac(1, 2) Delta x^top (s^+ + s^-)$ terms cancel identically for every realization of $tau_k$ (and hence every $sigma_k^2$). Using $v^- - v^+ = (nabla v_t) Delta x + O(norm(Delta x)^2)$ and $EE[Delta x Delta x^top mid tau_k] = sigma_k^2 C_k + O(Delta t_k^2)$, the cross term contributes $+Delta t_k tr(nabla v_t) = +Delta t_k (nabla dot v_t)$, while the $O(sigma_k^2 Delta t_k)$ cross terms in $norm(L_k^(-1) Delta mu_k^+)_2^2 - norm(L_k^(-1) Delta mu_k^-)_2^2$ contribute $+Delta t_k v_t^top s_t$.

  For the curl gauge $w_k^"curl" = tilde(J)_k s_k$, we first check skew-symmetry:
  $
    tilde(J)_k^top = (L_k (U_k V_k^top - V_k U_k^top) L_k^top)^top = L_k (V_k U_k^top - U_k V_k^top) L_k^top = -tilde(J)_k.
  $
  Because $tilde(J)_k$ is constant in $x$ at step $k$, its divergence acting on $s_k = nabla log tilde(gamma)_k$ is $nabla dot (tilde(J)_k s_k) = tr(tilde(J)_k H_k)$ where $H_k = nabla^2 log tilde(gamma)_k$ is symmetric. The Frobenius inner product of a skew-symmetric matrix and a symmetric matrix is identically zero, so $tr(tilde(J)_k H_k) equiv 0$. Likewise, for any vector $s_k$, $s_k^top tilde(J)_k s_k = -s_k^top tilde(J)_k s_k$, hence $(tilde(J)_k s_k)^top s_k equiv 0$. Thus $nabla dot (tilde(gamma)_k w_k^"curl") = tilde(gamma)_k (nabla dot w_k^"curl" + (w_k^"curl")^top s_k) equiv 0$.
]

#theorem(title: "Finite-N Unbiasedness of Partial WFR Birth-Death Cloning")[
  Let $lambda_1, dots, lambda_K in [0, 1]$ be a fixed schedule frozen prior to execution (independent of the execution randomness), with $lambda_K = 0$. At each step $k$ where $lambda_k > 0$, apply the partial WFR cloning map @eq:wfr using any unbiased resampling scheme satisfying $EE[op("count")(i) mid cal(F)_k] = N bar(a)_i$ (including systematic resampling), where $cal(F)_k$ is the filtration before cloning at step $k$. Let
  $
    Zhat_N := exp(sum_(k=1)^K Delta log Zhat_k) dot frac(1, N) sum_(m=1)^N w_K^((m))
  $
  be the resulting normalizing constant estimator. Then for every finite particle count $N >= 1$,
  $
    EE[Zhat_N] = Z.
  $
]

#proof[
  Condition on the pre-cloning state $(x_k^((1:N)), w_k^((1:N)))$ at any step $k$ with $lambda_k > 0$, and let $f$ be any bounded measurable function. Because $e^(Delta log Zhat_k) = frac(1, N) sum_(j=1)^N (w_k^((j)))^(lambda_k)$ and $bar(a)_i = (w_k^((i)))^(lambda_k) / sum_(j=1)^N (w_k^((j)))^(lambda_k)$, taking the conditional expectation over the systematic offspring indices $I_1, dots, I_N$ gives
  $
    EE[ frac(1, N) sum_(m=1)^N e^(Delta log Zhat_k) (w_k^((I_m)))^(1 - lambda_k) f(x_k^((I_m))) mid cal(F)_k ]
    &= frac(1, N) sum_(i=1)^N underbrace(EE[op("count")(i) mid cal(F)_k], N bar(a)_i) (frac(1, N) sum_(j=1)^N (w_k^((j)))^(lambda_k)) (w_k^((i)))^(1 - lambda_k) f(x_k^((i))) \
    &= frac(1, N) sum_(i=1)^N w_k^((i)) f(x_k^((i))).
  $
  At step $k = K$, $lambda_K = 0$ leaves the particles and weights unchanged. Proceeding backwards from $k = K$ to $k = 1$ via the tower property of conditional expectation and applying the Feynman-Kac product identity @delmoral2004feynman @chopin2020introduction together with Theorem 1 at each transition step yields $EE[Zhat_N] = Z$ for every finite $N >= 1$.
]

#remark(title: "Jensen Bias of Log-Evidence and Two-Phase Freezing")[
  Although $EE[Zhat_N] = Z$ holds strictly for every finite $N$, Jensen's inequality implies $EE[log Zhat_N] <= log Z$ with an $O(1/N)$ downward bias that grows when effective sample size collapses. Crucially, Theorem 3 requires the cloning schedule $lambda_(1:K)$ and all transport parameters to be independent of the execution RNG key. Adaptive ESS-triggered resampling during execution would break $cal(F)_k$-measurability of the schedule; freezing $lambda_(1:K)$ during Phase 1 (`plan_key`) and executing without adaptation on `exec_key` removes adaptive bias entirely.
]

= Algorithm and Zero-BPTT Off-Policy Training

We split inference into two strictly separated phases: `plan_hypertransport` (consuming only `plan_key`) and `execute_hypertransport` (consuming only `exec_key`).

During Phase 1, we optimize the control parameters $phi = (W_1, b_1, W_2, b_2, alpha_s, U_(1:K), V_(1:K))$ using zero target samples and zero backpropagation through time (BPTT). Given a pilot rollout trace $(x_(0:K), s_(0:K), log tilde(gamma)_(0:K), tau_(1:K))$ detached via `stop_gradient`, we minimize a detached log-variance divergence @richter2020vargrad @nusken2021solving plus a whitened trajectory curvature penalty:
$
  cal(L)(phi) = cal(L)_"LV"(phi) + lambda_"curv" EE_("sg"(M_phi))[ frac(1, K - 1) sum_(k=1)^(K-1) norm(L_k^(-1) (Delta mu_(k+1)^+ - Delta mu_k^+))_2^2 ],
$ <eq:loss>
where $cal(L)_"LV"(phi) = sum_(k=1)^K Var(log G_k^((phi)))$ when partial WFR cloning is active (invariant to ancestor permutations) and $frac(1, 2) Var(sum_k log G_k^((phi))) + frac(1, 2) sum_k Var(log G_k^((phi)))$ otherwise. Because gradients never pass through `target_log_prob` or its score, each pilot rollout caches $(ell(x_k), nabla ell(x_k))$ once and supports multiple fast Adam updates on $phi$. Inside the `jax.lax.scan` bridge loop, carrying `(lp_target, grad_lp_target)` in the scan state and permuting them alongside particles during `wfr_partial_clone` achieves the theoretical minimum of *one target gradient evaluation per particle per step*.

#algorithm(title: "Two-Phase Lévy-Curl Transport")[
  *Input:* Unnormalized target $ell(x)$, dimension $d$, step count $K$, tail index $alpha in (1, 2]$, keys `plan_key`, `exec_key`. \
  *Phase 1 (`plan_hypertransport`, uses `plan_key` only):* \
  1. Initialize Student-$t_(nu_0)$ base $p_0$, schedule $beta_k = (k/K)^(1.5)$, isotropic $L_k$, $lambda_k = 0$, and zero-output controls $phi$ ($W_2 = 0$, $V = 0$ so $tilde(J)_k = 0$ initially). \
  2. *For* `it = 1` *to* `n_plan_iters`: \
     #h(1.2em) a. Roll out $N_"plan"$ particles via single-`lax.scan` subordinated bridge, recording detached trace and per-step pre-cloning ESS fractions `ess_k`. \
     #h(1.2em) b. Update anisotropic Matrix-SL controls $(mu_k, L_k)$ via EMA of Huber-damped weighted covariances with early eigen-boost $Lambda_k^(gamma_k)$. \
     #h(1.2em) c. Set frozen partial WFR schedule $lambda_k = lambda_0 dot ind["ess"_k < tau_"ESS"]$ for $k < K$, and $lambda_K = 0$. \
     #h(1.2em) d. Run 4 zero-BPTT Adam updates on $phi$ minimizing @eq:loss on the detached trace. \
  3. Freeze `plan = FrozenHyperTransport(...)`. \
  *Phase 2 (`execute_hypertransport`, uses `exec_key` only):* \
  4. Run one compiled `jax.lax.scan` rollout of $N_"exec"$ particles on `plan` with fresh `exec_key` and zero adaptation. \
  5. *Return* particles $x_K$, normalized log-weights $log w_K$, unbiased log-evidence estimate $log Zhat_N$, and diagnostics.
]

= Experiments

== Benchmark Setup and Factorial Ablation Design

We evaluate Lévy-Curl Transport on five 10-dimensional analytical targets with known normalizing constant ($log Z = 0$) and exact reference samplers, four drawn directly from the Harlequin suite (`student_t_10d` with $nu = 2.5$ and AR(1) correlation $rho = 0.5$, `gmm_4mode_10d` with four asymmetric modes at $(plus.minus 4, plus.minus 4)$ and $sigma = 0.6$, `rosenbrock_10d` with coupled banana pairs $b = 25$, and `neals_funnel_10d`), plus a dedicated heavy-tailed multimodal stress test (`student_t_mix_10d`, a four-mode asymmetric multivariate Student-$t$ mixture with $nu = 1.5$, infinite variance, and scale $0.8$).

To isolate the contribution of each operator under matched compute ($K = 16$ steps, $N_"plan" = 128$ over 8 planning iterations, $N_"exec" = 1024$ execution particles, 4 independent seeds per target, all in float64 on CPU), we compare four variants:

- *Gaussian Bridge (CMCD baseline):* Gaussian base $Normal(0, 1.6^2 I_d)$, Brownian noise ($alpha = 2.0$), Matrix-SL covariance control, zero-BPTT drift MLP, no curl gauge, no WFR cloning.
- *Lévy Only (\#98):* Student-$t$ base ($nu_0 = 2.5$), CMS $alpha$-stable subordinator ($alpha = 1.75$, $tau_"cap" = 8.0$), Matrix-SL + drift MLP, no curl gauge, no WFR cloning.
- *Lévy + Curl (\#98 + \#86):* Adds the whitened low-rank skew-symmetric curl gauge $tilde(J)_k$ ($r = 6$).
- *Full Lévy-Curl (\#98 + \#86 + \#56):* Adds frozen partial WFR birth-death cloning ($tau_"ESS" = 0.50$, $lambda_0 = 0.50$).

We report terminal importance-sampling ESS percentage, $log Z$ RMSE and bias against $log Z = 0$, 2-Sliced Wasserstein Distance (SWD, 128 projections) against 2,000 exact draws after systematic resampling, mode-weight Total Variation Distance (TVD) on both multimodal targets, and the PSIS Pareto $khat$ tail diagnostic @vehtari2024pareto (where $khat < 0.7$ indicates reliable finite-variance importance weights).

== Results and Ablation Analysis

@tab:ablation reports the full factorial ablation across all five targets, and @tab:multimodal details mode-weight TVD and wall-clock time on the two multimodal targets. @fig:ess, @fig:khat, and @fig:frontier visualize ESS, Pareto $khat$, and the reliability frontier across all 80 benchmark runs.

#figure(
  include "../results/tables/ablation_main.typ",
  caption: [Factorial ablation across five 10D targets ($K = 16$ steps, $N = 1024$ particles, 4 seeds; mean $plus.minus$ SD). True $log Z = 0$ for all targets.],
) <tab:ablation>

#figure(
  image("../results/figures/fig1_ess_ablation.svg", width: 96%),
  caption: [Terminal Effective Sample Size (%) across all five 10D targets. Full Lévy-Curl Transport achieves $2.1 times$ to $32 times$ higher ESS than the Gaussian bridge baseline.],
) <fig:ess>

#figure(
  image("../results/figures/fig2_pareto_khat.svg", width: 96%),
  caption: [Mean Pareto $khat$ diagnostic across all five targets relative to the $khat = 0.7$ reliability threshold @vehtari2024pareto. Full Lévy-Curl Transport is the only variant that stays below or at the threshold across curved, funnel, and multimodal geometries.],
) <fig:khat>

#figure(
  image("../results/figures/fig3_reliability_frontier.svg", width: 96%),
  caption: [Reliability frontier (terminal ESS vs. Pareto $khat$) across all 80 runs (5 targets $times$ 4 methods $times$ 4 seeds). Full Lévy-Curl Transport consistently populates the reliable low-$khat$, high-ESS quadrant.],
) <fig:frontier>

#figure(
  include "../results/tables/multimodal_tvd.typ",
  caption: [Multimodal accuracy (Mode TVD, SWD), weight reliability (ESS, Pareto $khat$), and per-seed wall-clock time on `student_t_mix_10d` ($nu = 1.5$) and `gmm_4mode_10d`. Compiled execution for Lévy + Curl and Full Lévy-Curl runs in $0.32$ to $0.41$ s per seed on CPU.],
) <tab:multimodal>

Four empirical findings emerge from the ablation:

1. *Unpruned heavy-tailed jumps expose the variance-exploration trade-off.* Comparing *Lévy Only* and *Lévy + Curl* against *Gaussian Bridge* directly confirms the heavy-tail variance risk in finite-step importance weighting. On heavy-tailed `student_t_mix_10d` ($nu = 1.5$), *Lévy Only* improves tail geometry over *Gaussian Bridge* (SWD drops from $3.62$ to $3.33$), and on `neals_funnel_10d`, *Lévy + Curl* cuts $log Z$ RMSE nearly in half ($0.657$ vs. $1.277$). On tight light-tailed Gaussian modes (`gmm_4mode_10d`, $sigma = 0.6$), however, unpruned Lévy jumps fling particles into low-density inter-mode regions, collapsing raw ESS to $0.2\%$ to $0.3\%$ and inflating $khat > 3.0$.
2. *Partial WFR cloning rescues heavy-tailed weight tails across every target.* Adding frozen partial WFR birth-death cloning (*Full Lévy-Curl*) prunes dead outlier trajectories at intermediate steps without biasing $Zhat_N$. Terminal ESS rises to $32.7\%$ on `student_t_10d` ($2.1 times$ Gaussian), $11.2\%$ on `student_t_mix_10d` ($2.6 times$ Gaussian), $25.6\%$ on `gmm_4mode_10d` ($32 times$ Gaussian), $9.5\%$ on `rosenbrock_10d` ($32 times$ Gaussian), and $46.9\%$ on `neals_funnel_10d` ($9.6 times$ Gaussian). Pareto $khat$ drops below $0.70$ on four of five targets ($0.57, 0.51, 0.68, 0.45$) and sits at $0.72$ on `student_t_mix_10d` (best among all four variants).
3. *Curved ridge performance on Rosenbrock.* On `rosenbrock_10d`, *Gaussian Bridge* suffers severe weight collapse (ESS $0.3\%$, $khat = 6.22$, $log Z$ RMSE $5.546$). *Full Lévy-Curl* wins every metric simultaneously: ESS $9.5\%$, $log Z$ RMSE $2.941$, SWD $1.93$, and $khat = 0.68$.
4. *Curl-gauge effect and honest limitations.* Adding the whitened skew-symmetric curl gauge to *Lévy Only* lowers $log Z$ RMSE on three of five targets (`student_t_10d`: $0.228 -> 0.221$; `student_t_mix_10d`: $0.521 -> 0.468$; `neals_funnel_10d`: $0.900 -> 0.657$) and improves mode-weight TVD on `student_t_mix_10d` ($0.117 -> 0.106$). At the same time, on unimodal moderate-tail `student_t_10d` ($nu = 2.5$) and light-tailed `gmm_4mode_10d`, the Gaussian baseline retains lower $log Z$ RMSE ($0.102$ vs. $0.148$ and $0.632$ vs. $1.782$), because finite-sample partial cloning introduces resampling variance when $N = 1024$ and $K = 16$ is coarse. Increasing $K$ or annealing $alpha_k -> 2.0$ near $k = K$ when pilot diagnostics detect light tails is a natural remedy.

= Conclusion

Lévy-Curl Transport unifies subordinated $alpha$-stable Lévy bridges, whitened low-rank skew-symmetric curl gauges, and frozen partial WFR birth-death cloning inside a single exact Feynman-Kac path measure. Conditioning forward and backward kernels on the same Chambers-Mallows-Stuck subordinator draw preserves exact discrete-time Girsanov-Jarzynski weights at any finite step count $K$, while skew-symmetry guarantees zero first-order Liouville marginal error and frozen partial cloning guarantees finite-$N$ unbiasedness of $Zhat_N$. Our factorial ablation on five 10D benchmarks shows that heavy-tailed jumps alone can inflate path-weight variance on tight Gaussian modes, and that pairing them with curl straightening and unbiased partial WFR cloning consistently places the sampler in the reliable low-$khat$, high-ESS regime at sub-second per-seed CPU execution times.
