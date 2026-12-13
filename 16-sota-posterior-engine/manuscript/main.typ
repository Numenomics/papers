#import "../../shared/typst/paper.typ": *
#show "A Two-Phase Posterior Engine with Split-Reference Evaluation": it => {
  set par(justify: false)
  show "Split-Reference Evaluation": phrase => box(phrase)
  it
}

#show: paper.with(
  title: "A Two-Phase Posterior Engine with Split-Reference Evaluation",
  subtitle: "Conditional transport, split-harmonic windows and a paired bake-off",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    A sampler that mistakes a curved ridge for several modes spends its budget jumping between charts it never needed. A sampler that misses a narrow mode can return plausible draws from the wrong region. We describe how Numenomics v0.5.1 uses pilot evaluations to choose among three kernels, then freezes the geometry and tuning for production. The split-reference referee estimates mean squared error with $(Q-A)(Q-B)$. Estimating squared bias alone requires a second, independent run. In an earlier Colab comparison, the largest median external-to-Numenomics Bias-ESS ratios were $0.744$ on one CPU thread (BlackJAX NUTS), $0.805$ on eight (BlackJAX tempered SMC) and $0.910$ on a Tesla T4 (BlackJAX NUTS). Both CPU profiles failed the rotated funnel reliability check. The GPU comparison uses a separate JAX sampler. The archive predates v0.5.1 and cannot measure the effect of its changes.
  ],
  keywords: (
    "posterior inference",
    "Hamiltonian Monte Carlo",
    "split-harmonic integration",
    "antithetic windowed HMC",
    "tail lightening",
    "split-reference evaluation",
    "Bias-ESS",
    "paired benchmark",
  ),
  bib-path: none,
)

#show table: set text(size: 8.0pt)
#show table: set par(justify: false)

= Planning and execution

Let $tilde(pi)(theta) prop exp(ell(theta))$ be an unnormalized density on $RR^d$ and $q$ a fitted proposal. A nearly constant Hessian around one mode can suggest a Gaussian even when $q$ misses a second mode. The planner therefore checks both local curvature and, when the budget permits, the error of the Gaussian prediction away from the mode.

We use $L_1 arrow.r L_2 arrow.r L_3 arrow.r L_4$ to distinguish discovery, transport, bridging and readout. In `numenomics` v0.5.1 (`3b115b7`), `SotaPlan` chooses one production kernel. A bridge includes its own transport steps. The other routes skip the bridge. At $r=0$ the conditional transport map is the identity, though affine whitening can still change coordinates. With $B=0$ mode charts a defensive chart alone permits no jumps. Setting $eta=0$ recovers ordinary Boltzmann selection. These limiting cases describe the construction. The fitted windows use $eta=0.5$.

By default, warmup receives a quarter of the evaluation and time budgets. The allowed fraction ranges from 5% to 50%. Pilot and production draws use separate random streams derived from the run seed. Production can start from warmup endpoints, so the two sets of draws need not be independent. The plan fixes the map, kernel and tuning parameters before sampling. The remaining evaluations and time determine thinning, capped at 16. The worker returns equal-length chains trimmed to the shortest, abstaining if fewer than two draws per chain survive or a returned coordinate is nonfinite.

The #link("https://atlas.numenomics.com/")[Inference Atlas] calls `run_sota_with_plan` to show the fitted geometry and reveal the two-dimensional chains. The native parallel feature forwards Rayon and related dependencies only on non-WASM targets. The browser build runs serially and uses an evaluation budget without a wall-clock deadline. Section 6 uses a separate archive from #link("https://apin.numenomics.com/")[apin], also displayed by #link("https://eval.numenomics.com/")[Numenomics Eval] as `v05_sota`.

= Basin search and conditional transport

== Finding separated modes

Multipath Pathfinder receives the least of 10% of the total evaluation budget, $6000 + 250d$ and the remaining warmup allowance. It needs at least $4(d+1)$ calls. For $d <= 16$ and an allowance of at least 400, the first search gets 65%. Up to two pilot rounds each use the allowance divided by 14, rounded down and clipped to 96–320 draws. For $d <= 4$, half come from Halton normal points in the leading basin. The rest come from the mixture. A maximum log importance weight more than 1.5 above the middle ordered value, or a Pareto estimate $hat(k) >= 0.5$, triggers restarts at the best point and, if distinct, the most distant of the top 16 by distance to the nearest basin in its whitened coordinates.

The planner tests up to 12 basins with normalized weight at least 0.02. It builds two Euclidean minimum spanning trees, one on modes and one on proposal means. An edge passes if the lowest log density at seven equally spaced interior points is at least the lower endpoint log density minus 3. An invalid endpoint gives no evidence of separation. For a blocked edge, the planner tries the shortest other edge across the cut. Only a disconnected union of the passing edges establishes separation. For $n$ basins this test reserves $2n+28(n-1)$ calls and requires another 64 in reserve. With insufficient budget it declines to declare separation. This test lets nearby segments of a ring connect even when a chord through its center crosses a deep valley.

== Choosing a driver frame

Separated modes bypass conditional Gaussian triangular transport (CGTT). Otherwise, Stage 0 compares central-difference Hessian-vector products along four probes at $x_0$ and three unit offsets, using at most 32 gradients. If the largest change divided by the largest baseline norm (absolute change for a zero baseline) falls below $10^(-6)$, or $10^(-3)$ for $d >= 40$, the planner treats the Hessian as locally constant and sets $r=0$.

Full discovery requires CGTT enabled, $d <= 36$, at least $max(1500,40d)$ total evaluations and more than 64 warmup calls left. It gets 60% of the remaining warmup budget. Otherwise the allowance is at most 40 calls and at most half the remainder. Below 33 calls the planner skips discovery. Errors return the identity map.

Stage 1 builds a Lanczos basis from the gradient, falling back to probe products and finally coordinate axes. It uses Richardson differences with base step $10^(-3)(1+norm(x)/sqrt(d))$. For up to eight leading vectors $q_k$, the anchors are $x_0 plus.minus t_k q_k$, where
$ t_k = min(2, 2 / sqrt(max(abs(q_k^top H_0 q_k),10^(-12)))) . $
Hessians in that basis supply a family of normalized matrices from $H_0$ and the anchor differences $H_k-H_0$.

For an orthogonal frame $[W_a,F]$ with $r$ drivers and $m=d-r$ fibers, consider two symmetric Hessians whose transverse blocks are diagonal. Inserting $I=W_a W_a^top + F F^top$ gives
$ F^top [H_i,H_j] F = F^top H_i W_a W_a^top H_j F - F^top H_j W_a W_a^top H_i F . $
The two products imply rank at most $2r$. Lean proves the identity and a kernel statement under the frame hypotheses (Appendix A). Small residuals at finitely many anchors cannot establish the hypotheses everywhere.

Stage 2 minimizes transverse off-diagonal energy by Levenberg–Marquardt steps with a Cayley retraction on the orthogonal group. The greedy search grows hubs from rank zero. The default cap is $min(floor(d/2),6)$ through dimension 12 and 3 above it. Screening and refinement use 6 and 60 iterations, reduced to 3 and 24 above dimension 16. The first positive rank with normalized cost at most $10^(-16)$ qualifies for refinement. Hub–fiber swaps favor smaller $sum_k norm(W_a^top H_k F)_F^2$. A fit at the fallback tolerance $10^(-4)$ alone remains uncertified.

== Fitting and checking the fibers

At each anchor $x$, a unit fiber $f_j$ gives precision $lambda_j=max(10^(-12),-f_j^top H f_j)$ and mean estimate $f_j^top x + (f_j^top nabla ell(x))/lambda_j$. With $a=W_a^top x$, Huber iteratively reweighted least squares fits two affine scores $u_j,v_j$, clipped to $[-80,80]$ at evaluation. The map uses
$ exp(ell_j (a)) = exp(u_j)+exp(v_j), quad s_j = 1/(1+exp(u_j-v_j)), $
$ y_j = m_(0j)+s_j (c_j-m_(0j))+exp(-ell_j (a)/2) epsilon_j, quad x=W_a a + F y . $
When the maximum affine log-precision error and maximum mean deviation from the average are both at most $10^(-2)$, equal branches reproduce the affine fit by subtracting $ln 2$ from each intercept. The log absolute Jacobian is $-1/2 sum_j ell_j (a)$. With cached $F=W_b Q$, a dense forward, inverse or gradient pass costs $O(d(r+m))=O(d^2)$.

In two dimensions a scalar transverse block has no off-diagonal entries. Version 0.5.1 therefore tries rank-one frames from zeros of the directional cubic recovered from the Richardson probes, supplemented by the initial frame and Hessian eigenvectors. It keeps the passing frame with the smallest worst score error. The observed log-precision range must reach 0.25. In the general search at least one fiber must span 0.20. For a scalar fiber, observed precision times the squared map determinant must lie in $[0.65,1.40]$ at every anchor.

For the general search, the held-out residual must be at most $10^(-10)$. Tests use two midpoints when there are at least five anchors and, for $m >= 2$, both signs of the oblique direction $u_"fib"=(sum_j F_j)/sqrt(m)$. The planner also checks the report against $10^(-6)$ and requires a relative round-trip error at most $10^(-8)$ on 16 pilot points, with finite log determinants.

Both searches test the pulled-back score. A standard Gaussian fiber has score $-t u$ at $t u$, where $u$ has all entries $1/sqrt(m)$. Let $g_0,g_+,g_-$ be the fiber scores at $t=0,+1.5,-1.5$. At the central driver value and at offsets in each of the first two available driver coordinates (both signs, 1.25 times the largest anchor displacement, at least 0.5), require
$ abs(g_(0,j)) <= 0.25, quad abs(g_(+,j)+g_(-,j)-2g_(0,j))/3 <= 0.20 . $
The directional precision $p=(u^top (g_- - g_+))/3$ must lie in $[0.65,1.45]$ and satisfy $abs(p-1)<=0.40$. These checks test more than the vanishing Gaussian score second difference. They can reject a linear score with the wrong scale. For an accepted map the planner projects the proposal covariance onto the drivers, clips its eigenvalues to $[10^(-6),10^6]$ and uses a Cholesky factor there, leaving the fibers at unit scale.

= Choosing the production kernel

== Checking the Gaussian prediction

After a Stage 0 decline, the planner attempts Hessian whitening for $d<=256$ with at least $2d+64$ warmup evaluations left. It differences gradients at $10^(-4)$ times each marginal scale clipped to $[10^(-3),10^3]$. A finite precision spectrum with $lambda_"max">10^(-8)$ permits inversion after flooring eigenvalues at $max(10^(-8),10^(-10)lambda_"max")$. A Newton step moves the center only if the new log density is finite and drops by at most $10^(-4)$. Cholesky factorization gives the scale $L$.

With more than 300 calls still available, the planner checks
$ Delta(z)=ell(c+L z)-ell(c)+norm(z)^2/2 $
at 128 Halton normal points through dimension 8 or 32 pseudorandom normal points above it. A maximum absolute error above 0.15 cancels the Gaussian decision. If the largest finite positive discrepancy exceeds 1 and a reference exists, Pathfinder can restart there with up to a quarter of the remaining budget, capped at 2,000 evaluations. The planner then retests connectivity.

Separated basins take the bridge. So do connected rank-zero fits with at least two effective basins whose log determinant scales $ln(det L_j)/d$ differ by more than 1.5. For other non-Gaussian rank-zero fits with a dominant proposal and more than 288 warmup calls left, the planner estimates Pareto $hat(k)$ from 96 draws. Routing to the bridge requires $hat(k)>0.45$ and confirmation along at least two of four random whitened directions. The finite log-density drops from the mean at radii 4 and 8 must satisfy $D_4>0.5$ and $D_8/D_4<1.95$. Without a bridge, the local Gaussian decision selects ROW-MHMC. All remaining cases use WALNUTS-NUTS, including failed bridge builds. The caller can override routing.

== WALNUTS inside NUTS

WALNUTS chooses dyadic microsteps by checking forward and backward levels. The general production gate in `nuts.rs` requires microstepping enabled and at least one of the always-on flag, late warmup divergences or zero warmup iterations. The planner enables both flags, sets maximum tree depth 9 and targets acceptance 0.85. For multiple effective basins at rank zero it cycles initial states around their means, reduces initial noise from 0.5 to 0.25, targets 0.95 and uses their pooled covariance when factorization succeeds.

The first warmup segment tunes the step under a unit metric and estimates a diagonal inverse mass from pooled draws after discarding the first third of each chain. A second segment retunes under that metric. An exhausted or invalid retune falls back to the first step estimate, with 0.1 as a final fallback. For positive CGTT rank the step cannot exceed $0.45/d^(1/4)$. The combined invariance theorem assumes a measurable, volume-preserving reversible step, even energy under momentum flip and the orbit validity and symmetry conditions in `WalnutsNutsBridge.lean`.

== Split-harmonic windows

The standalone ROW-MHMC route splits the potential as $U=U_0+R$, with $U_0=((z-c)^top A(z-c))/2$ and $A=a I+V op("diag")(lambda)V^top$. A half kick adds $(h/2)(nabla ln tilde(pi)_z (z)+A(z-c))$ to momentum, using the latent density. An exact harmonic rotation for time $h$ follows, then another half kick with a refreshed gradient. The frequencies $sqrt(a)$ and $sqrt(a+lambda_j)$ must be positive. With $k$ orthonormal modes, the rotation costs $O(d(k+1))$, in addition to the target and coordinate-map costs. The harmonic part conserves its energy. Palindromic composition gives reversibility under momentum flip.

The initial window length is 3. Whitening by the finite-difference Hessian gives step 1.4 and relative uniform jitter 0.2, otherwise 1.2 and 0.3. A pilot move rate below 0.35 halves the step. Without Hessian whitening, at least $2d+10$ pooled warmup points after trimming the first quarter permit a diagonal-plus-low-rank fit. The baseline precision is the reciprocal of the middle sorted covariance eigenvalue (upper middle for even $d$). Among the four most extreme log ratios, relative precision deviations of at least 0.25 qualify. With 36 calls per chain left, a 16-window probe checks the fit. A drop from at least 0.45 to below 0.40 restores the unit model. Otherwise rates below 0.45 multiply the step by 0.65 and rates above 0.90 multiply it by 1.25, capped at 1.6.

For $L>=2$, draw the incoming index $i$ uniformly from $0,dots,L-1$ and integrate in both directions. Define
$ w_j prop exp(-H_j), quad mu_w=sum_j w_j q_j, quad u_j=(q_j-mu_w)/(max_l norm(q_l-mu_w)) . $
A denominator at most $10^(-15)$ gives zero features. The centered features satisfy $sum_j w_j u_j=0$ and $norm(u_j)<=1$. Select directly from
$ P_(i j)=w_j (1-eta u_i^top u_j) . $
Rust requires $0<=eta<1$, clamps negative roundoff to zero and samples against the row total. There is no second Metropolis test. Lean allows $eta=1$ for nonnegativity. The variance comparison for $eta>=0$ bounds the within-window lag-one quadratic form by $(sum_i w_i f_i)^2$. It gives no general ordering of long-run Monte Carlo errors.

At $L=2$ and $eta=0$, a fixed origin violates balance for $Phi(q,p)=(q+1,p)$, $H=q^2$ and $z_0=(0,0)$, where $H(Phi z_0)!=H(z_0)$ and $Phi(Phi z_0)!=z_0$. Uniform origins restore balance for a two-sided inverse. The separate Rust batch implementation `RowMhmcSoa` uses lockstep leapfrog with one initial batch evaluation and $L-1$ further calls per window. Section 6 identifies the implementation used on the T4.

= Multi-chart bridge and readout

== Expanding the tails

Each chart maps $z$ to $T_j (z)=c_j+L_j F_j (z)$, so inversion applies $F_j^(-1)$ to $L_j^(-1)(x-c_j)$. The radial profile is the identity for $r<=R$. For $r>R$, put $t=b(r-R)$ with $b>0$. Then
$ f(r)=r+(exp(t)-1-t-t^2/2)/b^2 . $
Omitting the quadratic subtraction leaves a jump in the second derivative at $R$. With it, $f''(r)=exp(t)-1$ tends to zero at the join and $f'(r)>=1$. The exact profile is strictly increasing and $C^2$. Rust uses a series for $t<10^(-3)$. This map changes radii while preserving angles in the chart frame.

The bridge takes all $B$ fitted basins, including those below the routing threshold. Chart 0 uses their ELBO-weighted mixture mean and four times the mixture covariance plus $10^(-9) I$. Its radial map has $R=sqrt(d)$ and $b=0.5$. A mode chart gets a radial map at the same radius when its own Pareto estimate exceeds 0.35, with $b=op("clip")(hat(k)-0.4,0.1,1)$. Undefined estimates count as infinity. The defensive weight satisfies $w_0>=1/(2(B+1))$. Mode weights split the remainder by normalized exponentiated ELBO, with a positive numerical floor of $10^(-300)$ before normalization.

== Moving between charts and temperatures

For the mixture density $q$ and residual $R(x)=ln tilde(pi)(x)-ln q(x)$, the augmented law is
$ Pi_beta (j,z) prop w_j phi(z) exp(beta R(T_j (z))) , $
where $phi$ is standard normal. At $beta=0$ draw the chart and latent point afresh. At $beta=1$ the projected density is proportional to $q exp(R)=tilde(pi)$. For $beta>0$ the sampler proposes another chart uniformly at fixed $z$. The log acceptance ratio from $j$ to $k$ is
$ ln(w_k/w_j)+beta(R(T_k (z))-R(T_j (z))) . $
The common $phi(z)$ cancels. Zero chart weight gives zero incoming equilibrium flux. Lean assumes positive proposal entries. Its diagonal proposal entries can be filled with positive values because the kernel computes the diagonal from the off-diagonal mass.

Within each positive-$beta$ replica, a chart jump precedes one or two leapfrog ROW-MHMC transitions. Adjacent pairs alternate on even and odd rounds with log swap ratio $(beta_(i+1)-beta_i)(R(x_i)-R(x_(i+1)))$. The planner chooses up to six equally spaced levels including 0 and 1, using a 90% sampling budget test and a minimum of two levels. Heavy tails without separation use at most three levels and windows of length 6 instead of 4. A second within-chart transition requires projected cost at most 85% of the sampling budget.

The initial step is $0.75/d^(1/4)$ with jitter 0.45. On chart 0 with $beta>0.25$, multiply by the median of $((det L_j)/(det L_0))^(1/d)$ over mode charts, clipped to $[0.15,1]$. Warmup runs up to 40 rounds in two halves. After at least two first-half rounds, cold move rates below 0.20, from 0.20 to below 0.35, and from 0.35 to below 0.45 scale the step by 0.30, 0.50 and 0.70 respectively. Above 0.90 the factor is 1.25 with a cap of 1.2. A failed or exhausted warmup segment retains its starting states and contributes zero to the rate.

== What the worker returns

The bridge reports the cold position. Other routes push latent draws back to $theta$. The optional coupled burn-in check is off by default. When required, the planner allocates 30% of the remaining calls to a lag-one coupled diagnostic with at least two pairs. The F-11 guard `unbiased_complete` requires a nonempty set of completed pairs with none censored. The underlying `tce` API supports resumption. The plan abstains on incomplete certification and reports the first time its empirical total variation bound reaches 0.05 when available. This separate diagnostic does not establish stationarity of every production kernel.

The worker returns unweighted draws. Separate `tce` routines provide zero-variance Stein controls and Rao–Blackwellized moments through importance averaging or proposal recycling. For an almost-everywhere measurable map $T$, $h$ integrable under its pushforward and an integrable control $psi$ with mean zero under $mu$,
$ integral (h(T(z))-psi(z)) dif mu(z) = integral h dif (T_* mu) . $
This identity concerns expectations. For a symmetric Rademacher variable, $(integral f dif mu)^2=0$ while $integral f^2 dif mu=1$ for the identity function.

= Split-reference evaluation

For one fixed functional $f$, let $p=E_pi [f]$, let $Q$ be a run estimate and let $A,B$ be reference estimates. Suppose $Q,A,B$ are independent and square-integrable, with $E[A]=E[B]=p$. Expanding both products gives
$ E[(Q-A)(Q-B)] = E[(Q-p)^2] = (E[Q]-p)^2 + op("Var")(Q), $
$ E[(Q-A)^2] - E[(Q-A)(Q-B)] = op("Var")(A) . $
The split removes reference variance from the expectation. A single observed cross product can still be negative.

For $R$ independent runs with the same mean, independent of the references, Referee v2 computes
$ hat("MSE")_f = 1/R sum_r (Q_r-A)(Q_r-B), quad hat(b^2)_f = (sum_(r != s) (Q_r-A)(Q_s-B))/(R(R-1)) . $
The second statistic (`b2_hat`) is undefined for $R<2$. For each distinct pair, `cross_replicate_ustat_eq_sq_bias` gives expectation $(E[Q_1]-p)^2$. Averaging preserves that expectation. For identically distributed runs, the expected difference of the statistics is $op("Var")(Q_1)$. Reusing one reference in both factors would reintroduce its variance even across runs.

After asinh transformation and whitening fitted on calibration draws, the referee uses 64 HMAC-SHA256-derived bounded functions. These comprise 32 halfspaces, 12 tanh projections, 12 tanh pairs, four radial basis functions and four three-way parity tests. It splits a separate evaluation array into two equal contiguous halves, dropping an odd last draw, and computes sample variance $v_f$ over their union. Independence and unbiasedness depend on the reference generator. Splitting an array cannot establish either condition, particularly for resampled or correlated draws. The Colab scripts derive the CPU key from the plan ID and the GPU key from a fixed label. These public runs offer reproducibility without the secrecy of a private evaluation.

For draw cap $N$ and $v_f>0$, the score is
$ "Bias-ESS"_f=min(N,v_f/max(hat("MSE")_f,v_f/N)), quad "Bias-ESS"=min_f "Bias-ESS"_f . $
A zero variance receives $N$. The ratio and minimum do not inherit MSE unbiasedness. An invalid replicate yields zero and `silent_fail`. Otherwise an abstention yields zero and `abstain`. For scored runs any failed reliability check or a headline at most 2 triggers `silent_fail`. The CPU collector orders reliability first, then restricted mean time to success, then decreasing Bias-ESS. Section 6 compares the last metric separately.

The split registry assigns each family to one split. Grade A denotes analytic truth and grade B an independent reference with agreeing halves. Grade C excludes a case from crowns. The benchmark supports several execution paths. The BridgeStan C-ABI proxy `libapin_meter.so` counts calls and enforces a budget. The Numenomics adapter reports the child worker’s own evaluation count because the parent cannot read the child’s counters. Broker v2 can pin sampler and broker to a CPU pair. Native ports such as NumPyro check log densities and gradients on 32 points. These controls differ across methods. A zero recorded evaluation count for an external adapter need not mean zero work.

The Flywheel distinguishes claimed results, community verification by two agreeing independent donors with a third to break ties, and official maintainer verification on an isolated Colab run. A nominal 10% HMAC canary check can divert eligible community leases to a control task. The following archive supplies measurements at the claim stage, without donor corroboration or an official crown.

= Paired external bake-off

The #link("https://github.com/Numenomics/apin/tree/3d6b14a/data/colab_runs")[Colab archive] entered `apin` at `3d6b14a`. The CPU files identify a worker path and plan IDs. They omit the executable digest and engine commit. The v0.5.0 source snapshot (`numenomics` commit `cc4df62`) provides historical context, but the exact CPU build cannot be recovered from these records. The T4 files measure `_numenomics_gpu_t4_core` in the JAX/XLA Colab script. None of these runs measures the later Rust v0.5.1 changes.

For each method and hardware profile, @tab:bakeoff gives the median of casewise ratios of its headline Bias-ESS to the Numenomics score on the same case. The denominator must be positive. Numeric zero scores and finite `silent_fail` scores count. Unavailable entries do not. Eval reports Numenomics divided by the comparator and omits zero denominators. Its completion count of 48/48 refers to run status, which can be successful even when reliability fails. Version labels here come from the manuscript manifest. The compact CPU summaries retain aggregate scores and selected routing diagnostics, omitting the per-functional arrays needed to rescore runs.

#let bake = json("bakeoff_pending.json")
#figure(
  text(size: 8.0pt)[
    #{
      let rows = ()
      for e in bake.engines {
        rows.push([#e.name])
        rows.push([#e.at("cpu-1")])
        rows.push([#e.at("cpu-N")])
        rows.push([#e.at("gpu-T4")])
      }
      table(
        columns: (2.5fr, 1fr, 1fr, 1fr),
        align: (left, center, center, center),
        table.header([Engine], [cpu-1], [cpu-N], [gpu-T4]),
        ..rows,
      )
    }
  ],
  caption: [External-to-Numenomics Bias-ESS ratios, #bake.status. The medians cover 12, nine and three cases respectively. Two dashes mark an unmeasured comparison.],
) <tab:bakeoff>

== CPU runs

Each CPU plan requests four chains, two seeds per case, 1,000 draws, 200,000 evaluations and 60 seconds. For comparison, the v0.5.1 worker reserves eight calls and normally requests 96% of the time limit. Its broker path runs chains serially. The BridgeStan path can use a bounded Rayon pool when the oracle allows concurrency. The hardware profiles describe thread allowances.

On `cpu-1`, six development, three validation and three holdout cases gave 11 of 12 Numenomics reliability labels of `ok`. BlackJAX NUTS ($0.744$) and CmdStan `diag_e` ($0.730$) came closest by paired median. On `val_rotated_multidriver_funnel_16d`, both seeds ran WALNUTS-NUTS. The recorded median rank was 7 and median cost 199,991 evaluations. Bias-ESS was $1.39$ (`silent_fail`). The earlier default allowed rank 8 here. The current default caps it at 3. All three one-shot holdout cases passed, with $303$ on `holdout_skew_anisotropic_64d`, $203$ on `holdout_laplace_multimodal_10d` and $16.3$ on `holdout_crossed_hierarchy_20d`. CmdStan `diag_e` reached $114$ on the crossed hierarchy.

On `cpu-N` (the `cpu-8` profile), eight of nine development and validation cases passed. The same funnel scored $1.12$. The median ratios were $0.805$ for BlackJAX tempered SMC, $0.413$ for NumPyro and $0.361$ for nutpie. Calibration drift of $5.46%$ exceeded the $5.0%$ limit on the one-shot holdout shard. The collector quarantined shard 0 and left its per-case map empty.

== Tesla T4

The cold runs compare fp64 Numenomics with fp32 BlackJAX NUTS, using two replicates and a referee cap of 1,024. The registry grades the 64D bimodal target A and the other two B. On `gpu_highd_bimodal_64d`, Bias-ESS was $278$ versus $149$ in $9.96$ versus $14.6$ seconds. On `gpu_blr_50k_64d` the scores were $112$ versus $102$ in $17.6$ versus $19.1$ seconds. On the 507D `gpu_hier_500g_20k`, Numenomics finished sooner ($14.2$ versus $17.9$ seconds) but scored lower ($136$ versus $148$). The paired median ratio was $0.910$. Standard-rung scores in that order were $1.00, 0.667, 0.500$ versus $0.00, 0.667, 0.333$.

The original 507D run scored $0.426$ with mean error $15.0$ and maximum split $hat(R)=3.81$. The table uses the rerun after changes for $d>64$ that scale starts by $sqrt(64/d)$, clip initial coordinates to $[-4,4]$, raise the L-BFGS iteration limit and screen additional basins for stationarity. The archive retains both versions. The replacement is a post-fix measurement on a previously observed holdout.

== Applied models and limits

The separate seven-model Friends split scores three Bayesian neural networks in a 40-dimensional space of predictions invariant to hidden-unit permutations and sign symmetries. The binary models use positive-class probabilities and Digits uses true-class probabilities. Numenomics abstained on the Gaussian process funnel and XOR moons, with median subprocess times of $65.8$ and $76.9$ seconds. On the 259D Breast Cancer network it achieved $0.961$ accuracy (Brier score $0.0260$) in $34.7$ seconds. On 612D Digits it reached $0.900$ in $58.1$ seconds. Both predictions came from runs labeled `silent_fail`, with Bias-ESS $0.700$ and $0.108$ respectively. NumPyro and BlackJAX NUTS scored higher on Digits but took $940$ and $1191$ seconds, far beyond the nominal 60-second budget.

The medians describe these case sets. Two seeds give little information about rare failures. A missed basin can survive every local diagnostic, and a radial correction cannot remove angular mismatch. The validation funnel and the applied models show why a high median ratio or good predictive accuracy alone cannot certify reliable posterior draws.

#heading(level: 1, numbering: none)[Appendix A. Scope of the Lean proofs]

The proof inventory uses Lean 4.36.0. In `pudding/lean/Cascade`, `Audit.lean` lists 245 declarations. The five JSON specifications in `lean/ComparatorChallenges` name 96 of them. The four modules below covering discovery, windows, charts and risk contribute 24, 29, 24 and 11 respectively. The WALNUTS–NUTS bridge adds eight. Its imported `Walnuts` module has no separate specification. The specifications permit `propext`, `Quot.sound` and `Classical.choice`. The following identifiers locate the results used here.

#show list: set par(justify: false)
#show list: set text(size: 9pt)

- `MultiDriverCgtt.lean` — `hessian_commutator_transverse_block_of_diagonal`, `hessian_commutator_transverse_kernel`, `gaussFiberGradY_second_diff_zero`, `twoBranchPrec_eq_add`, `cgtt_ambient_bijective`, `cgtt_cond_gauss_pullback_factor`.
- `SplitHarmonicWindow.lean` — `harmonicStep_energy_invariant`, `splitHarmonicStep_reversible`, `antitheticKernel_detailed_balance`, `antitheticKernel_variance_dominance`, `fixedOriginWindow2_concrete_counterexample`, `randomOriginWindow2_detailed_balance`.
- `MultiChartTailBridge.lean` — `radialFNaiveC1Deriv_not_differentiableAt_R`, `radialF_contDiff_two`, `radialF_strictMono`, `modeJumpKernel_detailed_balance`, `modeJumpKernel_invariant`, `modeJump_zero_weight_flux_zero`, `pushforward_stein_unbiased`, `rademacher_sq_integral_ne_integral_sq`.
- `RefereeRisk.lean` — `split_ref_cross_unbiased`, `single_ref_sq_biased`, `single_vs_split_ref_bias_gap`, `cross_replicate_ustat_eq_sq_bias`, `mse_eq_bias_sq_add_var`, `within_run_variance_isolation`, `shared_ref_cross_replicate_biased`.
- `Walnuts.lean` — `walnutsMhInvariant`, `walnutsForwardBackwardInvolution`, `walnutsVolumePreserving`.
- `WalnutsNutsBridge.lean` — `walnutsNutsCombinedInvariant`, `walnutsPartialInvolutionBijection`, `partialNutsOrbitInvariant`.

Separately, `CascadeVNext/Phase3SymmetryNrpt.lean` proves `deo_swap_preserves_product_measure` and `syed_round_trip_rate_bound` for the specified swap and ladder models. These theorems concern exact arithmetic under the stated frame, measure and kernel hypotheses. Comparator checks the named declarations. The general random-origin antithetic window composition, a quantitative multi-chart DEO round-trip bound and a floating-point perturbation bound remain open challenges. The audit does not verify Rust routing, JAX execution or the calibration of the empirical tests.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from automated coding tools.
