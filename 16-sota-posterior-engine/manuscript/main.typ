#import "../../shared/typst/paper.typ": *
#import "../../shared/typst/protocol.typ": *

#show: paper.with(
  title: "A Two-Phase Posterior Engine with Split-Reference Evaluation",
  subtitle: "Degenerate-Parameter Composition, Split-Harmonic Flow, and a Paired Bake-Off",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Posterior engines usually pay for their most general configuration on every target, and they are usually scored against reference draws that the same pipeline could have influenced. This manuscript specifies an engine built around two constraints instead. First, the composition $L_1 arrow.r L_2 arrow.r L_3 arrow.r L_4$ (discovery, transport, bridge, and readout) is fitted in a planning phase and frozen before execution, and every layer can decline to its degenerate setting ($r = 0$, $B = 0$ mode charts with the defensive chart only, $eta = 0$, or zero residual tempering) when planning diagnostics do not support the extra structure. Second, the referee in `apin` (Referee v2) uses split reference draws: the cross term $(Q - A)(Q - B)$ is unbiased for total MSE $E[(Q - p)^2] = "bias"^2 + "Var"(Q)$, while squared bias alone is isolated only by the cross-replicate U-statistic (Section 5). The frozen plan (`SotaPlan` routing) sends CPU stiff and funnel trajectories to WALNUTS-enabled NUTS under its production gate, and batched or windowed trajectories to ROW-MHMC (`RowMhmcSampler`, batched form `RowMhmcSoa`), whose windows use a mode-centered palindromic split-harmonic integrator in $O(d k)$ per step. The bridge layer uses a $C^2$ tail map, fixed-coordinate chart jumps with a defensive weight floor, residual tempering, and an uncensored coupled burn-in guarded by the F-11 completeness flag; the readout is a pushforward Stein estimate with a Rao-Blackwellized option. Section 6 reports the paired bake-off against eight external configurations on three hardware lanes, scored from frozen Colab artifacts by Referee v2. Across `cpu-1` (12 cases), `cpu-N` (eight cores, nine unquarantined cases), and `gpu-T4` (three cases), this engine's paired median headline Bias-ESS exceeds every external row: the nearest peers reach $0.744$ on `cpu-1` (BlackJAX NUTS), $0.805$ on `cpu-N` (BlackJAX Tempered SMC), and $0.910$ on `gpu-T4` (BlackJAX NUTS), alongside stated single-case losses and validation funnel `silent_fail` cells on both CPU lanes ($"Bias-ESS" = 1.39$ and $1.12$).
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

= Problem and Frozen Composition

Let $tilde(pi)(theta) prop exp(ell(theta))$ be an unnormalized posterior density on $RR^d$ and let $q(theta)$ be a fitted proposal. A posterior engine must do four things in sequence: find the directions along which $q$ is wrong, move draws along those directions without changing the target law, repair the regions where a single chart cannot represent the target (tails, separated modes, and residual mismatch), and report expectations in the original parameter coordinates. Each step can be made to depend on diagnostics computed from the same draws that are later scored. That dependence is the problem this design removes.

The composition is $L_1 arrow.r L_2 arrow.r L_3 arrow.r L_4$ (also written L1 to L4). Layer L1, discovery, returns a low-dimensional driver subspace, a chart list, and scalar settings for later layers. Layer L2, transport, moves particles with a reversible kernel built from the L1 subspace. Layer L3, bridge, corrects chart jumps, tails, and residual tempering. Layer L4, readout, maps transported draws back to $theta$ coordinates and forms Stein and Rao-Blackwellized (RB) estimates.

Two rules govern the composition. *Freeze before execution.* Planning uses pilot draws and a planning key; execution uses independent draws and an execution key, and no subspace, chart, step size, or tempering exponent is adapted on execution draws. A diagnostic that selects a setting is therefore independent of the draws it is scored on, removing the selection bias of re-running and re-scoring a flagged configuration on the same sample. *Decline to degenerate.* Each layer carries a parameter that can collapse it: $r = 0$ (identity transport), $B = 0$ mode charts (defensive chart $j = 0$ only, trivial jump kernel), $eta = 0$ (plain Boltzmann window selection), and zero residual tempering (leaves $q$ unchanged). The default is degenerate; a layer pays its cost only when its frozen planning diagnostic clears a stated threshold.

The evaluation rule matches the composition rule. The `apin` Referee v2 (Section 5) estimates total MSE with the split-reference cross term, `split_ref_cross_unbiased`, instead of the same-reference square `single_ref_sq_biased`, and estimates squared bias with a cross-replicate U-statistic. For each scored functional $f$ the per-functional score is $"Bias-ESS"_f = min(N, "Var"_pi(f) / max("mse"_hat(f), "Var"_pi(f) / N))$, with headline $min_f "Bias-ESS"_f$, computed on secret functionals that the engine cannot see (Section 5). An engine therefore cannot improve its score by fitting the reference draws, because the two reference halves come from independent draw streams and the functionals are sealed by HMAC.

#figure(
  text(size: 8.0pt)[
    #table(
      columns: (0.8fr, 1.7fr, 1.7fr, 1.3fr),
      align: (left, left, left, left),
      table.header([Layer], [Setting], [Degenerate value], [Effect at the degenerate value]),
      [L1], [$r$ driver directions], [$r = 0$], [Transport map is the identity.],
      [L2], [Window length $L >= 2$, coupling $eta$], [$eta = 0$], [Plain Boltzmann window selection, no antithetic coupling.],
      [L3], [Mode charts $B$ ($B + 1$ with defensive chart $0$), floor $w_0$, residual exponent], [$B = 0$, exponent $0$], [Defensive chart only: no chart jump and no tempering.],
      [L4], [Readout averaging], [Point sample], [No fiber averaging.],
    )
  ],
  caption: [Layer settings and their degenerate values. Defaults sit at the degenerate column. A setting leaves that column only when the corresponding planning diagnostic clears its frozen threshold.],
) <tab:layers>

The degenerate column in @tab:layers is also the accounting column: a run record lists, per layer, whether the setting moved, the diagnostic that decided it, and the planning cost charged, so two runs on the same target differ in score for a stated reason (a moved setting) rather than an unstated one (a different default).

= Multi-Driver Subspace Discovery and Two-Branch CGTT (Pillar M1)

Discovery asks which directions carry the mismatch between $q$ and $tilde(pi)$. The production pipeline (`discover.rs`) is rotation-equivariant and staged. Stage 0 spends at most 32 gradient evaluations on central-difference Hessian-vector products (HVPs) along four probes at $x_0$ and three offsets; below-tolerance relative HVP variation means a constant Hessian (a Gaussian), so discovery declines with $r = 0$ and the identity CGTT map. Stage 1 anchors by Lanczos on Richardson finite-difference HVPs from $"grad"(x_0)$, giving an equivariant basis $B$ and $H(x_0)$; anchors at $x_0$ plus or minus $t_k q_k$ along leading Lanczos vectors get Hessians from HVPs along $B$, never coordinate axes. Stage 2 grows hubs greedily over $r = 0, 1, dots$: Levenberg-Marquardt on $O(d)$ (Cayley retraction) minimizes transverse off-diagonal Hessian energy over the full frame $V = [W_a, F]$; the first $r$ below the exactness tolerance wins, hub-fiber swaps break ties by least coupling energy $sum_k op("norm")(W_a^top H_k F)_F^2$, and a Huber IRLS pass fits each fiber child's two-branch log-precision and mean. When the anchor log precisions fit one affine function within $10^(-2)$ and the means spread by at most $10^(-2)$, that fit collapses to one affine branch (`twoBranchLogPrec` with $u_j = v_j$ gives $ell_j = u_j + ln 2$), keeping the anchor slope across the funnel mouth. Held-out certification ($r > 0$, $m >= 2$) re-tests the commuting residual at midpoint anchors and along both signs of the oblique mean-fiber vector $u_"fib" = (sum_j F_j) / sqrt(m)$ at $x_0 plus.minus t u_"fib"$, catching radial coupling invisible to the leading Krylov directions.

The algebra behind the Stage 2 objective is conditional. If $A A^top + Q Q^top = I$, the Hessians $H_i, H_j$ are symmetric, and both transverse blocks $Q^top H_i Q$ and $Q^top H_j Q$ are diagonal, then `hessian_commutator_transverse_block_of_diagonal` (in `../../../pudding/lean/Cascade/MultiDriverCgtt.lean`) collapses the transverse commutator $Q^top [H_i, H_j] Q$ to a difference of two products through the $r$-dimensional driver frame; the $op("rank") <= 2r$ bound is an algebraic corollary of that expression under these hypotheses, not a standalone theorem. The Gaussian fiber identity `gaussFiberGradY_second_diff_zero` (same file) states that the $y$ gradient of a Gaussian conditional fiber has vanishing second difference, which separates mismatch a conditional Gaussian fiber can absorb from driver mismatch that requires growing $r$.

Transport within the discovered subspace uses the one-pass block-triangular map `MultiDriverCgtt`. The map is built from two branches $A$ and $B$ whose precisions add, $exp(ell_j(a)) = exp(ell_j^A(a)) + exp(ell_j^B(a))$, `twoBranchPrec_eq_add`, and it is applied in one sweep over coordinates rather than by fixed-point iteration, with closed-form log determinant $log |det| = -1/2 sum_j ell_j(a)$ over the $m = d - r$ fiber coordinates. Bijectivity in the ambient space is `cgtt_ambient_bijective`; `cgtt_cond_gauss_pullback_factor` is the foundational conditional Gaussian pullback theorem behind the map, not a runtime weight call. The implementation caches the orthonormal fiber frame $F = W_b Q$ ($d times m$), so forward, inverse, and pullback-gradient evaluation each cost $O(d(r + m))$ ($O(d^2)$ when $r + m = d$), with zero triangular solve and zero $d times d$ Cholesky factorization. This is distinct from the split-harmonic integrator of Section 3: `FrozenDplrHarmonic` advances its microsteps in $O(d k)$ for $k$ low-rank modes.

The degenerate case is part of the specification. On Gaussian targets the Stage 0 gate returns $r = 0$ within its 32 gradient evaluations, the CGTT map is the identity (`MultiDriverCgtt::identity`), and L2 runs its plain mode-centered kernel. A target already represented by $q$ therefore costs a bounded planning check instead of a full subspace fit, and the planning budget spent declining is reported with the run.

Budget accounting in L1 is explicit because the decline decision is worthless without its cost. The budget splits into a discovery portion (Stage 0 HVPs, Lanczos anchors), charged in gradient evaluations, and a fitting portion (Levenberg-Marquardt refinement, hub-fiber swaps, Huber IRLS fits); the 32 gradient figure caps Stage 0 only. If the budget is exhausted mid-refinement the current frame is frozen as accepted and the partial refinement recorded: later statements are conditional on the frozen frame, so validity survives but quality may not. Reporting the charged budget next to $r$ distinguishes a cheap decline, an expensive decline after a full Stage 0 test, and a budget-limited fit. Every threshold (Stage 0 variation tolerance, Stage 2 exactness tolerance, tempering residual tolerance) is a plan number chosen before execution draws exist, echoed with its realized diagnostic in the run record and committed by the plan hash; varying one threshold at a time on planning evaluations is allowed and recorded, choosing one after seeing an execution score is not.

#algorithm(title: "Planning Discovery and Two-Branch Transport Fit (Layer L1)")[
  *Input:* Target gradient oracle and planning key, starting point $x_0$, driver budget, threshold table. *Output:* Frozen frames $W_a, F = W_b Q$, driver functions, CGTT branch functions, and the diagnostic record.
  + Stage 0: probe HVP variation within 32 gradient evaluations. Below tolerance, record $r = 0$ and the identity map, and stop.
  + Stage 1: Lanczos on Richardson HVPs from $"grad"(x_0)$; assemble anchor Hessians along the Lanczos basis $B$.
  + Stage 2: for $r = 0, 1, dots$, Levenberg-Marquardt on $O(d)$ (Cayley retraction) minimizing transverse off-diagonal Hessian energy; take the first $r$ below the exactness tolerance, then apply hub-fiber coupling tie-breaks.
  + Fit each fiber child by Huber IRLS two-branch regression and freeze the log precision functions $ell_j$.
  + If $r = 0$, record the identity setting. Otherwise freeze the frames and branch functions for execution.
]

Two failure modes are recorded rather than hidden. A zero transverse commutator block at the tested anchors rules out new transverse curvature there only; higher-order mismatch (a curved ridge the linear frame misses) can still appear as residual tempering in L3 or bias on nonlinear functionals in the referee score. A mode absent from the probed anchors cannot nominate a driver, so discovery is conditional on anchor coverage; the run record states anchor and gradient counts next to $r$, distinguishing a certified Gaussian decline (Stage 0) from sparse probing.

= Mode-Centered Split-Harmonic Flow, WALNUTS, and Antithetic ROW-MHMC (Pillar M2)

Transport must preserve $tilde(pi)$ while using the subspace frame from Section 2. The mode-centered integrator is a palindromic Strang splitting, $op("kick")(h / 2) compose op("harmonic")(h) compose op("kick")(h / 2)$: a half residual kick $p += (h / 2)(nabla log tilde(pi)(z) + A(z - c))$ (that is, minus half the residual gradient $nabla R$, $R = U - U_0$), then the exact mode-centered diagonal-plus-low-rank (DPLR) harmonic rotation in $O(d k)$, then a second half residual kick at the rotated point with a refreshed gradient. Exactness of the harmonic part is `harmonicStep_energy_invariant`, and reversibility of this palindromic step under momentum flip is `splitHarmonicStep_reversible`, both in `../../../pudding/lean/Cascade/SplitHarmonicWindow.lean`. The cost is $O(d k)$ per step ($k$ low-rank modes) because the harmonic rotation acts through the frozen frame and each kick is one gradient evaluation.

Two reversible kernels sit on this flow, in distinct roles that the frozen plan (`SotaPlan` routing) keeps separate. WALNUTS is dyadic microstepping inside a NUTS trajectory (a reversible forward and backward level selection; the combined WALNUTS and NUTS kernel preserves the target law, `walnutsNutsCombinedInvariant`, in `../../../pudding/lean/Cascade/WalnutsNutsBridge.lean`), not a component of `RowMhmcSampler`. The plan routes CPU stiff and funnel trajectories to WALNUTS-enabled NUTS, subject to the production gate in `nuts.rs`: microstepping stays enabled only if `enable_walnuts_microstep && (walnuts_always_in_production || late_warmup_divergences > 0 || n_warmup == 0)`, evaluated from warmup diagnostics and frozen for production. Batched and windowed trajectories instead go to ROW-MHMC (`RowMhmcSampler`, batched as `RowMhmcSoa`), which contains no WALNUTS tree microstepping. When Stage 0 certifies a constant Hessian with $r = 0$, $d <= 256$, and $2 d + 64$ warmup evaluations available, `plan.rs` forms the central-difference Hessian at step $10^(-4)$ times the plan scale, floors eigenvalues at $10^(-10)$ of the largest, takes one safeguarded Newton mode step, and applies exact Cholesky whitening at step size $1.4$ (jitter $0.2$).

The second kernel couples $L >= 2$ window states in lockstep. ROW-MHMC builds an $L$-state window around the incoming state, forms Boltzmann weights $w_j prop exp(-H_j)$, and selects with $P_(i j) = w_j (1 - eta u_i^top u_j)$, where $u_j = (q_j - bar(q)_w) / max_l op("norm")(q_l - bar(q)_w)$, $bar(q)_w = sum_l w_l q_l$, are Boltzmann-centered position features with $op("norm")(u_j) <= 1$ and $sum_j w_j u_j = 0$, reversal-invariant because they depend on positions only. Production uses $eta in [0, 1)$ (Rust); Lean nonnegativity allows $eta in [0, 1]$. Conditional-window detailed balance is `antitheticKernel_detailed_balance`; variance dominance over plain Boltzmann selection is `antitheticKernel_variance_dominance` ($eta >= 0$). Each transition draws origin $i_0$ as `Unif{0, ..., L-1}`, builds the window, and selects $j$ from row $P_(i_0, dot)$ directly: no post-selection Metropolis $min(1, dot)$ step, only the Rust floating-point $max(0, dot)$ clamp and selection against the row total as a renormalization guard. At $L = 2$ the random origin is load-bearing: fixed origin violates balance when $H(Phi z_0) != H(z_0)$ and $Phi(Phi z_0) != z_0$ (`fixedOriginWindow2_concrete_counterexample`; witness $Phi(q,p)=(q+1,p)$, $H=q^2$, $z_0=(0,0)$), while uniform averaging restores it for a two-sided inverse backward map (`randomOriginWindow2_detailed_balance`, the $L = 2$, $eta = 0$ case).

#algorithm(title: "Frozen Transport Step (Layer L2)")[
  *Input:* Frozen frame and frequencies, step sizes, window length $L >= 2$, coupling $eta in [0, 1)$, routing decision, execution key. *Output:* One transported draw per particle.
  + Route first (`SotaPlan`): stiff or funnel CPU trajectories go to NUTS with WALNUTS microstepping only while the production gate above passes; batched or windowed trajectories go to ROW-MHMC. No setting is updated from execution draws.
  + ROW-MHMC branch: draw origin $i_0$ uniformly from $\\{0, dots, L - 1\\}$, build the $L$-state window with palindromic steps $op("kick")(h / 2) compose op("harmonic")(h) compose op("kick")(h / 2)$ (half residual kick, exact $O(d k)$ DPLR harmonic rotation, half residual kick at the refreshed gradient), form $w_j prop exp(-H_j)$, and select $j$ from the row $P_(i_0, dot) = w_j (1 - eta u_(i_0)^top u_j)$ directly (clamped row, no post-selection Metropolis step).
  + WALNUTS-NUTS branch: run the NUTS trajectory with WALNUTS dyadic microstepping up to its frozen depth cap while the production gate passes.
]

Cost accounting follows the same freeze. Planning gradient evaluations (discovery, refinement, branch fitting) are charged and reported separately from execution evaluations, from the metered lane counter rather than a self-reported estimate, so the split cannot be negotiated after the fact. Step sizes and frequencies are likewise frozen in the plan and echoed in the run record: a step size tuned on execution draws would break the independence between setting and score that the referee in Section 5 relies on.

Mode centering deserves one clarification. Frequencies come from the planning Hessian at the mode, diagonalized in the frozen frame, and are not recomputed at execution draws. `FrozenDplrHarmonic` accepts only positive frequencies: it requires $a > 0$ and $a + lambda_m > 0$ for every mode $m$ (frequencies $sqrt(a)$ and $sqrt(a + lambda_m)$). A direction failing this is never assigned a unit frequency; the floor $a > 0$ must be raised, or the direction left to the residual kick where mismatch stays visible in acceptance rates. Step sizes are frozen in planning against a stated acceptance band; execution outside the band is reported as a planning failure, not repaired mid-run.

= Tail Lightening, Multi-Chart Bridge, and Pushforward Readout (Pillars M3 and L4)

A single chart cannot represent separated modes or tails that are heavier than the proposal tails, and a radial tail map that is only $C^1$ breaks the derivative calculations used downstream: the two-term radial map is not differentiable at the joining radius in its second derivative, `radialFNaiveC1Deriv_not_differentiableAt_R`, in `../../../pudding/lean/Cascade/MultiChartTailBridge.lean`. The engine instead uses the three-term $C^2$ Johnson-Geyer map `RadialF2`: for $b > 0$, $f(r) = r$ for $r <= R$, and $f(r) = r + (exp(b(r - R)) - 1 - b(r - R) - (b(r - R))^2 / 2) / b^2$ for $r > R$. Subtracting the quadratic term makes the second derivative vanish continuously at $r = R$; the map is $C^2$, `radialF_contDiff_two`, and strictly monotone, `radialF_strictMono`, so it lightens or thickens the radial tail without folding the radial coordinate.

Chart reassignment is a jump kernel at fixed chart coordinate $z$. Its detailed balance and invariance are `modeJumpKernel_invariant`, and a chart with zero weight receives zero flux, `modeJump_zero_weight_flux_zero`. Throughout, $B$ counts mode charts only, so there are $B + 1$ charts in total: the defensive broad chart $j = 0$ plus $B$ discovered mode charts (unimodal without a bridge: $B = 0$, the degenerate single-chart path). The floor $w_0 >= 1 / (2 (B + 1))$ applies to the defensive broad chart $j = 0$ (Rust `defensive_floor(B) = 1 / (2 * (B + 1))`), while discovered mode charts carry positive weights $w_j > 0$ by construction, which avoids the zero-weight trap; the floor is fixed in the plan, not estimated from execution draws. Residual mismatch that is not a chart problem is handled by tempering on the residual $R(x) = log tilde(pi)(x) - log q(x)$ along a deterministic even/odd (DEO) swap schedule: the tempered target interpolates between $q$ and $tilde(pi)$ along $R$, with the exponent frozen in planning and moved to the degenerate value zero when the planning residual is within tolerance.

Burn-in for the coupled kernels uses an uncensored $L$-lag coupled protocol in `numenomics-vnext::tce` (`tce/coupled.rs`, VNEXT F-11). Pairs that have not met are resumed rather than silently discarded, meeting times are reported, and an unbiased estimate is returned only under the `unbiased_complete` guard (at least one pair ran and no pair is censored); otherwise the result carries no unbiased claim. Censoring unmet pairs would bias the lag estimate downward, so the protocol records them explicitly.

Readout happens in $theta$ coordinates, in the pushforward moments and zero-variance Stein (ZV-Stein) machinery of `numenomics-vnext::tce` (`tce/polish.rs`, `tce/stationary.rs`), integrated through the same frozen plan (`SotaPlan` routing). If $T$ is the transport pushforward, $h$ is integrable against the pushforward measure, $T$ is AE-measurable, and $psi$ is an integrable zero-mean Stein control variate, then `pushforward_stein_unbiased` states that subtracting $psi$ in latent space leaves the pushforward expectation exact. The Rao-Blackwellized (RB) option averages the conditional expectation over the fiber instead of the sampled point. One warning is built into the readout design: $(integral f dif mu)^2$ and $integral f^2 dif mu$ differ in general, concretely for the zero-mean positive-variance Rademacher measure ($0 != 1$) in `rademacher_sq_integral_ne_integral_sq`, so a variance proxy is never substituted for the squared readout without the hypotheses above.

#algorithm(title: "Bridge and Readout (Layers L3 and L4)")[
  *Input:* Transported draws, frozen chart weights ($w_0$ floored, $w_j > 0$ for mode charts), radial map parameters, residual exponent, lag $L$. *Output:* $theta$ space draws, Stein and RB estimates, and the burn-in record.
  + Map to chart latent coordinates in the exact order $z = F^(-1)(L^(-1)(x - c))$: subtract the chart center $c$, apply the inverse triangular scale $L^(-1)$, then the inverse radial profile $F^(-1)$ where the radius exceeds $R$.
  + Propose chart jumps at fixed $z$ under the floored weights ($w_0 >= 1 / (2 (B + 1))$ on defensive chart $0$) and accept by the jump kernel rule.
  + Temper along the residual $R(x) = log tilde(pi)(x) - log q(x)$ at the frozen exponent on the DEO schedule, or skip this step at exponent zero.
  + Run the coupled burn-in, resuming unmet pairs and reporting an unbiased estimate only when `unbiased_complete` holds.
  + Push draws back to $theta$ coordinates and form the pushforward Stein estimate, with fiber averaging for the RB estimate when L4 is off its degenerate value.
]

Three limitations belong with this layer. The $C^2$ radial map acts on the radius in the chart frame: it repairs radial tail mismatch, not angular mismatch, which remains a discovery problem for L1. The residual tempering exponent is scalar, so a residual large in one region and negligible in another is tempered uniformly, and the degenerate check covers only the tested planning points. The coupled burn-in charges the full lag window for every run; that charge is the price of an uncensored meeting-time record and is reported rather than optimized away by censoring.

Chart admission is a planning decision with the same freeze rule. A mode chart enters the list when planning draws place non-negligible mass in its region, ordered by that score. The floor $w_0 >= 1 / (2 (B + 1))$ sets a positive weight for defensive chart $j = 0$, and each mode chart carries $w_j > 0$, so the jump kernel reaches every admitted chart and `modeJump_zero_weight_flux_zero` applies only to a chart the plan genuinely set to zero. No chart is added during execution: a mode missed in planning appears as referee bias, attributed to L1 coverage rather than absorbed downstream.

= Split-Reference Referee and Three-Tier Benchmark (apin)

Scoring is where a benchmark can be gamed, so the referee is specified before the engines. Let $Q$ estimate $E_pi[f] = p$, and let $A$, $B$ be reference estimates from independent draw streams, with $Q, A, B$ independent, square-integrable (`MemLp` $2$), and $E[A] = E[B] = p$. The split-reference cross term $(Q - A)(Q - B)$ is then unbiased for total MSE, $E[(Q - p)^2] = "bias"^2 + "Var"(Q)$, not squared bias alone (`split_ref_cross_unbiased`, `../../../pudding/lean/Cascade/RefereeRisk.lean`). The same-reference square is biased up by reference variance, `single_ref_sq_biased`, exceeding the cross term by exactly $"Var"(A)$ (`single_vs_split_ref_bias_gap`). Squared bias comes only from replicates: `b2_hat` $= sum_(r != s) (f_r - f_A)(f_s - f_B) / (R(R - 1))$ over $R$ replicates equals $(E[Q_1] - p)^2$ exactly, no variance term (`cross_replicate_ustat_eq_sq_bias`; `NaN` if $R < 2$). Reconciliation: `mse_eq_bias_sq_add_var` splits MSE into squared bias plus $"Var"(Q)$, and `within_run_variance_isolation` gives MSE minus U-statistic equals $"Var"(Q_1)$. The referee checks replicate counts, reference counts, and key separation from the run record, and reports remaining hypotheses as score conditions.

The 64 scored functionals are HMAC-sealed, bounded, and normalized so $"Var"_pi(f)$ is estimable from references. With draw cap $N$ (`n_cap`), $"Bias-ESS"_f = min(N, "Var"_pi(f) / max("mse"_hat(f), "Var"_pi(f) / N))$ (code: `Bias-ESS_f = min(N, Var_pi(f) / max(mse_hat_f, Var_pi(f)/N))`), $"mse"_hat(f) = "mean"_r (f_r - f_A)(f_r - f_B)$: the ratio floored at $"Var"_pi(f) / N$, capped at $N$, with headline $min_f "Bias-ESS"_f$. Secret bounded functionals block trading variance on a known functional against bias on an unscored one; key separation seals the functionals, while $A, B$ still require independent draw streams.

Execution runs in three lanes (@tab:lanes), and a result is admitted only through a lane that passes its gate; a cell recorded through a lane that failed its gate is reported as "--", not as a number.

Promotion between tiers is paired and staged. A claimed result (tier 1) is a self-reported cell. Community corroboration (tier 2) requires two independent donors to reproduce the cell, and 10% of tier 2 cells are reseeded by HMAC canary draws that the donor does not choose. The official tier (tier 3) is an air-gapped Colab crown run: the engine, the referee, and the sealed functionals are taken from frozen artifacts, and only the crown `run.json` records the score. Table 1 in Section 6 reports measured Colab benchmark `run.json` artifacts scored by Referee v2 (tier 1 records prior to multi-donor Flywheel corroboration and public crown deployment).

An HMAC over the cell identifier and a tier secret selects 10% of tier 2 cells, which are reseeded with fresh keys derived from the same HMAC output, so neither claimant nor donors choose the seeds, while the crown auditor can reproduce the reseeding from the commitment. A canary cell that fails to reproduce within tolerance demotes that engine and lane claim back to tier 1, and the two-donor rule is likewise key-based (disjoint substreams recorded as hashes), so a donor cannot corroborate its own run under a second name.

#figure(
  text(size: 8.0pt)[
    #table(
      columns: (1.2fr, 1.8fr, 1.8fr),
      align: (left, left, left),
      table.header([Lane], [Gate], [What the cell records]),
      [`libapin_meter.so` C-ABI], [Native counter signs the evaluation count.], [Gradient and log-density counts from inside the library.],
      [Broker v2, two pinned CPUs], [Core assignment is fixed before the run starts.], [Wall time at a stated core assignment.],
      [Native Port], [32-point parity against the reference implementation.], [Port score, admitted only after parity passes.],
    )
  ],
  caption: [Execution lanes and their admission gates. A gated-out cell is reported as missing ("--"), not as a failing score.],
) <tab:lanes>

Key separation protects the sealed functionals, but the identities still require independent draw streams for $A$ and $B$. The referee checks stream separation from the run record and estimates integrability from reference replicate variance, flagging unstable cells. The gap `single_vs_split_ref_bias_gap` is exactly $"Var"(A)$: a large gap warns that a same-reference leaderboard would rank engines by reference noise, so engines are never ranked by the same-reference square.

= Paired External Bake-Off

Table 1 is JSON-driven from `bakeoff_pending.json` in the manuscript directory; `populate_bakeoff.py` merges the frozen `sota_bakeoff_{cpu1,cpun,gput4}_{dev,val,holdout}.json` artifacts into it without editing the text. The nine rows are this engine and eight external configurations: `nutpie 0.16.11 (C-ABI)`, `CmdStan 2.40.0 (diag_e, dense_e, Pathfinder-8)` (three rows), `walnutpie`, `BlackJAX 1.7.1 (NUTS, Tempered SMC)` (two rows), and `NumPyro 0.22.0`, across `cpu-1`, `cpu-N` (eight cores), and `gpu-T4`. Each cell is the median over shared scorable cases of that row's headline Bias-ESS divided by this engine's on the same case.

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
  caption: [Paired bake-off against this engine, by engine and hardware lane. Status: #bake.status. Each cell is the paired median Bias-ESS ratio to this engine (`cpu-1` 12 cases, `cpu-N` nine unquarantined cases, `gpu-T4` three cases). A "--" marks an unmeasured cell, not zero.],
) <tab:bakeoff>

The `cpu-1` record spans six `dev`, three `val`, and three one-shot `holdout` cases (two seeds, 200k evaluation cap), returning `11/12` reliability `ok`; BlackJAX NUTS ($0.744$) and CmdStan `diag_e` ($0.730$) are closest. On `val_rotated_multidriver_funnel_16d`, greedy Stage 2 discovery grew $r = 7$ and WALNUTS-NUTS spent 199,991 evaluations at $"Bias-ESS" = 1.39$ (`silent_fail`); no validation retuning was applied. One-shot `holdout` returned `3/3 ok` ($303$ on `holdout_skew_anisotropic_64d`, $203$ on `holdout_laplace_multimodal_10d`, and $16.3$ on `holdout_crossed_hierarchy_20d` versus $114$ for CmdStan `diag_e`).

On eight-core `cpu-N`, unquarantined `dev` and `val` (`8/9 ok`, `val_rotated_multidriver_funnel_16d` at $"Bias-ESS" = 1.12$) put BlackJAX Tempered SMC at $0.805$, NumPyro at $0.413$, and nutpie at $0.361$. The one-shot `cpu-N` `holdout` shard (`sota_bakeoff_cpun_holdout.json`) logged $5.46%$ calibration probe drift against the $5.0%$ gate (`quarantined_shards = [0]`) and was left quarantined rather than re-run, so `populate_bakeoff.py` pools only the nine unquarantined cases.

On `gpu-T4`, cold fp64 runs score Bias-ESS $278$ vs $149$ (`gpu_highd_bimodal_64d`, $9.96$ vs $14.6$ s), $112$ vs $102$ (`gpu_blr_50k_64d`, $17.6$ vs $19.1$ s), and $136$ vs $148$ (`gpu_hier_500g_20k` 507D, $14.2$ vs $17.9$ s) against fp32 BlackJAX NUTS (paired median $0.910$; Standard-rung $1.00 / 0.667 / 0.500$ vs $0.00 / 0.667 / 0.333$). The 507D cell replaces an archived v1 run (`sota_bakeoff_gput4_holdout_v1_pre_highd_fix.json`, $"Bias-ESS" = 0.426$, mean error $15.0$, max split $hat(R) = 3.81$) after adding $sqrt(64 / d)$ start scaling, clipped inits, higher L-BFGS caps, and a basin stationarity screen for $d > 64$; both files remain in the repository.

A separate seven-model `applied` Friends split (`sota_bakeoff_friends_applied.json`) scores three BNNs in 40D permutation- and sign-invariant true-class predictive space. Because this engine enforces the 60 s sampling budget internally while external JAX NUTS adapters run unguarded (median wall times of $940$ and $1191$ s on the 612D Digits BNN), it abstained on two targets once the 60 s sampling budget expired ($65.8$ and $76.9$ s total subprocess wall time) and trailed NUTS peers on raw Bias-ESS, while reaching $0.961$ test accuracy (Brier $0.0260$) in $34.7$ s on the 259D Breast Cancer BNN and $0.900$ accuracy in $58.1$ s on the 612D Digits BNN.

Each frozen `run.json` records the engine name and version string, the lane, the planning and execution gradient counts, the frozen settings from @tab:layers, hashes of the three keys, a commitment to the sealed functional list, and per functional the Bias-ESS value, `mse_hat`, `b2_hat`, and the reference variance estimate, together with the headline $min_f "Bias-ESS"_f$. The table cell is the paired ratio of headline Bias-ESS against this engine on the identical case, with the per-functional values retained in the JSON so a reader can recompute any other aggregation. Cells whose reference variance check failed (Section 5) are present in the JSON with a flag and excluded from the headline, and the count of excluded functionals is reported with the cell. Nothing in the aggregation step reads engine identity, so reordering the rows of `bakeoff_pending.json` cannot change a score.

A populated cell contains the paired headline Bias-ESS ratio, the excluded-functional count, the lane identity, and a link to its `run.json` record; any other summary (mean ratio, per-family split) can be recomputed from the stored per-functional values, since aggregation is the only transformation between JSON and table. The reference for a cell is this engine's headline Bias-ESS in the same artifact, so a later improvement cannot silently rewrite an earlier ratio.

== Limitations and Scope

The specification has four stated limits. Discovery is anchor-conditional (Section 2): a mode absent from the probed anchors has no driver. The tail map is radial (Section 4): angular mismatch is left to discovery and tempering, neither guaranteed to absorb it. The referee identities require independence and square integrability (Section 5); bounded sealed functionals keep the latter checkable, but unstable reference estimates produce flagged cells, not scores. Measured cells are single-run tier 1 records prior to multi-donor Flywheel corroboration, so every comparative statement here concerns a paired median over a stated case set, not a population-level ranking of the nine rows. The Appendix A boundary applies throughout: theorems are exact-real statements with hypotheses, measured cells are float64 executions behind parity and lane gates, and the two are never conflated.

#heading(level: 1, numbering: none)[Appendix A: Machine-Checked Theorem Cross-Reference and the Exact-$bb(R)$ Boundary]

The theorems cited in the text are stated and proved in Lean 4 in the `pudding` repository, under `../../../pudding/lean/Cascade/`. The cross-reference is file by file.

- `../../../pudding/lean/Cascade/MultiDriverCgtt.lean`: `hessian_commutator_transverse_block_of_diagonal`, `hessian_commutator_transverse_kernel`, `gaussFiberGradY_second_diff_zero`, `twoBranchPrec_eq_add`, `cgtt_ambient_bijective`, `cgtt_cond_gauss_pullback_factor`.
- `../../../pudding/lean/Cascade/SplitHarmonicWindow.lean`: `harmonicStep_energy_invariant`, `splitHarmonicStep_reversible`, `antitheticKernel_detailed_balance`, `antitheticKernel_variance_dominance`, `fixedOriginWindow2_concrete_counterexample`, `randomOriginWindow2_detailed_balance`.
- `../../../pudding/lean/Cascade/MultiChartTailBridge.lean`: `radialFNaiveC1Deriv_not_differentiableAt_R`, `radialF_contDiff_two`, `radialF_strictMono`, `modeJumpKernel_invariant`, `modeJump_zero_weight_flux_zero`, `pushforward_stein_unbiased`, `rademacher_sq_integral_ne_integral_sq`.
- `../../../pudding/lean/Cascade/RefereeRisk.lean`: `split_ref_cross_unbiased`, `single_ref_sq_biased`, `single_vs_split_ref_bias_gap`, `cross_replicate_ustat_eq_sq_bias`, `mse_eq_bias_sq_add_var`, `within_run_variance_isolation`.
- `../../../pudding/lean/Cascade/Walnuts.lean`: `walnutsMhInvariant`, `walnutsForwardBackwardInvolution`, `walnutsVolumePreserving`.
- `../../../pudding/lean/Cascade/WalnutsNutsBridge.lean`: `walnutsNutsCombinedInvariant`, `walnutsPartialInvolutionBijection`, `partialNutsOrbitInvariant`.

Read by layer, the list is: `MultiDriverCgtt.lean` carries the conditional commutator algebra behind the discovery rank corollary, the Gaussian fiber vanishing, two-branch precision addition, ambient bijectivity, and the foundational conditional Gaussian pullback theorem. `SplitHarmonicWindow.lean` carries energy invariance, palindromic split-step reversibility, conditional-window antithetic detailed balance and variance dominance, and the two window-origin results that make the random origin a requirement rather than a preference. `MultiChartTailBridge.lean` carries the $C^2$ disproof and repair, fixed-$z$ chart-jump invariance with zero-weight flux, and the two readout statements. `RefereeRisk.lean` carries the split-reference risk laws of Section 5 (total-MSE cross term, squared-bias U-statistic, and their variance reconciliation). `Walnuts.lean` and `WalnutsNutsBridge.lean` carry the level selection, volume preservation, and combined invariance statements used for WALNUTS inside NUTS in Section 3. Private helper lemmas in those files are part of the proofs and are not cited in the text.

The boundary of these statements is exact real arithmetic. The Lean theorems quantify over $bb(R)$, finite-dimensional vectors and matrices over $bb(R)$, and kernels defined by the stated formulas, under explicit measurability, integrability (for example `MemLp` membership in `RefereeRisk.lean`), and independence hypotheses. Within that boundary, the Lean-proved building blocks are: `MultiDriverCgtt` (two-branch precision addition, ambient bijectivity, pullback factorization), palindromic split-harmonic reversibility, conditional-window antithetic detailed balance and variance dominance, the $L = 2$, $eta = 0$ random-origin restoration, the $C^2$ `RadialF2` map, fixed-$z$ mode-jump invariance and the zero-weight trap, the WALNUTS plus NUTS orbit bridge, and the split-reference risk laws. Composed at the system level only (not single Lean theorems) are the general-$L$, $eta > 0$ random-origin window composition, the DEO swap schedule, the `SotaPlan` routing between WALNUTS-NUTS and ROW-MHMC, and the `tce` pushforward and coupled components of Section 4. Floating-point execution is outside the theorem scope (rounding, RNG quality, JIT, wall time are build and machine properties, controlled procedurally by the 32-point parity gate, the broker lane's fixed CPU assignment, and the metered `libapin_meter.so` counter). A gated result is a measured cell; a theorem is reported with its hypotheses; the two are not conflated.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from automated coding tools.
