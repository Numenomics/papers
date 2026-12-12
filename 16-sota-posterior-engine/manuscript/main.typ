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
    Posterior engines usually pay for their most general configuration on every target, and they are usually scored against reference draws that the same pipeline could have influenced. This manuscript specifies an engine built around two constraints instead. First, the composition $L_1 arrow.r L_2 arrow.r L_3 arrow.r L_4$ (discovery, transport, bridge, and readout) is fitted in a planning phase and frozen before execution, and every layer can decline to its degenerate setting (subspace dimension $r = 0$, a single chart, a single window origin, or zero residual tempering) when the planning diagnostics do not support the extra structure. Second, the referee in `apin` (Referee v2) scores an engine with split reference draws, so the squared-bias estimate is a cross term between independent references rather than a same-reference square. The transport layer combines a mode-centered $O(d k)$ split-harmonic flow, reversible WALNUTS, and lockstep antithetic windowed HMC. The bridge layer uses a $C^2$ tail map, fixed-coordinate chart jumps with a defensive weight floor, tempering on the log density residual, and an uncensored coupled burn-in. The readout is a pushforward Stein estimate with a Rao-Blackwellized option. Section 6 reports the paired bake-off against six incumbent engines on three hardware lanes. The cells are JSON-driven and currently read "--" pending the Stage A to C Colab `run.json` files, so the empirical ranking is stated as a protocol here and as numbers only when those files land.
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

Two rules govern the composition. *Freeze before execution.* Planning uses pilot draws and a planning key. Execution uses independent draws and an execution key, and no subspace, chart, step size, or tempering exponent is adapted on execution draws. Any diagnostic that selects a setting is therefore independent of the draws it is scored on, which removes the selection bias that arises when a flagged configuration is re-run and re-scored on the same sample. *Decline to degenerate.* Each layer carries a parameter that can collapse it: $r = 0$ makes L1 and the transport map the identity on the transverse complement, one chart makes the L3 jump kernel trivial, and zero residual tempering leaves $q$ unchanged. The default is the degenerate setting. A layer pays its cost only when the planning diagnostic clears a stated threshold, and the threshold itself is frozen in the plan.

The evaluation rule matches the composition rule. The `apin` Referee v2 (Section 5) computes squared error with a split-reference cross term, `split_ref_cross_unbiased`, instead of the same-reference square `single_ref_sq_biased`. The headline metric is Bias-ESS for each scored functional $f$, $"Bias-ESS"_f = "Var"_pi(f) / "MSE"_(hat(f))$, computed on secret functionals that the engine cannot see (Section 5). An engine therefore cannot improve its score by fitting the reference draws, because the two references used in the cross term are independent of each other and the functionals are sealed by HMAC.

#figure(
  text(size: 8.0pt)[
    #table(
      columns: (0.8fr, 1.7fr, 1.7fr, 1.3fr),
      align: (left, left, left, left),
      table.header([Layer], [Setting], [Degenerate value], [Effect at the degenerate value]),
      [L1], [$r$ driver directions], [$r = 0$], [Transport map is the identity.],
      [L2], [Window count $L$, coupling $eta$], [$L = 1$ or $eta = 0$], [Origins are independent.],
      [L3], [Chart count $B$, floor $w_0$, residual exponent], [$B = 1$, exponent $0$], [No chart jump and no tempering.],
      [L4], [Readout averaging], [Point sample], [No fiber averaging.],
    )
  ],
  caption: [Layer settings and their degenerate values. Defaults sit at the degenerate column. A setting leaves that column only when the corresponding planning diagnostic clears its frozen threshold.],
) <tab:layers>

The degenerate column in @tab:layers is also the accounting column. A run record lists, for each layer, whether the setting stayed degenerate or moved, the diagnostic value that decided it, and the planning cost charged for the check. Two runs on the same target can therefore differ in score for a stated reason (a moved setting) rather than for an unstated one (a different default). This matters most for L2, where the window count and the coupling $eta$ change the kernel itself: a comparison between an engine run at $L = 1$ and an engine run at $L = 8$ with $eta > 0$ is a comparison of two kernels, and the run record keeps that visible instead of folding it into a single wall-time number.

= Multi-Driver Subspace Discovery and Two-Branch CGTT (Pillar M1)

Discovery asks which directions carry the mismatch between $q$ and $tilde(pi)$. For drivers indexed by $i$ and $j$ with Hessians $H_i$ and $H_j$, and for an orthonormal basis $Q$ of the complement of the current subspace, the transverse commutator satisfies $op("rank")(Q^top [H_i, H_j] Q) <= 2r$, where $r$ is the current subspace dimension. The two Lean statements behind this bound are `hessian_commutator_transverse_block_of_diagonal` and `hessian_commutator_transverse_kernel` in `../pudding/lean/Cascade/MultiDriverCgtt.lean`. The content for the algorithm is narrow and checkable: if the transverse block is zero, adding a driver does not create new transverse curvature to first order, and the subspace can stop growing. If the block is nonzero, its column space gives candidate directions, ordered by the size of the commutator action.

A second diagnostic uses the Gaussian fiber. For a Gaussian conditional fiber with mean function $b$, the $y$ gradient has vanishing second difference, `gaussFiberGradY_second_diff_zero`. In planning terms this separates the part of the mismatch that a conditional Gaussian can absorb (the fiber part, handled by the two-branch map below) from the part it cannot (the driver part, handled by growing $r$). Directions are then refined in two passes: a deflated Stein pass, which orthogonalizes new candidates against the accepted subspace and scores them by a Stein discrepancy, and a Grassmann Gauss-Newton pass, which moves the subspace on the Grassmann manifold to reduce the same discrepancy. Deflation keeps the accepted basis orthonormal, so the transport layer in Section 3 inherits a well-conditioned frame.

Transport within the discovered subspace uses the one-pass block-triangular map `MultiDriverCgtt`. The map is built from two branches $A$ and $B$ whose log precisions add, `twoBranchPrec_eq_add`, and it is applied in one sweep over coordinates rather than by fixed-point iteration. Its log determinant is available in closed form, $log |det| = -1/2 sum_j ell_j(a)$, where $ell_j(a)$ is the $j$th log precision at the driver point $a$. Bijectivity in the ambient space is `cgtt_ambient_bijective`, and the conditional Gaussian pullback factor used by the weight calculation is `cgtt_cond_gauss_pullback_factor`. Because both the map and its inverse are triangular sweeps, the per-draw cost is $O(d k)$ for subspace dimension $k$, and no dense $d times d$ factor is formed.

The degenerate case is part of the specification, not an afterthought. On Gaussian targets in the diagnostic suite, discovery returns $r = 0$ within at most 32 gradient evaluations, the CGTT map is the identity, and L2 runs its plain mode-centered kernel. A target that is already represented by $q$ therefore costs a bounded planning check instead of a full subspace fit, and the planning budget spent declining is reported with the run.

Budget accounting in L1 is explicit because the decline decision is worthless without its cost. The planning budget is split in the plan into a discovery portion (Stein scoring and commutator tests, charged in gradient evaluations) and a fitting portion (Grassmann refinement and CGTT branch fitting, charged the same way). The 32 gradient figure for Gaussian targets is a ceiling on the discovery portion for the decline check, not a target: a target whose first commutator test is already within tolerance stops there and charges less. If the budget is exhausted mid-refinement, the current frame is frozen as accepted, the partial refinement is recorded, and no further directions are added. Freezing a partial frame is safe for validity because every later statement is conditional on the frozen frame, but it is not safe for quality, and the referee score is where an under-refined frame shows up. Reporting the charged budget next to $r$ distinguishes three situations that a single score cannot: a cheap decline ($r = 0$ at low cost), an expensive decline ($r = 0$ after a full commutator test), and a budget-limited fit (a nonzero $r$ whose refinement stopped early).

Thresholds are recorded with the same care. Each decline threshold (the commutator tolerance, the Stein score cutoff for accepting a direction, and the residual tolerance for skipping tempering) is a number in the plan, chosen before execution draws exist, and the run record echoes the realized diagnostic next to it. A sensitivity check that varies one threshold at a time on planning draws is allowed and its values are recorded, because planning draws are exactly the draws a threshold is permitted to see. What is not permitted is the reverse order: choosing a threshold after seeing an execution score. The distinction is enforced by construction rather than by honor. The execution key cannot regenerate planning draws, and the plan hash in the run record commits to the threshold values before the execution phase starts.

#algorithm(title: "Planning Discovery and Two-Branch Transport Fit (Layer L1)")[
  *Input:* Pilot draws and planning key, proposal $q$, driver budget, threshold table. *Output:* Frozen subspace frame $Q$, driver functions, CGTT branch functions, and the diagnostic record.
  + Score candidate directions by deflated Stein discrepancy against the accepted frame.
  + Refine the frame by Grassmann Gauss-Newton steps while the discrepancy decreases.
  + Test the transverse commutator block. Stop when its action is within tolerance or the gradient budget is spent, and record $r$.
  + Fit the two CGTT branches on the accepted frame and freeze the log precision functions $ell_j$.
  + If $r = 0$, record the identity setting and stop. Otherwise freeze $Q$ and the branch functions for execution.
]

Two failure modes are recorded rather than hidden. First, a zero transverse commutator block does not prove that the target and the proposal agree transverse to the subspace. It rules out new transverse curvature at the tested drivers, at the tested points. Higher-order mismatch (a curved ridge that the linear frame misses) can still be present, and it will appear in L3 as residual tempering or in the referee score as bias on nonlinear functionals. Second, a pilot that never visits a mode cannot nominate a driver for that mode. Discovery is a planning step over pilot draws, so its output is conditional on pilot coverage. The run record states the pilot draw count and the discovery gradient count next to the frozen $r$, so a reader can tell a certified $r = 0$ on a Gaussian from an $r = 0$ that merely reflects a small pilot.

= Mode-Centered Split-Harmonic Flow, WALNUTS, and Antithetic ROW-MHMC (Pillar M2)

Transport must preserve $tilde(pi)$ while using the subspace frame from Section 2. The base integrator is a mode-centered $O(d k)$ split-harmonic flow: one step applies the harmonic part exactly in the frame defined by the mode-centered frequencies, then applies the residual kick from the remaining gradient. Exactness of the harmonic part is `harmonicStep_energy_invariant`, and reversibility of the split step under momentum flip is `splitHarmonicStep_reversible`, both in `../pudding/lean/Cascade/SplitHarmonicWindow.lean`. The cost is $O(d k)$ per step because the harmonic rotation acts coordinatewise in the transported frame and the residual kick is a gradient evaluation.

On top of the flow sit two reversible kernels. WALNUTS selects a trajectory level by a reversible forward and backward pass, and the combined WALNUTS and NUTS kernel preserves the target law, `walnutsNutsCombinedInvariant`, in `../pudding/lean/Cascade/WalnutsNutsBridge.lean`. The implementation keeps the depth at which the combined kernel is applied fixed in the plan, so the execution phase contains no data-dependent kernel choice.

The second kernel couples $L$ window origins in lockstep. Antithetic Random-Origin Windowed HMC (ROW-MHMC) uses the transition weights $P_(i j) = w_j (1 - eta u_i^top u_j)$, where $w$ is the window weight vector, $u_i$ are unit origin directions, and $eta in [0, 1]$ controls the antithetic coupling. Detailed balance for this kernel is `antitheticKernel_detailed_balance`, and the variance comparison against independent origins is `antitheticKernel_variance_dominance`. The random origin is load-bearing. With a fixed origin and $L = 2$, detailed balance fails, `fixedOriginWindow2_concrete_counterexample`, and averaging the origin over its distribution restores balance, `randomOriginWindow2_detailed_balance`. The engine therefore draws the window origin from the frozen plan distribution at each coupled step and never fixes it across a run.

#algorithm(title: "Frozen Transport Step (Layer L2)")[
  *Input:* Frozen frame $Q$, frequencies, step sizes, window weights $w$, coupling $eta$, execution key. *Output:* One transported draw per particle.
  + Apply the harmonic rotation exactly in the mode-centered frame.
  + Apply the residual kick from the gradient at the rotated point.
  + Run the WALNUTS level selection up to its frozen depth cap.
  + Draw a fresh window origin from the frozen origin distribution and apply the antithetic ROW-MHMC weights $P_(i j) = w_j (1 - eta u_i^top u_j)$.
  + Accept or reject by the Metropolis rule of the combined kernel. No setting in this list is updated from execution draws.
]

Cost accounting follows the same freeze. Planning gradient evaluations (discovery, frame refinement, and branch fitting) are charged to the run and reported separately from execution gradient evaluations, because the two phases buy different things. A method that spends heavily in planning and lightly in execution will look cheap in an execution-only column and expensive in a planning column. The bake-off in Section 6 reports both, from the metered lane counter rather than from a self-reported estimate, so the split cannot be negotiated after the fact. Step sizes and frequencies are likewise frozen. A step size tuned on execution draws would invalidate the reversibility statements only in the selection sense (the kernel would still be reversible at the tuned value), but it would break the independence between setting and score that the referee in Section 5 relies on, so the plan carries the values and the run record echoes them.

Mode centering deserves one clarification. The frequencies in the harmonic rotation come from the pilot Hessian at the planning mode, diagonalized in the frozen frame, and they are not recomputed at execution draws. If the pilot Hessian is singular in a direction, that direction enters the frame with a unit frequency and its curvature mismatch is left to the residual kick, where it is visible in acceptance rates rather than hidden inside a re-estimated rotation. Step sizes are selected in planning to hit a stated acceptance band on pilot trajectories and then frozen. An execution phase whose acceptance falls outside the band is reported as a planning failure in the run record. It is not repaired mid-run, because a mid-run repair would make the kernel a function of execution draws and would void the independence the referee assumes. The cost of a bad plan is therefore a visibly bad cell, which is the correct incentive for the planning stage.

= Tail Lightening, Multi-Chart Bridge, and Pushforward Readout (Pillars M3 and L4)

A single chart cannot represent separated modes or tails that are heavier than the proposal tails, and a radial tail map that is only $C^1$ breaks the derivative calculations used downstream. The two-term radial map is not differentiable at the joining radius in its second derivative, `radialFNaiveC1Deriv_not_differentiableAt_R`, in `../pudding/lean/Cascade/MultiChartTailBridge.lean`. The engine instead uses the three-term quadratic-subtracted Johnson-Geyer map, which subtracts a quadratic term chosen so the second derivative matches at the join. That map is $C^2$, `radialF_contDiff_two`, and strictly monotone, `radialF_strictMono`, so it lightens or thickens the radial tail without folding the radial coordinate.

Chart reassignment is a jump kernel at fixed chart coordinate $z$. Its detailed balance and invariance are `modeJumpKernel_invariant`, and a chart with zero weight receives zero flux, `modeJump_zero_weight_flux_zero`. To keep every chart reachable in planning, the chart weights carry a defensive floor $w_0 >= 1 / (2 (B + 1))$ for $B$ charts, with the floor fixed in the plan rather than estimated from execution draws. Residual mismatch that is not a chart problem is handled by DEO tempering on the residual $R(x) = log tilde(pi)(x) - log q(x)$: the tempered target interpolates between $q$ and $tilde(pi)$ along $R$, with the exponent frozen in planning and moved to the degenerate value zero when the planning residual is within tolerance.

Burn-in for the coupled kernels uses an uncensored $L$-lag coupled protocol (VNEXT F-11). Couplings are run for the full lag window without discarding pairs that have not met, and the meeting-time distribution is reported as part of the run record. Censoring unmet pairs would bias the lag estimate downward, so the protocol records them explicitly.

Readout happens in $theta$ coordinates. If $T$ is the transport pushforward and $f$ is a Stein control variate for $tilde(pi)$, the pushforward identity `pushforward_stein_unbiased` states that the transported estimate targets the same expectation as the target-space estimate under its stated measurability and integrability hypotheses. The RB option averages the conditional expectation over the fiber instead of the sampled point. One warning is built into the readout design: $(integral f dif mu)^2$ and $integral f^2 dif mu$ differ in general, `rademacher_sq_integral_ne_integral_sq`, so a variance proxy is never substituted for the squared readout without the hypotheses of the pushforward theorem.

#algorithm(title: "Bridge and Readout (Layers L3 and L4)")[
  *Input:* Transported draws, frozen chart weights with floor $w_0$, radial map parameters, residual exponent, lag $L$. *Output:* $theta$ space draws, Stein and RB estimates, and the burn-in record.
  + Apply the inverse radial map where a draw lies outside the inner chart radius.
  + Propose chart jumps at fixed $z$ under the floored weights and accept by the jump kernel rule.
  + Temper along the residual $R(x) = log tilde(pi)(x) - log q(x)$ at the frozen exponent, or skip this step at exponent zero.
  + Run the coupled burn-in for the full lag window, recording unmet pairs as unmet.
  + Push draws back to $theta$ coordinates and form the Stein estimate, with fiber averaging for the RB estimate when L4 is off its degenerate value.
]

Three limitations belong with this layer. The $C^2$ radial map acts on the radius in the chart frame. It repairs radial tail mismatch and does not repair angular mismatch, which remains a discovery problem for L1. The residual tempering exponent is scalar. A residual that is large in one region and negligible in another is tempered uniformly, so the degenerate check (planning residual within tolerance) is a statement about the tested pilot points and no more. The coupled burn-in charges the full lag window for every run, including runs whose couplings meet early. That charge is the price of an uncensored meeting-time record, and it is reported in the run record instead of being optimized away by censoring.

Chart admission is a planning decision with the same freeze rule. A chart enters the list when pilot draws place non-negligible Stein-scored mass in its region, and charts are ordered by that planning score. The defensive floor $w_0 >= 1 / (2 (B + 1))$ then guarantees that even the last chart in the order keeps a positive planning weight, so the jump kernel can reach it and `modeJump_zero_weight_flux_zero` applies only to a chart whose weight the plan genuinely set to zero. No chart is added during execution. A mode that the pilot missed therefore cannot be repaired by L3 at execution time. It can only appear as bias in the referee score, which is the intended signal: the failure is attributed to pilot coverage in L1, where it can be fixed by a better pilot, instead of being absorbed silently by a downstream layer with access to execution draws.

= Split-Reference Referee and Three-Tier Benchmark (apin)

Scoring is where a benchmark can be gamed, so the referee is specified before the engines. Let $Q$ be an engine estimate of $EE_pi[f]$ and let $A$ and $B$ be two reference estimates of the same quantity from independent reference draws. The split-reference cross term $(Q - A)(Q - B)$ is unbiased for the squared bias, `split_ref_cross_unbiased`, in `../pudding/lean/Cascade/RefereeRisk.lean`. The same-reference square $(Q - A)^2$ is biased by the reference variance, `single_ref_sq_biased`, and the gap between the two is `single_vs_split_ref_bias_gap`. With two engine replicates the cross-replicate U-statistic equals the squared bias plus a variance term that is reported separately, `cross_replicate_ustat_eq_sq_bias`, and `mse_eq_bias_sq_add_var` decomposes total mean squared error into the same two parts. All of these statements carry integrability and independence hypotheses in the Lean file. The referee checks the hypotheses that can be checked from the run record (replicate counts, reference draw counts, and key separation) and reports the rest as conditions on the score.

The scored functionals are sealed. There are 64 HMAC-seeded secret bounded nonlinear and parity functionals, each normalized so that $Var_pi(f)$ is estimable from the reference draws. The score for functional $f$ is Bias-ESS, $"Bias-ESS"_f = "Var"_pi(f) / "MSE"_(hat(f))$, reported per functional and aggregated by paired comparisons on identical cells. Because the functionals are secret and bounded, an engine cannot trade variance on one known functional against bias on an unscored one, and cannot inflate a score with a heavy-tailed estimate of a single moment.

Execution runs in three lanes, and a result is admitted only through a lane that passes its gate. The metered lane loads `libapin_meter.so` through its C-ABI and counts target evaluations inside the native library. The broker lane runs the engine in a separate process under Broker v2 on two pinned CPUs, which fixes the core assignment and removes scheduler noise from the wall-time column. The native port lane admits an engine only after a 32-point parity gate, in which the port reproduces the reference implementation at 32 fixed points within the stated tolerance. A cell recorded through a lane that failed its gate is reported as "--", not as a number.

Promotion between tiers is paired and staged. A claimed result (tier 1) is a self-reported cell. Community corroboration (tier 2) requires two independent donors to reproduce the cell, and 10% of tier 2 cells are reseeded by HMAC canary draws that the donor does not choose. The official tier (tier 3) is an air-gapped Colab crown run: the engine, the referee, and the sealed functionals are taken from frozen artifacts, and only the crown `run.json` records the score. The bake-off table in Section 6 uses tier 3 cells only. Until those files exist, its cells are "--".

The canary step is mechanical. For each tier 2 cell, an HMAC over the cell identifier (engine, lane, target, and functional set commitment) and a tier secret selects a 10% subsample of cells. Selected cells are reseeded with fresh keys derived from the same HMAC output, so neither the claimant nor the donors choose the canary seeds, and the reseeding is reproducible by the crown auditor from the commitment without revealing the secret to the donors. A canary cell that fails to reproduce its tier 2 score within the stated tolerance demotes the whole tier 2 claim for that engine and lane back to tier 1, because a single reseeded failure shows the original score depended on seed choice. The two-donor rule is likewise key-based: the two reproductions must use disjoint key substreams, recorded as hashes in the cell record, so a donor cannot corroborate its own run by re-running it under a second name. Tier 3 removes the remaining trust assumption. The crown run executes frozen artifacts on an air-gapped Colab runtime with no network path to the claimant, and its `run.json` is the only artifact the official table reads.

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

The hypothesis checklist deserves one explicit paragraph, because the cross-term identity is where a careless benchmark goes wrong. `split_ref_cross_unbiased` requires independent references $A$ and $B$, a fixed engine estimate $Q$ independent of both, and square integrability of the three quantities. The referee enforces independence by key separation (engine, reference A, and reference B keys are drawn from disjoint substreams and recorded as hashes), and it estimates the integrability side empirically from reference replicate variance. When a functional is heavy-tailed enough that the reference variance estimate is itself unstable, the cell is flagged rather than scored, because the boundedness of the sealed functionals is what keeps this check meaningful. `single_ref_sq_biased` is retained in the codebase as a diagnostic: the gap `single_vs_split_ref_bias_gap` estimates the reference variance contribution, and a large gap is a warning that a same-reference leaderboard would have ranked engines by their reference noise. Engines are never ranked by the same-reference square in the official table.

= Paired External Bake-Off

Table 1 is JSON-driven from `bakeoff_pending.json` in the manuscript directory. Replacing that file with the Stage A to C Colab outputs (one `run.json` per engine and lane) repopulates every cell without editing the text. The engines are `numenomics` (this engine), `nutpie 0.16.11 (C-ABI)`, `CmdStan 2.40.0 (diag_e, dense_e, Pathfinder-8)` (three rows), `walnutpie`, `BlackJAX 1.7.1 (NUTS, Tempered SMC)` (two rows), and `NumPyro 0.22.0`. The lanes are `cpu-1` (one core), `cpu-N` (all cores), and `gpu-T4`. Each cell will hold the paired Bias-ESS against the incumbent on the same cell, computed by the Section 5 referee from the same sealed functionals.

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
  caption: [Paired bake-off against the incumbent, by engine and hardware lane. Status: #bake.status. Cells read "--" until the Stage A to C Colab `run.json` files populate them. A "--" is a missing tier 3 cell, not a zero score.],
) <tab:bakeoff>

Two readings of the empty table are worth stating plainly. First, no ranking is claimed in this manuscript: the composition rules in Sections 2 to 4 are stated with their Lean hypotheses (Appendix A), and the empirical question of which engine wins which cell is exactly what the pending files answer. Second, the table is paired by construction. Every engine sees the same targets, the same sealed functionals, and the same split references, and the score is a within-cell comparison, so a cell that remains "--" for one engine and is populated for another is reported as missing rather than as a win. When the files land, the text of this section stays unchanged and only Table 1 changes, which is the point of driving it from JSON.

Each Stage A to C `run.json` records the engine name and version string, the lane, the planning and execution gradient counts, the frozen settings from @tab:layers, hashes of the three keys, a commitment to the sealed functional list, and one Bias-ESS value per functional with its reference variance estimate. Aggregation across functionals is paired: for each cell, the reported number is the median Bias-ESS ratio against the incumbent on identical functionals, with the per-functional values retained in the JSON. A median is used because Bias-ESS ratios are heavy-tailed across functionals, and the retained values let a reader recompute any other aggregation. Cells whose reference variance check failed (Section 5) are present in the JSON with a flag and absent from the median, and the count of excluded functionals is reported with the cell. Nothing in the aggregation step reads engine identity, so reordering the rows of `bakeoff_pending.json` cannot change a score.

A populated cell will contain four things: the median paired Bias-ESS ratio, the count of functionals excluded by the reference variance check, the lane and tier identifiers, and a link to the `run.json` record. A reader who wants a different summary (a mean ratio, a per-functional minimum, or a separation by functional family) can recompute it from the per-functional values in the JSON, because the aggregation step is the only transformation between the stored values and the table. That separation matters for the incumbent comparison in particular: the incumbent for a `cpu-1` cell is the best tier 3 number on that lane and target set at the time the crown run executes, and the JSON records which incumbent value was used, so a later improvement by another engine does not silently rewrite earlier ratios.

== Limitations and Scope

The engine specification has four stated limits. First, discovery is pilot-conditional (Section 2): a mode absent from the pilot has no driver, and the run record shows the pilot size so the limit is visible. Second, the tail map is radial in the chart frame (Section 4): angular mismatch is left to discovery and residual tempering, and neither is guaranteed to absorb it. Third, the referee identities require independence and square integrability (Section 5): the sealed functionals are bounded by construction, which keeps the integrability side checkable, but a target whose reference estimates are unstable will produce flagged cells rather than scores. Fourth, the bake-off rankings are pending tier 3 files (Table 1): until the crown `run.json` records land, every comparative statement in this manuscript is a statement about the protocol and its proved identities, not about measured performance on the nine engine rows. The Lean boundary in Appendix A applies to the same list: communicated results are theorem statements over exact reals with hypotheses, measured cells are float64 executions behind parity and lane gates, and the manuscript keeps the two kinds of statement separate throughout.

#heading(level: 1, numbering: none)[Appendix A: Machine-Checked Theorem Cross-Reference and the Exact-$bb(R)$ Boundary]

The theorems cited in the text are stated and proved in Lean 4 in the `pudding` repository, under `../pudding/lean/Cascade/`. The cross-reference is file by file.

- `MultiDriverCgtt.lean`: `hessian_commutator_transverse_block_of_diagonal`, `hessian_commutator_transverse_kernel`, `gaussFiberGradY_second_diff_zero`, `cgtt_ambient_bijective`, `cgtt_cond_gauss_pullback_factor`.
- `SplitHarmonicWindow.lean`: `harmonicStep_energy_invariant`, `splitHarmonicStep_reversible`, `antitheticKernel_detailed_balance`, `antitheticKernel_variance_dominance`, `fixedOriginWindow2_concrete_counterexample`, `randomOriginWindow2_detailed_balance`.
- `MultiChartTailBridge.lean`: `radialFNaiveC1Deriv_not_differentiableAt_R`, `radialF_contDiff_two`, `radialF_strictMono`, `modeJumpKernel_invariant`, `modeJump_zero_weight_flux_zero`, `pushforward_stein_unbiased`, `rademacher_sq_integral_ne_integral_sq`.
- `RefereeRisk.lean`: `split_ref_cross_unbiased`, `single_ref_sq_biased`, `cross_replicate_ustat_eq_sq_bias`.
- `Walnuts.lean`: `walnutsMhInvariant`, `walnutsForwardBackwardInvolution`, `walnutsVolumePreserving`.
- `WalnutsNutsBridge.lean`: `walnutsNutsCombinedInvariant`, `walnutsPartialInvolutionBijection`, `partialNutsOrbitInvariant`.

Read by layer, the list is: `MultiDriverCgtt.lean` carries the discovery rank bound, the Gaussian fiber vanishing, ambient bijectivity, and the conditional Gaussian pullback factor used in Sections 2 and 3. `SplitHarmonicWindow.lean` carries energy invariance, split-step reversibility, the antithetic kernel balance and variance statements, and the two window-origin results that make the random origin a requirement rather than a preference. `MultiChartTailBridge.lean` carries the $C^2$ disproof and repair, chart-jump invariance with zero-weight flux, and the two readout statements. `RefereeRisk.lean` carries the split-reference algebra of Section 5. `Walnuts.lean` and `WalnutsNutsBridge.lean` carry the level selection, volume preservation, and combined invariance statements used for the WALNUTS kernel in Section 3. Private helper lemmas in those files are part of the proofs and are not cited in the text.

The boundary of these statements is exact real arithmetic. The Lean theorems quantify over $bb(R)$, finite-dimensional vectors and matrices over $bb(R)$, and kernels defined by the stated formulas, under explicit measurability, integrability (for example `MemLp` membership in `RefereeRisk.lean`), and independence hypotheses. Floating-point execution is outside the theorem scope: float64 rounding, RNG stream quality, JIT compilation, and wall time are properties of a particular build and machine, and the manuscript makes no theorem claim about them. Their control is empirical and procedural. The 32-point parity gate in Section 5 checks that a native port reproduces the reference map at fixed points, the broker lane fixes CPU assignment for timing cells, and the metered lane counts evaluations inside `libapin_meter.so` rather than trusting a self-reported counter. A result that passes those gates is reported as a measured cell. A theorem is reported as a theorem, with its hypotheses, and the two are not conflated.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from automated coding tools.
