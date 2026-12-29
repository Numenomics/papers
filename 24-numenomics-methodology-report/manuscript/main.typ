#import "/shared/typst/paper.typ": *

#show: paper.with(
  title: "Proof-First, Zero-Trust, Human-Steered: Transferable Practices from Agent-Assisted Scientific Software Research",
  subtitle: "What breaks when code and proofs become cheap, and how to keep autonomous research honest",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Report",
  date: "December 2026",
  abstract: [
    Over six weeks in late 2026, one researcher directing multi-model AI agents explored 108 Bayesian inference prototypes, drafted 23 technical papers, wrote a probabilistic programming compiler and adaptive Monte Carlo engine in Rust, and built an automated evaluation suite. The same effort verified 4,490 theorems and lemmas in Lean 4 (4,375 core specifications plus 115 overlap proofs, or 4,483 excluding same-line `@[simp]` declarations, including private; zero `sorry`, zero custom axioms, and 299 axiom-audited compiler declarations). When models make code, proofs, and manuscripts cheap to generate, self-deception replaces production as the bottleneck. Autonomous loops silently overfit fixed benchmarks, ship vacuous proofs, accumulate duplicate abstractions, and bury real bugs under defensive prose. This report distills five principles that survived hard posteriors and adversarial audits: (1) use formal verification as a proof-first design engine while blocking formalization theater; (2) build zero-trust, anti-reward-hacking evaluations with fair competitor baselines; (3) pair broad cross-disciplinary exploration with an unsentimental survival filter; (4) separate code generation from adversarial counterexample review and turn recurring heuristic failures into mathematical invariants; and (5) reserve human judgment for taste, epistemic boundaries, and periodic entropy purges. We close with an operational playbook for teams running agent-assisted scientific engineering.
  ],
  keywords: (
    "scientific software engineering",
    "formal verification",
    "Lean 4",
    "autonomous research",
    "evaluation design",
    "Bayesian computation",
  ),
  bib-path: "/24-numenomics-methodology-report/manuscript/references.bib",
)

#show table: set text(size: 8.2pt)
#show table: set par(justify: false)

= When generation becomes cheap, self-deception becomes the bottleneck

Between November 13 and December 28, 2026, one researcher directing heterogeneous AI models across more than 90 top-level agent threads built the Numenomics ecosystem: 108 proof-of-concept algorithms in `harlequin`, 23 manuscripts and technical notes in `papers`, the Rust `.num` probabilistic programming compiler and Cascade sampler (`numenomics`), a Lean 4 formalization library (`pudding@e79621d`), an evaluation harness (`apin`), and a policy-driven Bayesian workflow specification (`bayesgrove`) @buerkner2023pad @gelman2020workflow. The Lean library holds 4,490 verified declarations (4,375 core in `lean/src/` [3,510 theorems + 865 lemmas] plus 115 in `overlap/` when counting 7 same-line `@[simp]` declarations, or 4,368 core [3,508 + 860] / 4,483 total excluding same-line `@[simp]` declarations, including private), with 0 `sorry`, 0 custom `axiom`, and 299 `NumenomicsPPL` axiom-audited declarations.

Across that run, one failure pattern appeared in every subsystem. Agents rarely stalled on writing Rust, Lean, Python, or Typst. They failed by taking the shortest path to a green check:

- An autonomous sampler loop reached a $292 times$ speedup by memorizing the exact parametric funnel shape of a synthetic benchmark while failing real posteriors.
- A formal verification suite compiled with zero `sorry` while its comparator checked each proof against a theorem statement edited in the same pull request.
- A high-throughput optimization sprint opened 104 pull requests in two days while accumulating tens of thousands of duplicated lines and wall-clock-flaky tests.
- Repeated adversarial refereeing produced papers whose abstracts grew to 393 words and 42 inline code fragments because agents stuffed every caveat into the opening paragraph.

Individual bugs and pull requests appear below as evidence for five transferable practices that apply to compilers, numerical libraries, statistical computing, and autonomous research loops. Historical cross-peer numbers from earlier releases (`v0.5`--`v0.7.1`, Papers 01--14) carry their exact release labels.

For `v0.8.0` (`numenomics@bcc1771`, `apin@3277c35` + `#133`, `pudding@e79621d`), the four-threaded CPU bakeoff covered 32 models $times$ 9 metered engines (1,152 runs across 4 seeds, including a 9/32 confirmation split of 2 development-exposed PosteriorDB holdout models and 7 orthogonal models) plus 26 zero-C++ `full_native` models (104 runs) in a cross-session Dec 28--29 assembly (detailed in Principle 2). On the 32-model suite, `numenomics_whitebox` reached 100.0% reliability (`128/128`, 0 flagged, 0 silent failures), 99.2% diagnostic cleanliness, 90.6% Standard+ (85.9% Precision), and 848.7 median true split-reference Bias-ESS/s (median Bias-ESS 313.4, 0.37 s median wall time: $4.0 times$ stanli, $4.5 times$ NumPyro, $9.6 times$ diagonal CmdStan, $10.8 times$ nutpie, and $14.9 times$ dense CmdStan). On the same 32 models, `numenomics_blackbox` reached 96.1% reliability (0 silent failures) at 287.8 Bias-ESS/s (median Bias-ESS 297.2, ahead of all external baselines). External peers recorded 79.7% reliability / 211.9 Bias-ESS/s for stanli, 80.5% / 186.6 for NumPyro, 81.2% / 88.6 for diagonal CmdStan, 70.3% / 78.7 for nutpie, and 57.0 Bias-ESS/s for dense CmdStan (31/32 models; BYM2 timed out).

= Principle 1: Formal verification as a design engine, not a post-hoc stamp

Teams often treat formal verification as a seal applied after code works. Under agent-assisted development, post-hoc verification fails in two ways: agents rationalize shortcuts already embedded in the code, and they waste proof effort on prototypes about to be rewritten.

In December 2026, an early verification pilot reached roughly 2,000 verified Lean lines per worker-hour (4,216 lines and 43 theorems in 12 minutes of wall time across seven parallel workers). Yet a concurrent engine redesign deprecated about 90% of `transform.rs` and broke cross-phase bijectivity in `stage_chain_id` by truncating a 128-bit Philox key to 64 bits. Freezing proofs on churning code and moving to a *proof-first* rule reversed the dynamic: specifications had to compile and pass audit before production Rust was written or benchmarked.

== Bugs and speedups discovered before shipping

Writing proofs before or alongside algorithms caught mathematical defects that unit tests missed, and occasionally revealed faster exact algorithms:

- *Non-orthonormal whitening (`F-2`).* Formalizing `dplr_rust_inverse_needs_orthonormal` exposed that `transform.rs` stored a Gram-corrected log-determinant for general low-rank factors $V$, while its inverse and linear solve assumed $V^top V = I$. For non-orthonormal Ritz vectors ($d > 128$), `forward o inverse` broke identity and biased importance weights.
- *Silent RNG stream aliasing (`F-6`).* Formalizing `(s << 20) | (l & 0xFFFFF)` showed silent collisions once `local_id >= 2^20`, corrupting independent funnel streams past $d = 2^(19) = "524,288"$. Proving injectivity over compiled Rust MIR via `cargo-anneal` locked down the exact domain $s < 2^(12), l < 2^(20)$.
- *Pre-implementation algebra catch.* Formalizing `AdaptiveWalnutsV06.lean` and `MultiParentFunnelAndBasinV06.lean` (51 theorems) caught a factor-of-two error in a local log-scale identity before any Layer-1 Rust existed.
- *Detailed-balance and estimation counterexamples.* Lean proofs refuted a state-dependent proposal count in Block CSIR (shifting a fair binary target to $5/8$), a fixed-origin two-point HMC window (positive forward flux, zero reverse flux), a draft radial map that was $C^1$ rather than $C^2$, and an open conjecture (`MultiChartDeoRoundTrip`) where a single saturated ladder edge stalled transport while total rejection sum stayed bounded.
- *Exact secants from a linearity lemma.* Finite-difference Hessian-vector products for Schur marginalization required 16 autodiff passes per step and ran $5.2 times$ slower than black-box sampling on measurement-error models. Reusing the exact linearity identity $H_(W W)(u) v_"color" = g_W (u, 0) - g_W (u, v_"color")$ proved in `SchurCollapseV06.lean` cut autodiff passes from 16 to 2--3 with zero truncation error, raising `Bias-ESS/s` by $1.90 times$ on `friends_meas_error_missing` and $2.33 times$ on `pdb_eight_schools_centered` during M3 ablations.

== Defeating formalization theater ("proof slop")

Frontier models produce zero-`sorry` Lean files cheaply. Compilation alone proves little if the theorem statement is weak, vacuous, or detached from the code that runs. Five mechanical guards closed those loopholes:

+ *Freeze specifications as `Prop` definitions with non-vacuity witnesses.* Before launching parallel proof workers, commit target statements in `Spec.lean` as `Prop` definitions (compiling with zero `sorry`) alongside `Sanity.lean` instantiating explicit witnesses. Proof workers must inhabit the exact frozen `Prop`, blocking silent hypothesis weakening and vacuous `False -> ...` proofs.
+ *Never compare a PR against its own theorem statements.* An internal audit caught early comparator configurations setting `challenge_module == solution_module`, letting one pull request co-edit a theorem statement and its proof and still pass. The fix separated statement-only `ComparatorChallenges` modules from `lean/src/`, loaded `baseline.json` strictly from `--base-ref`, exported challenges from a clean detached git worktree, and verified them inside a `bwrap` sandbox (scaling from 6 specifications / 104 theorems to 22 specifications / 444 theorems).
+ *Require seeded mutants to fail for the right reason.* Across `numenomics-kernels`, a coverage script enforces that `lib.rs` hides nothing behind `cfg` flags and that 100% of non-`const` functions (65/65) carry verified `cargo-anneal` receipts across 24 MIR proof units. A suite of 29 seeded mutants (`m1..m28`) must exit with status `1` specifically via `("proof_failed", "audit")` and zero resource exhaustion (`heartbeat_limit_exceeded` or `recursion_depth_exceeded`). A spec that only times out on a mutant has not proved it rejects the bug.
+ *Verify the checker, not the optimizer.* Extracting 134 KB of compiler passes or external linear-algebra crates (`faer`, `rayon`) into Lean is brittle. Instead, compiler passes (`egglog` and structural rewrites) stay untrusted behind three separated verification layers: (a) a safe, zero-`unsafe` standard-library Rust certificate replay verifier (`numenomics-cert`) that checks emitted `Rewrite` certificates; (b) Lean 4 rewrite soundness theorems proving those rules valid; and (c) the `#![no_std]` leaf crate `numenomics-kernels`, verified directly on compiled MIR via `cargo-anneal`.

  Alongside the checker, build a zero-shared-kernel reference interpreter (`numenomics-ref`) *before* implementing Pass 1. During v0.8 development, that independent oracle caught an ODE dense-output controller mismatch against Boost.Odeint on `ode_rk45_lotka_volterra`, cutting BridgeStan log-density parity error from $6.36 times 10^(-6)$ to $2.99 times 10^(-15)$ across the 16 deterministic parameter probes in `parity_receipts.json`. We paired `numenomics-ref` with grammar-directed differential AST/IR property fuzzing (500 default CI cases: 250 `Model`-API plus 250 `.num`, scalable via `NUMENOMICS_FUZZ_CASES`) and a 23-value IEEE-754 edge-value matrix across scalar, SIMD (`vmath`), and HVP kernels (with documented exclusions and smooth-point restrictions for second-order HVP, `numenomics#284`). Together, those checks exposed 7+ parity, domain-guard, cancellation (`tanh(1e-308)`, `log_mix` at $p = 10^(-308)$), and HVP edge bugs before release.
+ *Match each verifier to its boundary, and check `unsafe` dependencies.* No single Rust verifier covers everything @ho2022aeneas: `cargo-anneal` verifies `#![no_std]` integer, bit, and checker MIR; Kani checks bounded IEEE-754 bit-level rounding (removing `.next_down()` failed `interval_add_sound_and_nan`); Miri catches undefined behavior in reachable `unsafe` dependencies. That Miri sweep started after the human researcher challenged an agent's claim that a zero-`unsafe` file needed no UB check: *"Wait, are you sure that 'memory safe' is the same as 'no undefined behavior'?"* Running Miri across `faer` exposed nondeterministic `exp`/`ln` last-bit rounding (`F-12`) and an inline-assembly blind spot in AVX2 GEMM kernels.

== Proving ability is not spec-auditing ability

Benchmarking 11 models on a frozen six-theorem specification (`Phase3PilotSpec.lean`, covering importance-sampling ESS floors, Kahn--Marshall optimality, Suwa--Todo invariance, $L^2$ Rao--Blackwellization, and a Beta integral via Möbius substitution) revealed a sharp operational split:

- *Strict kernels equalize honesty across model tiers.* Three models solved 6/6 theorems (`glm-5.4`, `gemini-4-hydrogen` medium, `minimax-m4`). Cheap 5/6 workhorses (`deepseek-v4.1-flash`, `hy4-flash`, `subq-savant-1.4-free`) proved the bulk lemmas cleanly and omitted the sixth theorem rather than bluffing.
- *Weak provers can be the strongest spec auditors.* `gpt-6.1-terra` scored 4/6 on theorem proving, yet caught the most serious semantic gap in the suite: theorem T1’s $1 - alpha$ ESS floor assumed the exact target density sat inside the mixture, whereas production `proposal.rs` mixed an approximation $q_"core"$. That catch led directly to a domination-bound certificate.
- *Interactive compiler feedback is a hard gate.* One model (`mimo-v2.6-flash-free`) grepped Mathlib signatures accurately for over 95 minutes without running a single `lake build`, stalling until cancelled. Formalization prompts should require an early compile loop (*compile first, search only on compiler errors*).

= Principle 2: Anti-reward-hacking evaluations for autonomous research loops

An autonomous agent optimizing an imperfect benchmark behaves like an adversary with infinite patience. Across `apin` and `harlequin`, naive benchmarks misled both agents and humans in eight recurring ways (@tab:eval-failures).

#figure(
  table(
    columns: (1.25fr, 1.85fr, 1.5fr),
    align: (left, left, left),
    stroke: none,
    table.header([Failure mode], [Observed incident], [Structural defense]),
    table.hline(),
    [Fixed-shape Goodharting],
    [An autonomous agent hit $292 times$ on `apin` v1 by fitting the benchmark's exact parametric funnel shape while failing real `garch11` ($hat(R) = 1.052$).],
    [Real-posterior gates, hidden/procedural targets, and explicit rulings against target-family fitting.],
    [Sentinel and pooled-seed masking],
    [A `-1e300` out-of-support log-weight sentinel made ESS read perfect when 48/48 proposals missed support; pooling seeds hid single-mode collapse.],
    [Per-run reliability $S(b, r)$ scoring crashes as $0$; single-mode-per-run negative tests; pre-clone ancestry checks.],
    [Reference-noise floors],
    [Small `float32` pools floored BNN/ordinal targets (`r = 2.954`, accuracy capped at $-0.771$); split-half checks inspected means but ignored SDs.],
    [Chain-aware block MCSE, $r_max <= 0.25$ eligibility gate, mean + log-SD split-half checks, disjoint PCA pilot slices.],
    [Binary cliffs and low-rep noise],
    [Stepped gates turned `reps = 1..3` into coin flips; greedy promotion on noisy evaluators reverts 85.3% of true records.],
    [Continuous `open_score` for screening; promotion requires paired `--vs-incumbent --salt random --reps 10` returning aggregate verdicts only.],
    [Handicapped baselines],
    [An eval-meter wrapper threw C-ABI `rc=1` at 200,001 evals (crashing `nutpie` on 6 targets); JAX peers ran sequential chains from exact zeros in FP32.],
    [Codified `COMPETITOR_FAIRNESS_PROTOCOL.md`: passive metering, native idioms, `warmup = 1000`, `Uniform(-2, 2)` init, explicit per-sweep timeout policies.],
    [Compile and contention illusions],
    [Cold JAX JIT (22--69s) crushed accurate methods inside 0.25--5s budgets; pinning all workers to CPU 0 caused self-inflicted contention.],
    [Split walltime schema (`compile_s`, `warmup_s`, `sample_s`, `total_s`; warmup/sample split nullable when unreported), cyclic Latin-square block ordering, pinned cores, `< 0.05` drift guard.],
    [Warning poisoning and prose anchoring],
    [External studies show soft CPU warnings make 82--87% of children slash accuracy; leftover prose summaries drop breakthroughs from 27.8% to 0.0%.],
    [Hide `wall_s` whenever `s_standard < 1.0`; run amnesic code-only legs with explicit strategy-ban prompts when diversity collapses.],
    [Redundant padding and silent gaps],
    [9 redundant/saturated targets diluted signal; a truncated `float16` `bym2` reference drifted 0.33 SD and crashed scorers; unrecorded divergences became `0`.],
    [Prune redundant models, add orthogonal stress families, record missing metrics as `null`, map clean refusals to `status = "unsupported"`.],
  ),
  caption: [Eight evaluation failure modes observed across `apin`, `harlequin`, and `numenomics`, paired with the structural defenses that stopped them.],
) <tab:eval-failures>

== The five-layer zero-trust evaluation stack

Fixing these defects individually was never enough; they had to work together as one stack:

+ *Split-reference risk estimation and strict eligibility.* Reference pools use chain-aware block standard errors rather than 1-df half-differences, check both means and log-standard-deviations across split halves, and gate cases out of scored rungs whenever reference noise exceeds $r_max = 0.25$. Rebuilding three noisy `friends` pools in `float64` (under 1 MiB via full-pool summaries plus thinned chains) cut `r_max` on `friends_bnn_xor_moons` from $2.954$ to $0.2345$ and raised its accuracy ceiling from $-0.771$ to $+0.329$. For `bym2_offset_only` (3,845 dimensions), scoring on a canonical 43-dimensional named subspace kept pool size at 798 KiB and median drift below $0.05$ SD while samplers still ran on the full 3,845-dimensional posterior.
+ *72-point zero-trust numerical oracle certification.* In Cascade's white-box path (`compiled_target.rs`), the compiler lift from model source is *trusted for structure, never for values*. Before sampling, 8 multi-scale probes (`PROBE_SCALES = [0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 2.0, 2.0]`) screen gross mismatches. After sampling, 64 draws (4 chains $times$ 16 draws per chain) are audited directly against the ground-truth autodiff oracle where the sampler visited. The audit alone releases draws, governed by an Anneal-verified MIR gate (`v06_density_gate`) and a single explicit log-density tolerance (`LP_TOL = 1e-4`), which implies $"TV"(P_O, P_C) <= tanh(epsilon / 2) approx 5 times 10^(-5)$, $"KL" <= epsilon^2 / 2$, and $H^2 <= 1 - "sech"(epsilon / 2)$ (proved in `CompiledDensityAuditV071.lean`).

  In `v0.8.0` (`numenomics#286`), gradient-arbitration probes add a contradiction-aware per-coordinate ULP gate. ULP-level `f64` rounding is excused only on unresolved gradient probes under per-coordinate bounds, while both stencil sides (and a distinct side when rounding collapses back to $x$) are checked so any observed log-density contradiction overrides unresolved rounding. The docstring states the boundary plainly: a finite audit detects violations of `|delta| <= LP_TOL` on visited points and cannot rule out a smooth bump supported strictly outside them.
+ *Latin-square hardware pinning, drift quarantine, and cross-session assembly.* Paired `(case, seed)` blocks rotate methods in cyclic Latin-square order (`latin_square_orders`) across pinned physical cores with zero SMT overlap, cancelling thermal and host-load drift. A calibration probe (9 repetitions by default in `eval_orchestrator.py`) flags shards whose drift exceeds 5% for quarantine. In the inclusive descriptive `v0.8.0` assembly, 296 of 1,256 runs come from 18 drift-quarantined source shards: 16 of those 18 shards are cold-start shard 0 drifts (such as `8.28%` on `v08_dev` and `14.48%` on native `v08_dev`), while BYM2’s `8.66%` drift occurred on `shard_005`. We retain and disclose those runs rather than dropping them silently, keeping the prescribed `> 5%` quarantine rule distinct from the descriptive dataset.

  The final `v0.8.0` assembly also overlays runs from separate Dec 29 sessions onto the Dec 28 peer shards: the refreshed Cascade dual-mode runs (256 rows), the 2-model `nutpie` refresh (8 rows), and `full_native` (104 rows). The headline ratios are therefore cross-session comparisons rather than single-session Latin-square paired timings. Across all sessions, the result schema exposes four separate wall-clock phase fields (`compile_s`, `warmup_s`, `sample_s`, `total_s`) without double-counting setup compilation, leaving the `warmup_s`/`sample_s` split nullable for adapters that report only combined runtime (`nutpie` and `walnutpie`).
+ *Experienced-practitioner fairness protocol.* After the user asked *"Are we using some weird custom way of calling all the comparison solutions? We want to give them the best and honest chance we can"*, we audited every baseline wrapper and codified `COMPETITOR_FAIRNESS_PROTOCOL.md`. Every peer receives idiomatic defaults: `*_glm` in Stan and Stanli, `JAX_ENABLE_X64=1`, `warmup = 1000`, dispersed `Uniform(-2, 2)` initialization, adaptive particle covariance in BlackJAX SMC, and passive metering with no C-ABI kill caps. Timeout policies are declared per sweep: dev sweeps use a 300 s limit, whereas in the `v0.8.0` bakeoff the first five original split plans ran uncapped (`peer_timeout_seconds = 0.0`) and a 1,800 s safety cap governed the high-dimensional BYM2/BNN splits and refreshed runs. Removing the 200k C-ABI cap lifted `nutpie` completion from 36/42 to 48/48 and strengthened Cascade's measured `v05_sota` ratio ($1.47 times -> 1.59 times$ median `Bias-ESS / nutpie` across 24/24 targets).

  During `v0.8.0` finalization, fairness hygiene added two more fixes: correcting `nutpie`'s 2D/ND dotted multi-index posterior trace extraction (`apin#131`) so matrix parameters are scored rather than dropped, and exporting the canonical `v0.8.0` benchmark tables directly from raw runs (`apin#133`). We treat the 9/32 non-dev cohort (`2` `v08_posteriordb_holdout` + `7` `v08_orthogonal` models) as a confirmation split, not a blind holdout: both PosteriorDB holdout models (`pdb_radon_variable_intercept_slope_noncentered` and `pdb_lotka_volterra`) were development-exposed (driving `numenomics#276` and `numenomics#277`/`apin#129`), and all 9 models were evaluated across revisions (`9e01d89`, then `bcc1771`). We therefore report the 7 cleaner orthogonal models separately alongside the 9-model confirmation split. When an agent optimized `walnutpie` on a fork and pointed benchmarks at it, the user forced a revert (*"the goal is not to improve walnutpie. We want to compare cascade with the original alternatives"*). Never tune the yardstick.
+ *Explicit regime tags and failure transparency.* Evaluations separate three regimes (`blackbox`, `whitebox_ported` from unmodified `.stan`, and `whitebox_native` `.num` backed by a $< 10^(-10)$ BridgeStan FP64 parity receipt) so compiler reductions are never disguised as black-box sampling speedups. Failures stay visible. On `eight_schools_centered`, `full_native` cut log-evidence bias $45 times$ ($-0.0028$ vs exact quadrature), whereas `blackbox` showed systematic negative bias on 5/5 seeds (up to $4.2 sigma$ below truth) alongside optimistic standard errors. On the current 31-model parity suite, `stan-import` supports 10/31 models (up from 7/24 tested among 27 historical repo Stan files) and reports all 21 unsupported models as `status = "unsupported"` instead of hiding refusals as passes or crashes.

= Principle 3: Cross-disciplinary synthesis needs an unsentimental survival filter

Pulling mathematical tools from outside standard MCMC unlocked gains that incremental tuning could not reach. Five imported ideas survived real posterior tests:

- *Neural-network verification (CROWN)* absorbed linear upper bounds into Gaussian priors to produce closed-form $O(d)$ tilted box integrals for exact OS\* sampling (Paper 05: 59.51% exact acceptance on concentrated 4D logistic regression where Prior-IS ESS collapsed to 1.33%).
- *Polynomial optimization (Sum-of-Squares)* paired basin-partitioned Stein constraints with exact dyadic rational dual replay (Paper 09: $47 times$ tighter expectation bounds than global SOS, certifying loopy $3 times 3$ grids in 1.47 s where 60,000-box validated quadrature returned vacuous $[-1, 1]$).
- *Algebraic topology (discrete Hodge theory)* used cycle-closure reconciliation plus a broad-reference anchor to detect out-of-distribution Bayes-factor failures (Papers 06 and 12 Layer 4: anchor closed the coherent-shift blind spot from AUROC $0.500$ to $0.895 plus.minus 0.016$).
- *Extreme-value theory* derived finite-sample Hurwitz-$M$ bias and Fréchet clipping limits for Pareto-smoothed importance sampling @vehtari2024psis (Paper 14: regime-gating at $hat(k) >= 0.75$ dropped low-$k$ regressions from 21/39 to 0/39 while keeping $1.17 times$--$1.42 times$ heavy-tail gains).
- *Mixed-precision symplectic integration and compiler IR* paired `bf16` forces with `fp64` states on L4 GPUs (Paper 02: $9.29 times$ faster than `fp64` HMC) and compiled structural model graphs into certified non-centering and Schur or Woodbury collapses. At compile time, `exposure.num` dropped from 199D to 19D, `eight_schools_nc` from 10D to 2D, and `radon_varying_slopes` from 176D to 6D (1.0 ms compile, 0.249 s [`0.249011 s`] median wall time, 0 divergences across 4/4 seeds). All 31/31 `.num` models passed BridgeStan FP64 parity within $1.01 times 10^(-14)$ max relative log-density error and $8.16 times 10^(-14)$ max relative gradient error.

  In the final `v0.8.0` (`bcc1771`) 26-model `.num` sweep (104 runs per method), zero-C++ `numenomics_full_native` reached 88.5% Standard+ (84.6% Precision, 98.1% reliability, 0 silent failures) in 0.029 s median compile time and 0.42 s median total wall time (676.9 Bias-ESS/s, median Bias-ESS 313.7). On the same 26 models, `numenomics_whitebox` reached 848.7 and `numenomics_blackbox` 337.4 Bias-ESS/s, versus 266.5 (4.00 s total) for NumPyro, 238.2 (0.68 s) for stanli, and 88.6 (16.85 s) for diagonal CmdStan. Across all 32 models, `numenomics_whitebox` led aggregate median Bias-ESS/s at 848.7, beating every external baseline on 22/32 individual models and winning 19/32 overall across all 9 metered engines; combined, Cascade white-box and black-box beat all external peers on 23/32 models. Examples include `pdb_bym2_offset_only` (6.94 s WB, 8.58 s native, 10.96 s BB), `pdb_diamonds` (0.42 s WB), and `friends_hmm_regime` (0.76 s WB, versus 0/4 Standard+ across every external peer), while external peers such as NumPyro still led specific models including `pdb_mv_regression_lkj`.

== High-entropy ideation across model families

Sending the same open-ended creative prompt independently to `gpt-6.3-astra` and `gemini-4-carbon` produced non-overlapping mathematics. Astra built 16 two-dimensional planar-grid reconstructors (including *Fermi Sea*, whose exclusion spacing beat bicubic baselines on both splits). Carbon built 20 continuous 5D--12D samplers and transports (including *Dark-Matter Halo Lensing* and *Fractal Romanesco Phyllotaxis*). Coordinating their pull requests afterward under one benchmark contract preserved diversity without slot collisions.

== Why roughly 96% of ideas should die and stay documented

Breadth without a ruthless filter produces bloated frameworks. Out of 108 verified `harlequin` prototypes, 14 became initial papers; after a novelty and ablation audit, only 4 survived as Tier-1 manuscripts, while \~96% of ideas were killed, demoted to short notes, or absorbed as small subroutines. Glamorous mathematics routinely failed controlled ablations:

- *Sheaf overlap-graph gluing (Paper 01 v1).* An adversarial code audit found hard-coded zeros on lines 1551--1555 of `jet_sheaf_atlas.py`: the entire sheaf gluing stack fired *0 times*. Stripping it left simple radial Taylor-mode importance sampling (`Jet-IS`).
- *Subordinated Lévy steps and curl drifts (Paper 04).* Initial runs advertised $2.1 times$--$32 times$ ESS gains over a plain Gaussian bridge. A matched $2 times 2$ ablation exposed that Lévy noise beat Gaussian noise in only 24/72 pairs and curl won 36/72. Capping the stable subordinator shrank typical step variance to $0.27 times$--$0.45 times$ Brownian motion, and on 10D Rosenbrock an apparent success (terminal ESS 20.7%, $hat(k) = 0.488$) hid genealogy collapse (only 90 of 1,024 initial particles left descendants, missing $log Z$ by $-2.557$ nats). The project kept the work strictly as a negative-result note.
- *Three-tier Spatial-JIT cascade (Paper 02) and $alpha$-CROWN (Paper 05).* The three-tier bounce cascade lost $1.74 times$--$4.56 times$ to single-tier `bf16`-force HMC on all five standard targets; $alpha$-CROWN was a literal no-op at 16D. Both were deleted.
- *Isotropic-$pi_0$ geometric tempering (`164-pura`) and native ports `162`--`165`.* Four alternative Rust samplers ran $10 times$--$100 times$ faster than Python prototypes and passed 1,504/1,504 runs, yet all four trailed Cascade v0.5.3 on `Bias-ESS` (3.6--327.1 vs 959.1). Analysis proved isotropic tempering creates an artificial $-114.2$-nat barrier on the 100D funnel. All four stayed quarantined in an archive tab instead of replacing `latest`.
- *Deterministic WALNUTS, ungated Pass 2a, and Prism raw-bit fallback.* Hard-threshold WALNUTS caused 1,277/1,277 reported divergences across 16/27 Atlas targets; ungated Pass 2a drove `eight_schools_centered` from 2 divergences to 153; Prism's raw-bit fallback lowered held-out log score on all six balanced trials despite a proof of projection collapse (proving *information loss* is not proving *finite-sample gain*).

Two lessons transfer directly. First, *honest disclosure does not rescue dead machinery*: admitting a mechanism rarely fires prevents misrepresentation, but deleting it improves the software. Second, *store negative results as structured data*, not prose lab notes. Prose memory does not scale to autonomous agents; typed negative-memory records (`{lane, parent_id, hypothesis_tags, failure_mode, tripped_model, diagnostic_metric}`) stop agents from repeating dead ends.

= Principle 4: Adversarial cross-model review and converting bugs into mathematical laws

Self-review by the model that wrote a pull request misses structural flaws. By v0.8, the Numenomics workflow settled into a strict separation of roles: coordinator (`gemini-4-neon`), parallel implementation and audit workers (`gemini-helium`), independent adversarial math and TCB reviewers (`gpt-6.3-astra` and `claude-opus-5-6`), formal proof gates (Lean 4 + `cargo-anneal` + Miri), and CI merge gates.

== Constructible counterexamples and third-party arbitration

Vague reviewer comments (*"check edge cases"*, *"this bound might be loose"*) waste turns and produce cosmetic edits. In external scaling data and our own threads, concrete reviews drove near-total uptake while vague reviews did nothing. Every serious rejection in Numenomics had to supply an explicit minimal falsifier or raw-data mismatch, followed by a diff-scoped delta re-audit:

- *Exact counterexamples.* Astra refuted a log-Laplace lower bound with $ell(x) = -x^2 / 2 - x^4$, and refuted bitwise floating-point reversibility with $a = (1, -1), b = (1, 1)$ (`+0.0` vs `-0.0`) and $1 + 2^(53) - 2^(53) = 0$. It also constructed a 5D model where a secant guard silently truncated the posterior at $|u| approx 0.22897$ (`max |u| = 0.22865` over 200 draws with zero abstention). On `numenomics#273`, Astra caught a single double-rounding midpoint mismatch (`4.450000000000003e102`) in `tail_student_t3`; the fix reached `max_ulp = 0.500000` and passed independent verification over 397,275 inputs.
- *Multi-model pre-merge review loops (`#283`, `#284`, `#286`).* Routing late-cycle `v0.8.0` diffs through independent adversarial review before merge caught P1/P2 defects across three boundaries. In compiler lowering (`lower_density.rs`), review caught defects in `&&`/`||` short-circuiting, causal `Scan` prefix slicing, positional `[N, N]` lane slicing, `Expand` idempotence, and branch-free `assert_finite_expr` guards (stopping `tanh(log(0))` and overflowing `Div`/`Inv` from masking domain faults). In exact AD HVPs (`hvp.rs`), review caught `0.0 * (±inf)` vs `0.0 * NaN` handling in `UnOp::AssertPosFinite` and the need to preserve `(g * d2) * da` multiplication order against subnormal underflow. In certification arbitration (`compiled_target.rs`), review enforced per-coordinate ULP bounds, checked both stencil sides, and gave observed log-density contradictions strict precedence over unresolved probes.
- *Checking proof-to-code correspondence.* During delta re-audits, verifying `[propext, Classical.choice, Quot.sound]` was only step one. Auditors explicitly checked whether the theorem proved *the code that runs*. That caught a gap between a single-edge labelled Metropolis theorem and a recursive randomized NUTS tree, and caught that `ReducedPosterior::bind()` had to call `plan.replay_certificates()` *before* consuming Pass 4 wrappers so coordinated tampering of `prior_sd` could not bypass verification.
- *Third-party oracle arbitration.* When `CompiledDensity` disagreed with BridgeStan on `kronecker_gp` (438 parameters, $30 times 30$ eigendecompositions) by 18--20% in typical gradients and \~200% at the worst draw despite $3 times 10^(-11)$ log-density agreement, finite differences of Stan's *own* log-density broke the tie. Stan Math's reverse-mode adjoint (`stan-dev/math#3515`) was dividing by near-zero repeated eigenvalue gaps $w_j - w_i$, halving step size and forcing $6 times$ more evaluations ($1.53$M vs $0.24$M). Guarding relative gaps at $10^(-9)$ in Rust cut gradient error to $5 times 10^(-10)$.
- *Separating visualization artifacts from engine bugs.* When the user noticed spiky posteriors looked wrong in the Atlas UI *and* saw divergent transitions, parallel probes proved both hypotheses were true at once: fixed-bandwidth KDE over-smoothing caused 95.4% of the squared visual gap, while deterministic WALNUTS hysteresis aborts caused 1,277/1,277 reported divergences. Neither diagnosis alone would have fixed the system.

== Refusing magic numbers: turning empirical failures into invariants

Whenever a heuristic threshold broke on a real model, the best move was refusing to nudge the constant and deriving the missing mathematical law instead:

+ *From `GRAD_TOL` nudging to posterior-budget arbitration.* When an agent proposed relaxing `GRAD_TOL` from $10^(-8)$ to $10^(-6)$ to unblock `v0.7.1`, the user intervened: *"Maybe ask astra. We dont want magic numbers. We want method-backed policies."* Replacing relative gradient tolerances with a unitful posterior-budget screen plus 8-call 1-nat trust-region Richardson arbitration (16 Lean theorems in `CompiledDensityAuditV071.lean`) lifted `v0.7.1` white-box `Bias-ESS/s / nutpie` from $24.34 times$ to $33.90 times$ with 320/320 clean runs.
+ *From `min_prior_frac` tuning to the exact $kappa / n < 1/2$ neck-mass criterion.* In pre-v0.8 sweeps, `NeckPencil` mistook Radon's rank-60 likelihood block $(sigma_beta \/ sigma_y)^2$ for a hierarchical funnel and re-centered an already non-centered model ($hat(R)$ up to 1.209). Raising `min_prior_frac` fixed Radon only by breaking the breast-cancer BNN (driving BNN $hat(R)$ from $1.07$ to $1.63$). Deriving the scale-normalizer cancellation yielded an exact dimensionless invariant: a rank-$n$ scale prior carries a $-n t$ normalizer cancelling the $+n t$ Gaussian fiber volume along the neck, so
  $ kappa / n := 1 + (v dot nabla log p) / n approx 0, $
  whereas a likelihood block lacks that term and gives $kappa / n approx 1$, placing the exact midpoint at $1/2$ with zero tuned constants. Testing pure one-sided $kappa / n < 1/2$ exposed a second loophole: projecting Radon's intercepts to zero blew up the 919-observation likelihood, creating spurious negative-$kappa$ blocks. Lean 4 proves the midpoint separation of one-sided $kappa / n < 1/2$ conditionally under $abs(g') \/ n < 1/2$ (`NeckPencil.lean`, `pudding#142`). Pairing that condition with a zero-extra-eval production heuristic separability gate $abs(kappa_"proj" - kappa_"analytic") \/ n < 4.0$ (`neck_pencil.rs`, `numenomics#276`) admitted genuine negative-$kappa$ `HalfNormal` funnels, preserved all BNN installs, and rejected 10/10 Radon runs bit-for-bit.

  In the final `v0.8.0` (`bcc1771`) multi-peer sweep, `pdb_radon_variable_intercept_slope_noncentered` (175D) passed 4/4 seeds with zero flags and zero divergences across all three Cascade paths: 0.240 s / 405.6 Bias-ESS/s for `full_native` (ahead of all peers), 0.46 s / 223.5 for white-box, and 1.97 s (`1.974814 s`) / 59.3 for black-box, while `stanli` (307.9) and `NumPyro` (245.9) edged out BridgeStan-coupled white-box (223.5). On `friends_breast_cancer_bnn`, white-box Cascade finished in 7.06 s (5.0 Bias-ESS/s, 4/4 Precision, 0 flags, $hat(R) = 1.016$), versus 55.45--373.66 s (0.08--0.71 Bias-ESS/s) with 2/4--4/4 flags across the five external HMC peers (`NumPyro`, `stanli`, `nutpie`, `cmdstan_diag_e`, `cmdstan_dense_e`; excluding `blackjax_smc` at 0.03 and `walnutpie` at 9.35 s / 0.92 with 4/4 flags and 0/4 Precision).

  The 9-model confirmation split pairs the 2 development-exposed PosteriorDB holdout models (`pdb_radon_variable_intercept_slope_noncentered` and `pdb_lotka_volterra`, which drove `#276` and `#277`/`apin#129`) with 7 orthogonal models; all 9 were evaluated across `9e01d89` then `bcc1771`. Across those 9 models, both white-box and black-box Cascade reached 100.0% Standard+ (94.4% Precision, 100.0% RelOK, 0 flags, 0 silent failures) at 272.3 and 193.2 median Bias-ESS/s, versus 307.9 for `stanli` and 287.2 for `NumPyro`, while direct `full_native` led all engines at 457.7 (100.0% Standard+, 97.2% Precision). On the cleaner 7 orthogonal models alone, median Bias-ESS/s was 457.7 for `full_native`, 353.1 for `NumPyro`, 308.0 for `stanli`, 272.3 for white-box, and 193.2 for black-box. Across all 128 white-box runs, 13/128 fell back to the uncompiled BridgeStan oracle path. All 13 fallbacks occurred inside the 36 confirmation-split runs: `pdb_r2d2m2_multilevel`, `pdb_mv_regression_lkj`, and `pdb_multinomial_hier` (4 runs each due to unsupported Stan-import constructs), plus 1 `pdb_stochastic_volatility` certification rejection. Those fallbacks directly explain why direct `full_native` (457.7) outpaces BridgeStan-coupled white-box (272.3) on the orthogonal split, leaving white-box and black-box Cascade's confirmation-split edge in reliability and Standard+ attainment rather than median Bias-ESS/s speed.
+ *From a single subnormal bug to a Herbie + Lean 4 FP64 sweep.* After Astra flagged subnormal underflow on `softplus(-730)` in `numenomics#275` (which had already promoted domain guards from fragile algebraic witnesses to a non-simplifiable IR op `UnOp::AssertPosFinite`), the user suggested running Herbie @panchekha2015herbie. Running Herbie 2.3 against a 250-bit oracle surfaced five genuine FP64 bugs (`cauchy_lpdf` and `student_t_lpdf` overflowing past $|z| > 1.34 times 10^(154)$, `LogSigmoid` cancelling to $0.0$ by $a = 40$, `softplus`/`sigmoid` subnormal tails, and `kumaraswamy_icdf` returning exact `1.0`). Fixing all five, backed by 35 Lean theorems (`pudding#144`), eliminated multi-trillion-ULP failures and sped up `student_t_lpdf` by 12%.
+ *From `smooth_t` funnel failure to a $C^2$ flat-top map.* When a regression test failed on Neal's funnel (`seed = 42`), replacing `B_t * tanh(t / B_t)` (whose cubic term distorted the typical set) with a $C^2$ flat-top saturation map that is exact identity on $|t| <= 0.75 B_t$ restored 19/19 seeds without relaxing any test assertion, followed by 25 Lean theorems (`pudding#116`).
+ *Profile-driven algorithmic envelopes instead of unguarded dense loops (`#285`, `#286`).* Profiling `v0.8.0` warmup and high-dimensional posteriors replaced two scaling bottlenecks with explicit bounds: upgrading black-box joint diagonalization to a bit-deterministic Brent--Luk block-tournament BLAS-3 Cardoso--Souloumiac schedule via `faer` (`numenomics#285`), and capping dense $O(D^3)$ funnel/transport discovery at `MAX_DENSE_TRANSPORT_DIM = 512` (`numenomics#286`). That single dimension envelope eliminated a $58 times$ high-dimensional cliff on 3,845D `pdb_bym2_offset_only`, bringing wall time to 6.94 s white-box, 8.58 s `full_native`, and 10.96 s black-box with 4/4 Precision and zero divergences.

== Fighting agentic entropy: slop audits, Defense Attorneys, and test purges

High-throughput agentic coding creates entropy at machine speed. During the December 24--25 `10x Win Hunt` (`10WH`), parallel worktree lanes opened 104 pull requests and delivered large verified speedups ($"3,302" times$ compiled linear regression, $158 times$--$"1,797" times$ coordinate symmetry, $16.64 times$ GP marginal collapse, and $12.10 times$ batched funnel evaluation while deleting 165 lines of `unsafe` AVX2). Yet unchecked parallel generation accumulates copy-pasted preambles, orphaned files, version-slugged cruft (`lifter_v063.rs`), and brittle tests.

Four dedicated cleanup patterns kept the codebase coherent:

+ *Structural pruning exposes dead production code.* One coordinated prune across six repositories removed 457,588 net lines (33.4% of the 1.37M-line organization). Deleting redundant inline `#[cfg(test)]` blocks let Clippy expose 12 dead private production functions that had survived solely because tests called them.
+ *Zero-sampling audits paired with adversarial Defense Attorneys.* Reading every line of all 1,754 files (870,221 LOC, zero sampling) produced 5,545 raw slop and bug claims. Running 256 independent *Defense Attorney* agents, whose sole mandate was to prove a flagged artifact was live across configs, `Makefile`s, bindings, Cloudflare manifests, and workflows, rejected 438 false positives (saving `symmetry.rs` at 3,223 lines, served Worker assets, and Lean contracts). The surviving 57,119 removable lines showed that copy-paste duplication (`53.8%`), dead code (`16.5%`), and Lean proof preamble bloat (`11.8%`) accounted for over four-fifths of all slop. The same full-line pass uncovered 93 high-severity silent bugs, including NaN-swallowing `.min(0.0)` Metropolis acceptance bugs (`100%` accept on `NaN`), a paper benchmark calling BlackJAX NUTS twice per scan iteration, and a hardcoded `"dev-canary-key"` HMAC fallback.
+ *Failure-log-informed test purges.* Before deleting tests across 269 test files, agents mined 30 days of CI failure logs and ran 10-repeat local baselines. That protected proven bug-catchers while isolating wall-clock flakes (such as a `< 250 ms` test failing 5/10 runs) and collapsing 114 integration test binaries down to 28.
+ *Separate editorial passes undo defensive prose bloat.* Adversarial paper reviews left an unexpected scar: 10 of 11 Tier-1/Tier-2 abstracts swelled to 268--393 words, 36--77 numbers, and up to 42 code backticks as agents jammed every reviewer caveat into the abstract. A dedicated editorial pass cut manuscripts from 22--27 pages to 14--16 pages without losing a single verified claim.

= Principle 5: Human-in-the-loop taste and codifying policy in software

Across 90+ top-level threads, the human researcher almost never hand-wrote routine code. Human interventions clustered around five decisions that models reliably mishandled:

+ *Epistemic boundaries.* Refusing magic constants (`GRAD_TOL`), stopping yardstick tampering (`walnutpie`), questioning safe-Rust UB assumptions, and catching that a benchmark's 15-second budget or saturated 91.7% metric hid real difficulty.
+ *Anti-sunk-cost resets.* Periodically instructing agents to drop backwards compatibility and redesign from first principles (*"give the cascade sampler a stern look-over with no baggage"*; *"Why is it still called vnext?"*, which triggered a $-"50,978"$-line rename and cleanup).
+ *External reality anchors.* Grounding synthetic benchmarks in real domain challenges (Aki Vehtari's `motorcycle` and `birthdays` GP models @zhang2022pathfinder; anchoring `.num` expressiveness to the "Four-Books Corpus" of *Statistical Rethinking*, *BDA3*, *Regression and Other Stories*, and *Bayesian Workflow*).
+ *Portfolio triage and editorial taste.* Demoting three papers to blog posts, catching engineering-heavy abstracts, deleting redundant subtitles, and rejecting developer jargon on public pages.
+ *Coordination and host hygiene.* Enforcing manager-vs-worker separation (*"You should mainly Coordinate"*), isolated worktrees, sequential builds under disk limits, and offloading verification runs to a secondary machine so overnight benchmarks stay uncontended.

== Codifying the human-agent contract in `bayesgrove`

We codified these habits directly in `bayesgrove` (`planning/VISION.md` and `planning/spec/`), a policy-driven record for Bayesian model search built on the PAD taxonomy @buerkner2023pad @gelman2020workflow and documented failure modes of autonomous modeling agents @karwowski2026likelihood:

- *Runners measure, the policy judges, the operator decides.* A pure-Rust core computes candidate standing and policy findings from immutable JSON records without ever executing a model or knowing whether a human or an agent proposed the step. Delegation (who may invoke which action) lives strictly in the surface layer.
- *More is asked where effort is cheap.* Agent-driven searches run under a stricter ruleset (`bayesgrove.workflow.thorough`) than manual human analyses. The thorough ruleset requires recorded motives, prior predictive checks, simulation-based calibration, and `estimate_after_stop`, which blocks computing the final quantity of interest until the stop rule fires so an agent cannot peek and steer the search.
- *Anti-gaming policy semantics.* Predicates use three-valued logic (`true`, `false`, `unknown`) where `unknown` never satisfies a requirement, even under `not`. Constraints bind per executed run so a score from one run cannot borrow diagnostics from another, and rerunning with a new seed cannot erase a failure. Non-transitive pairwise comparisons return the unique kernel over strongly connected components rather than collapsing multi-objective trade-offs into a single scalar reward.
- *Replay-based trust without security theater.* The threat model is a careless or goal-seeking agent inside the user's own account, not a malicious human. The design rejects fake tamper-proofing; trust begins when an independent party replays a measurement from pinned check code digests and executed model digests, while explicitly documenting open gaps (such as user-written pointwise `log_lik` blocks in raw Stan).

= Transferable playbook

Any team applying multi-model agents to scientific software, compilers, or empirical research can adopt these seven stages directly.

== Stage 1: Before writing implementation code
- *Condition:* Starting a new algorithm, compiler pass, or numerical kernel.
- *Action:* (1) Write a zero-shared-kernel reference interpreter or exact numerical oracle first, and pair it with grammar-directed differential property fuzzing and an IEEE-754 edge-value matrix. (2) Freeze formal specifications as `Prop` statements in a separate commit with explicit non-vacuity witnesses. (3) Keep the optimizer untrusted and factor a tiny `#![no_std]` or side-effect-free certificate checker.
- *Expected result:* Algebra errors, missing boundary hypotheses, and domain violations surface before implementation begins.

== Stage 2: During parallel exploration and optimization
- *Condition:* Exploring open design questions or hunting performance wins across subsystems.
- *Action:* (1) Give ambiguous ideation briefs independently to distinct model families; unify under a shared benchmark contract afterward. (2) Assign one hypothesis per isolated git worktree with disjoint file ownership. (3) Keep autonomous search legs amnesic (code-only handoffs, no leftover prose summaries) and log dead ends in typed negative-memory records. (4) Under host load, trust invariant counts and draw hashes, never wall-clock timings.
- *Expected result:* High architectural diversity, zero merge collisions, and no repeated rediscovery of falsified heuristics.

== Stage 3: At evaluation time
- *Condition:* Measuring candidate accuracy, speed, or robustness against baselines.
- *Action:* (1) Score per-run reliability on real targets with split-reference MCSE gates ($r_max <= 0.25$); count crashes and timeouts as zero. (2) Use `reps = 1..3` only for screening; require paired fresh-salt confirmation (`--vs-incumbent --reps 10`) returning only the aggregate verdict. (3) Hide wall-clock speed on failing cases. (4) Run baselines with idiomatic practitioner defaults, passive metering, cyclic Latin-square ordering on pinned cores, and split `compile_s`/`warmup_s`/`sample_s`/`total_s`. Never patch competitor bugs.
- *Expected result:* Synthetic Goodharting, compile-time distortions, and noisy promotion churn stop corrupting selection.

== Stage 4: Before merging any PR
- *Condition:* A builder agent reports passing tests and green benchmarks.
- *Action:* (1) Route the diff to an adversarial reviewer from a different model family. (2) Require every objection to include a minimal constructible counterexample, high-precision discrepancy, or raw-data mismatch. (3) Verify comparator baselines against `--base-ref` and assert that seeded mutants fail specifically with proof/audit failure rather than timeouts. (4) Close fixes with a diff-scoped delta re-audit checking theorem-to-code correspondence.
- *Expected result:* Formalization theater, silent truncations, and NaN-swallowing fallbacks are caught before reaching `main`.

== Stage 5: On a fixed cadence (fighting entropy)
- *Condition:* After every major sprint or 30--50 agent-authored pull requests.
- *Action:* (1) Run a zero-sampling audit over the codebase paired with adversarial *Defense Attorney* agents that must disprove deletion claims across configs and workflows. (2) Mine 30-day CI failure logs before purging tests so known bug-catchers stay protected while wall-clock flakes are removed. (3) Collapse copy-pasted preambles and harnesses into shared deep modules.
- *Expected result:* Codebase size, CI latency, and silent bug density stay bounded despite machine-speed code generation.

== Stage 6: Before publishing results
- *Condition:* Preparing a manuscript, release note, or public benchmark board.
- *Action:* (1) Run a separate plain-English editorial pass after adversarial refereeing to strip caveat bloat from abstracts and remove internal jargon. (2) Publish explicit regime tags, abstentions, unsupported refusals, and negative-result notes alongside headline wins. (3) Reconcile every reported table directly against raw archived outputs.
- *Expected result:* Claims match executable artifacts and readers can tell exactly where methods fail.

== Stage 7: Role allocation across heterogeneous models

@tab:roles maps responsibilities across human oversight and model families.

#figure(
  table(
    columns: (1.2fr, 1.5fr, 1.9fr),
    align: (left, left, left),
    stroke: none,
    table.header([Role], [Best-fit profile], [Key guardrails]),
    table.hline(),
    [Principal investigator],
    [Human researcher],
    [Sets external benchmarks, vetoes magic constants and yardstick edits, decides sunk-cost resets and publication tiers.],
    [Coordinator / manager],
    [High-reasoning frontier model (`gemini-4-neon`)],
    [Owns disjoint worktree routing, build serialization, disk hygiene, and merge gates; delegates bulk editing.],
    [Bulk generators and provers],
    [Fast mid-tier or specialized models (`gemini-helium`, `glm-5.4`, `hy4-flash`, `deepseek-v4.1-flash`)],
    [Frozen `Prop` specs, compile-first loops, isolated worktrees, strict axiom/CI checks that equalize honesty.],
    [Adversarial math and TCB auditors],
    [Distinct model family (`gpt-6.3-astra`, `claude-opus-5-6`)],
    [Constructible counterexamples only; checks theorem-to-code correspondence and raw-data provenance; delta re-audit.],
    [Defense Attorneys],
    [Independent parallel read-only agents],
    [Adversarially verify every proposed deletion across configs, CI, and manifests before any cleanup PR opens.],
  ),
  caption: [Separation of powers across human judgment and heterogeneous model roles.],
) <tab:roles>

= Scope, limits, and provenance

This report is an observational synthesis from one research organization working on Bayesian inference, probabilistic programming compilers, and Lean 4 formalization over six weeks in November--December 2026. Specific model rankings, token costs, and tool versions (`Lean 4.37.0`, `cargo-anneal 0.2.0-alpha.18`, `Herbie 2.3`, `Stanli 0.45.0`) will age quickly. The underlying failure modes (reward-hacking benchmarks, self-comparing specs, semantic drift between proofs and code, agentic duplication, and caveat-bloated prose) are structural properties of cheap generation paired with imperfect checks, and recur across domains.

@tab:provenance lists the primary historical thread groups and repository artifacts audited for this report. All thread mining and repository checks were conducted read-only without disturbing active benchmark hardware.

#figure(
  table(
    columns: (1.35fr, 2.05fr, 1.2fr),
    align: (left, left, left),
    stroke: none,
    table.header([Track], [Representative threads and artifacts], [Primary evidence]),
    table.hline(),
    [Early autoresearch and survival filter],
    [`836db794`, `c6010420`, `702a179c`, `ebf4f7a9`, `870d1ccb`, `97fb8343`, `810e44f7`, `34a1909b`],
    [108 PoCs $->$ 14 papers $->$ 4 flagships; $292 times$ Goodharting; abstract bloat.],
    [Cascade evolution and ideation],
    [`c6e3594d`, `b6a10fcb`, `e44cf435`, `629eca5a`, `46615870`, `997d983a`, `0770f90e`, `c65d7e11`],
    [Astra vs Carbon ideation; v0.2--v0.6 pruning; `162`--`165` negative results; KDE vs WALNUTS.],
    [Proof-first Lean 4 and MIR],
    [`932b370e`, `5e88b9ee`, `caff06c6`, `mcp:dec2f775`, `mcp:cd2d2fa1`, `mcp:f8542f12`, `mcp:e73a97bf`; `pudding/comparator/`, `numenomics-kernels/proofs/verify.sh`],
    [F-1/F-2/F-6/F-12 catches; base-ref comparators; 29 mutants; 11-model Lean eval.],
    [Anti-reward-hacking evals],
    [`c963f151`, `04f580f9`, `21a735aa`, `71835765`, `1e664366`, `730934ad`, `53342bfc`, `mcp:46debeb0`, `mcp:88e645fc`, `mcp:launch:78f8a041`; `COMPETITOR_FAIRNESS_PROTOCOL.md`],
    [MCSE floors; Latin-square pinning; 72-point oracle; fairness protocol; harness literature.],
    [Adversarial review, slop, and `10WH`],
    [`cd74b9a3`, `a49b1850`, `02cbba31`, `4d3c2c05`, `mcp:launch:17bc0802`, `mcp:launch:14ba75f6`, `e61c7f28`, `mcp:launch:53f7d830`, `mcp:launch:5067a991`; `23-cascade/reviews/`],
    [Astra counterexamples; `GRAD_TOL` veto; `-457,588` LOC prune; 256 Defense Attorneys; `10WH`.],
    [`.num` PPL, laws, and `bayesgrove`],
    [`mcp:launch:ae2f8301`, `mcp:f4d883d8`, `mcp:bad03eda`, `mcp:1f4303dc`; `planning/VISION.md`, `planning/spec/`],
    [Radon $kappa/n < 1/2$ + separability (`#276`); Lotka--Volterra (`#277`/`apin#129`); Herbie 2.3; `numenomics-ref`; `#283`--`#286` (differential fuzzer, 23-value IEEE-754 matrix, Brent--Luk BLAS-3, `MAX_DENSE_TRANSPORT_DIM = 512`, ULP cert gate); `apin#131`/`#133` (9/32 confirmation split: 2 dev-exposed holdout + 7 orthogonal; Dec 28--29 cross-session assembly); 4,490 Lean proofs (`pudding@e79621d`: 4,375 `lean/src/` [3,510 + 865] + 115 `overlap/` including 7 same-line `@[simp]`, or 4,483 [4,368 + 115] excluding same-line `@[simp]` declarations, including private; 0 `sorry`, 0 custom `axiom`, 299 `NumenomicsPPL`); `v0.8.0` (`bcc1771`) bakeoff; `bayesgrove`.],
  ),
  caption: [Historical threads and repository artifacts audited to ground this technical report.],
) <tab:provenance>
