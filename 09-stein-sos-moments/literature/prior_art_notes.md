# Prior Art & Empirical Baselines Notes (Paper 09: Stein-Constrained Lasserre Moment-SOS)

This note synthesizes the prior art and empirical baselines in [`prior_art_baselines.bib`](prior_art_baselines.bib) relative to Paper 09 ([`main.typ`](../manuscript/main.typ)) and its existing bibliography ([`references.bib`](../manuscript/references.bib)).

## 1. Stein Variational Methods, KSD Diagnostics & Control Functionals

- **SVGD & Stein Variational Newton** (`liu2016stein`, `detommaso2018stein`): Deterministic interacting-particle methods that transport particles along Stein-operator gradients. Like MCMC, they approximate expectations via finite particle clouds without deterministic upper/lower enclosures and can suffer mode collapse when barriers are steep.
- **Kernelized Stein Discrepancy (KSD) & Stein Points** (`liu2016kernelized`, `gorham2017measuring`, `chen2018stein`): Use Stein operators to score or greedily select sample sets against an unnormalized target. Crucially, `gorham2017measuring` showed KSD with fast-decaying kernels can fail to detect missing modes on separated multimodal targets (the "blindness to isolated modes" phenomenon), and KSD provides no finite-sample interval bound on $\mathbb{E}_p[f]$.
- **Control Functionals** (`oates2017control`): Apply Stein-operator zero-mean functions $\mathcal{T}g$ as variance-reducing control variates for Monte Carlo integration. Paper 09 uses the exact same integration-by-parts mechanism ($\mathcal{T}_i(x^\beta)$ vanishing on $\partial [-1,1]^d$) as *linear moment constraints* inside a Lasserre SDP rather than as Monte Carlo regression variates, yielding deterministic intervals instead of asymptotic variance reduction.

**Gap vs. Paper 09:** Existing computational-statistics Stein methods are sample-based (or particle-based) and yield point estimates or asymptotic diagnostics; none combine boundary-vanishing Stein identities with Lasserre-Putinar SOS certificates to produce a posteriori verified deterministic enclosures.

## 2. Moment-SOS Bootstrap in Statistical Physics & Quantum Mechanics

- **Quantum & Matrix Bootstrap** (`han2020bootstrapping`, `kazakov2022analytic`, `berenstein2023semidefinite`): Combine Schwinger-Dyson / loop equations (integration by parts / commutator identities) with Hankel/moment-matrix positivity in an SDP hierarchy to bound ground-state energies and expectation values.
- **Lattice Field Theory & Nonequilibrium Stochastic Bootstrap** (`lawrence2021bootstrapping`, `cho2022bootstrapping`, `cho2025bootstrapping`): `lawrence2021bootstrapping` and `cho2022bootstrapping` apply SDP moment-positivity hierarchies to lattice spin/field models directly in the infinite-volume limit; `cho2025bootstrapping` extends positivity-based LP/SDP bootstrap hierarchies to nonequilibrium stochastic processes via master equations (Fokker-Planck / Chapman-Kolmogorov analogs).

**Gap vs. Paper 09:** Physics bootstrap papers solve floating-point SDPs without rational dual-residual certification (`jansson2008rigorous`, `roux2018validating` in `references.bib`), do not treat non-polynomial Bayesian log-densities via certified total-variation surrogate transfer or thermodynamic integration for $\log Z$, and do not use Charnes-Cooper fractional SDP or rational compactification for heavy-tailed posteriors. (Note: `han2020bootstrapping`, `lawrence2021bootstrapping`, `berenstein2023semidefinite`, `cho2022bootstrapping`, and `cho2025bootstrapping` are not yet in `references.bib` and are strong candidates for the related-work paragraph.)

## 3. Deterministic Certified Quadrature & Interval Integration

- **Self-Validating & Ball-Arithmetic Quadrature** (`corliss1987adaptive`, `petras2002self`, `makino2003taylor`, `tucker2011validated`, `johansson2018numerical`): Adaptive interval, Taylor-model, and arbitrary-precision ball-arithmetic (Arb) quadrature provide rigorous enclosures on compact boxes.
- **Crossover with Paper 09 (Experiment 4):** Because box subdivision scales as $O(h^{-d})$, validated quadrature is tighter than Stein-SOS for $d \le 2$, whereas on the $d = 9$ ($3 \times 3$ lattice) target, adaptive Taylor quadrature hits its 60,000-box budget and returns the vacuous $[-1, 1]$ enclosure while chordal-sparse Stein-SOS certifies width $0.2282$ in $1.47\,\text{s}$.

## 4. MCMC, SMC & Thermodynamic Integration Baselines

- **MCMC Convergence Failures** (`vehtari2021rank`, plus `hoffman2014no` in `references.bib`): Even improved $\widehat{R}$ diagnostics can report $\widehat{R} = 1.000$ when all chains trap in a single mode of a deep double well (Experiment 2: $\Delta V_{\text{sym}} = 10.9$, NUTS error $0.4736$).
- **Tempered / Sequential Baselines** (`chopin2002sequential`, `delmoral2006sequential`, `neal2001annealed`): SMC samplers and Annealed Importance Sampling bridge separated modes by tempering, serving as the primary empirical baseline in Experiment 2 (where fixed-step HMC-SMC still misses the 2D deep bimodal reference while adaptive SMC succeeds on 1D). Note that `delmoral2006sequential` is directly used in Experiment 2's SMC baseline and is not yet cited in `references.bib`.
- **Thermodynamic Integration / Path Sampling** (`gelman1998simulating`, `friel2008marginal`): Classical path-sampling / power-posterior identities express $\log Z$ as $\int_0^1 \mathbb{E}_{p_\beta}[\ell(X)]\,\mathrm{d}\beta$, which Paper 09's Proposition 1 turns into a deterministic, sampling-free enclosure via monotone envelopes of certified dual-SOS expectations.
