# Four chains agreed. All four missed 28.6% of the probability mass.

On a three-dimensional Gaussian mixture, BlackJAX NUTS returned $\hat{R} = 1.006$ and zero divergences. None of the four chains visited the smaller component. We knew exactly how much probability they missed because we had built the mixture ourselves.

We ran the same density with a different seed and coordinate system. This time one chain spent all 400 draws in the smaller component. The other three never went there. Pooling the draws gave us 25% for a component worth 28.6%. That estimate passed our accuracy check, even though $\hat{R} = 1.53$ correctly warned that the chains disagreed.

These are cases `ce_1` and `ce_0` in the [Bayes-AFL paper](https://papers.numenomics.com/html/03-bayes-afl.html). They illustrate why we record accuracy and diagnostic warnings separately.

## How we know what the chains missed

Rank-normalized split-$\hat{R}$ can stay near $1.00$ when all chains explore one basin. Pareto $\hat{k}$ can stay below $0.50$ when an importance sampler misses an isolated mode or heavy tail. The weights tell us about the places the proposal reached.

We count a silent failure when $e_{\text{true}} \ge 0.25$ and the diagnostic passes. For chains that means $\hat{R} \le 1.05$ with zero divergences. For weighted samples we use $\hat{k} \le 0.50$. The error on `ce_1` was $0.581$.

Running another $10^5$ MCMC draws for every mutation would make this search expensive. Bayes-AFL generates targets we can sample directly. Its abstract syntax tree is $P = (B, (T_1, \dots, T_K), c)$ in $D \in [2, 12]$ dimensions. We draw $z \sim B$ from a mixture of 1 to 5 diagonal Gaussians or Student-$t$ components ($\nu \ge 2.5$), apply the warps to get $\theta = T(z)$ and hide the log normalizer with an offset $c$.

The five core $C^\infty$ warps are `FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch` and `OrthogonalMix`. We also tested `PartiallyCenteredGroupFunnel`, `LocalGlobalHorseshoeWarp` and `CorrelatedLogisticSkewBlock`. Only `PlanarPinch` needs a numerical inverse. Its one-dimensional solve takes 8 Newton steps, with error below $2 \times 10^{-15}$ for integer inputs from $-2$ to $2$ with $\alpha = 0.4$ and $b = 0$. In separate spot checks our analytical gradients agreed with central differences to $4.52 \times 10^{-9}$ and with `jax.grad` to $1.04 \times 10^{-12}$.

Warps can bend two components around each other. Assigning a draw to the nearest center then gives misleading counts. Instead we undo the transformation, $z_n = T^{-1}(\theta_n)$, and compute each component's share of the density at that point. Averaging those shares with the solver's weights estimates how much mass it gave each component. Mode-TVD is half the sum of absolute differences from the known weights. For a single component it is always zero, so we also check the shape of the draws.

## What the search found

The seeded search and random search each ran three 32-iteration campaigns in 3D. A candidate qualified if a reference solver scored at most $\tau_{\text{orc}} = 0.35$. That leaves room for the reference run to fail our own accuracy cutoff. All candidates passed numerical hygiene after mutation clipped parameters to their bounds.

Seeded Bayes-AFL found 18/96 qualifying silent failures (11, 4, 3 by seed). Random AST found 6/96 (3, 1, 2) and visited more diagnostic states ($26.7 \pm 2.1$ versus $20.7 \pm 3.1$). Requiring $e_{\text{true}} < 0.25$ leaves 15/96 versus 6/96. One of the 15 used the same Laplace routine available to Gen-1 at Stage 1. Excluding that routine leaves 14/96 versus 6/96. The archive omits the failing stage, so we can’t tell whether the witness and failing solver used the same method.

We changed two things at once. Only the guided search started with two curated targets $S_0$, including a separated mixture. All 18 hits had $M \ge 2$, while random search chose single-component bases with probability 45%. Seed 0 contributed 11/18 hits. With only three campaigns per method, a Welch $t$-test gives $p \approx 0.25$. We don't know how much coverage feedback helped.

## What survived a fresh run

Python tries deleting warps and reducing their intensity. With just 3–4 checks, it accepts `silent_fail or e_true >= 0.80 * orig_e`. A warning can therefore appear and the simpler target can still qualify. In the 4D–5D hierarchical search, 9/72 runs failed silently and passed the reference check. We reduced four candidates (`hce_0`–`hce_3`), cutting total deformation intensity by 48.9%. After fresh blinding, none of 12 runs across BayesSort Gen-1, BlackJAX NUTS and Gen-3 failed silently.

The frozen 3D panel has ten cases but only six sets of means and weights. Seven have no nonlinear warp (4 `Identity`, 3 `OrthogonalMix` only). On this panel, four of five configurations in BlackJAX 1.7.1 and NumPyro 0.22.0 contributed to the **6/50 silent failures**. Five of the six occurred on those seven plain mixtures. All NUTS variants started at $\mathcal{N}(0, I)$ after a random rotation and shift drawn from $1.5\,\mathcal{N}(0, I)$. We didn't vary starting scale independently.

The other 65 of 115 synthetic runs used hand-written targets. We counted 14/20 silent failures on the oracle-screened suite, 6/15 on hierarchical latent classes and 21/30 on the stress suite. No stress run passed accuracy, and the suite had no reference gate. Even 1,024-particle SMC scored $e = 0.544$ on `stan_horseshoe_lc_5d`. We have no accurate solution for that case.

The raw-IS Multi-Path Pathfinder wrapper bypasses PSIS resampling. Six runs displayed $\text{ESS}/N = 1.000$, yet their fitted $\hat{k}$ ranged from `0.00` to `8.52`. Near-uniform weights make the fit sensitive to tiny differences, so I'd treat the silent labels on `ce_1` and `rt_0` with caution.

## What changed in BayesSort and Rust

Gen-3 looks for multiple modes before choosing a solver. It uses a spectral inverse Hessian, checks for a valley between modes and can switch to centered-prior SMC. Gen-1 and Gen-2 each failed silently on 3/10 frozen cases. Gen-3 passed accuracy on 10/10 and raised four warnings ($\hat{k} > 0.50$), leaving 0/10 silent failures. It used 34,232 evaluations on average, $1.9\times$ standalone tempered SMC. Gen-3 reports the worst stage's diagnostic and standalone SMC reports the last one.

Both solvers earned 6/6 strict passes on Tier B, which we used to calibrate Gen-3. Gen-3 averaged 24,066 evaluations against 17,968 for SMC. In fresh 8D searches Gen-3 and Gen-1 each had 4/24 qualifying silent failures.

Harlequin project 108 scores three returned models for attack fitness and branch diversity. Its reduction keeps at least 85% of the parent's fitness. The Rust implementation in `crates/numenomics-algo/src/bayes_afl.rs` tries dropping increasingly small chunks of layers, then the last layer, redundant mixture components and intensity factors of `0.5` and `0.75`. It restores the original if hygiene fails. The runner requires `passed = checks_run > 0 && findings.is_empty()`, so zero checks give an inconclusive result.

The Rust replay still accepts any failure on one seed. To know whether a simpler case preserves the original problem, we'd repeat the same diagnostic test across seeds and require an independent witness with $\tau_{\text{orc}} < \tau_{\text{err}}$ (`#06`/`#22`). We'd also compare searches with the same $S_0$ across 20 or more seeds and vary the spread of NUTS starts. For targets where we can't invert the map, a Stein discrepancy is another check to investigate (`#50`).
