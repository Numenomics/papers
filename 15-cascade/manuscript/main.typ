#import "/shared/typst/paper.typ": *

#show: paper.with(
  title: "Cascade for budgeted posterior inference",
  subtitle: "Proposal fitting, tempering and the conditions for reporting an estimate",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working draft",
  date: "December 2026",
  bib-path: "/15-cascade/manuscript/references.bib",
  abstract: [
    Cascade uses a pilot to decide whether to draw from a fitted proposal, introduce intermediate distributions, or continue with Markov chains. On a finite state space, the pilot can choose both the proposal and the batch size without biasing the normalizing constant estimate, provided each production draw has the chosen marginal law and the proposal covers the target. We also ask how often Cascade finished with useful diagnostics in an archived experiment covering 24 posterior model entries. Cascade completed 40 of 72 runs. Only one entry had three completed runs with reported $hat(R) <= 1.01$ and zero divergences. The sampler could stop before meeting the evaluation criterion. The archived runs bypassed structural model reduction.
  ],
)

= What can a pilot decide?

Suppose a preliminary sample from a fitted density puts almost all its weight on one draw. The same computation has diagnosed a poor proposal and produced a highly variable estimate of the target mass. If we keep its estimate only when the weights look favorable, the decision to report depends on the quantity being reported. For example, an estimate that takes values zero and two with equal probability has mean one. Keeping only positive results gives two.

Cascade separates the pilot that selects the computation from the production draws used to estimate mass. A second decision concerns the posterior sample. A short set of chains can estimate moments within a basin accurately while missing another basin. For that reason the sampler can compare chain moments with a weighted ensemble before choosing which draws to return. An unbiased mass estimate alone tells us little about how well the returned draws have explored the posterior.

We study the ensemble route in #link("https://github.com/Numenomics/numenomics/tree/9ed045a/crates/numenomics-vnext")[engine revision `9ed045a`]. A compiled model can first eliminate variables and later reconstruct them conditionally. For example, if the joint unnormalized density is $gamma(x,y)$, an exact reduction yields $g(x) = integral gamma(x,y) dif y$. Sampling the reduced law and then the conditional $gamma(x,y) / g(x)$ recovers the joint law wherever $g(x) > 0$. The archived posterior suite supplies only a log density and its gradient, so it bypasses this reduction.

= From the reference distribution to the posterior

Write $gamma$ for the remaining unnormalized density, $Z = integral gamma(x) dif x$ for its finite positive mass, and $pi = gamma / Z$. Let $q$ be a normalized proposal that covers the support of $gamma$. The pilot searches for distinct basins and fits local approximations with a defensive tail component. A separate set of draws estimates the spread of $log gamma - log q$. High variability motivates a sequence of intermediate laws.

For a ladder $0 = beta_0 < dots < beta_L = 1$, let
$ gamma_t (x) = q(x)^(1-beta_t) gamma(x)^beta_t, quad
  G_t (x) = (gamma(x) / q(x))^(beta_t - beta_(t-1)). $
#pagebreak(weak: true)

#algorithm(title: "Ensemble route, with optional paths omitted")[
  + Fit the proposal and estimate overlap on separate pilot streams. Reserve a budget for production.
  + If the pilot supports direct importance sampling, draw a fresh batch from the fitted proposal and average its weights.
  + Otherwise choose a temperature ladder and transition parameters in an adaptive pass. Freeze them, then replay the sequence on separate particle populations.
  + For posterior draws, consider stationary chains. Check mixing, divergences and, where a reliable ensemble exists, agreement with its moments. The implementation can also try stationary inference early when evidence is unnecessary.
  + Return the available estimates and any unresolved requests. Report evidence only when the normalization convention and production path support it.
]

The ratio of successive normalizing constants is the expectation of $G_t$ under the previous normalized law. A sequential Monte Carlo pass multiplies estimates of these ratios @delmoral2006sequential. The pilot chooses increments using conditional effective sample size. Production uses the frozen schedule with resampling and Markov transitions. The required conditions include correct expected offspring counts and transitions that preserve the corresponding intermediate law. A pass that stops below temperature one targets an intermediate mass.

The stationary path selects between pooled NUTS @hoffman2014nuts and parallel Hamiltonian trajectories based on available parallelism. Importance weights, particle ancestry and chain histories carry different information about uncertainty. Pooling their effective sample size estimates into a single efficiency ranking requires a common estimand and a common error analysis.

= A conditional calculation for direct importance sampling

#proposition(title: "Pilot-dependent proposal and sample size")[
  Let $P$ take finitely many pilot values. For each value $p$, choose a positive integer $n_p$ and a probability mass function $q_p$ on a finite state space $E$. Assume $gamma(x) = 0$ wherever $q_p(x) = 0$. Given $P = p$, every production draw $X_i$ has marginal law $q_p$. Define the weight as zero off the proposal support. For every set $A$ of pilot outcomes,
  $ hat(Z) = 1 / n_P sum_(i=1)^(n_P) gamma(X_i) / q_P(X_i),
    quad bb(E)[bold(1)_(P in A) hat(Z)] = bb(P)(P in A) Z. $
]

#proof[
  Fix a pilot outcome of positive probability. The conditional expectation of each weight is
  $ sum_(x : q_p(x)>0) q_p(x) gamma(x)/q_p(x) = sum_(x in E) gamma(x) = Z. $
  Averaging the conditional expectations cancels the positive batch size. Multiplying by the pilot probabilities and summing over $A$ gives the result.
]

Dependence between draws affects variance but does not enter this argument. The event $A$ may select a route using the pilot. It cannot select successful production batches by inspecting their weights. The identity concerns $hat(Z)$ itself. Taking a logarithm or dividing two estimates requires a separate analysis.

The #link("https://github.com/Numenomics/pudding/blob/main/lean/CascadeVNext/PilotProposal.lean")[Lean proof] expresses the marginal hypothesis through test functions. A #link("https://github.com/Numenomics/pudding/blob/main/lean/CascadeVNext/TceEvidence.lean")[separate proof] treats frozen tempering schedules and gives counterexamples for pilot reuse and selection on completion. Both the proposal proof and its #link("https://github.com/Numenomics/numenomics/blob/main/crates/numenomics-vnext/tests/pilot_proposal.rs")[Rust test] postdate the benchmark. The test uses two unit intervals of masses two and one. The pilot chooses either four draws with left probability $1/4$ or eight with left probability $3/4$. For each batch it checks the log-space implementation against a direct sum of the realized weights. This checks arithmetic on a finite example. A general link to continuous proposals still requires a conditional sampling argument, verification of the sampler against its density, and control of floating-point error.

#pagebreak(weak: true)

= What finished within the deadline?

The #link("https://eval.numenomics.com/#paper/9ed045a/none")[posterior suite] ran on an eight-core x86-64 Colab worker. The #link("https://github.com/Numenomics/numenomics/blob/9ed045a/benchmarks/paper_evals/src/runners.rs")[runner] used three seeds per method and model entry with a 30-second subprocess limit. Eight entries are designated held out. The same ten-dimensional Neal funnel occurs in two collections. We count entries as scheduled and make no independence assumption across models.

Cascade used its default contract (five million evaluations, $epsilon = 0.1$). The two internal Rust NUTS variants ran 4 chains $times$ 500 draws, with `Welford` position adaptation on 24 entries and `FisherGM` on 20. The #link("https://github.com/Numenomics/harlequin/blob/fa189c8/eval/web/data/releases/9ed045a.json")[archive] calls the latter `Nutpie`. Neither row ran the external `nutpie` 0.16.11 package. The same timeout allowed different amounts of work.

#let counts = json("counts.json")
#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    inset: 4pt,
    table.header([Method], [Entries], [Done], [Partial], [Timeout], [All done], [Pass], [Error]),
    ..counts.flatten().map(v => [#v]),
  ),
  caption: [Done, partial and timeout count individual runs. The last three columns count entries with all seeds complete, all seeds passing the diagnostic screen, and at least one reported reference mean error, respectively.],
)

For the screen, each seed must finish with reported $hat(R) <= 1.01$ and zero divergences. This is a descriptive check. Cascade reports the larger of nested and split diagnostics on stationary runs. The NUTS runner computes rank-normalized split diagnostics @vehtari2021rank. Taking separate medians of the diagnostics can also hide a failing seed. For position-adapted NUTS the median screen accepts eight entries and the all-seed check accepts seven.

Cascade passes on the 250-dimensional Gaussian. The low-rank anisotropic Gaussian and the held-out periodic Gaussian process each time out on all three seeds. In the held-out group only eight of 24 Cascade runs finish. A reported diagnostic can also miss the screen even when the algorithm finishes. For example, the hierarchical logistic model finishes on every seed but its median reported $hat(R)$ is about 1.016. The stationary stopping threshold depends on the required effective sample size and the number of chain groups. A fixed evaluation threshold asks a different question.

= What changed after the archive?

Only four Cascade entries had reference mean errors. Passing the screen alone cannot verify tail probabilities or mode weights. The archive offers no external package comparison for these rows. The simulator and continuous-time sampler require separate experiments.

A #link("https://github.com/Numenomics/planning/tree/main/research/cascade-dec12")[December 12 follow-up] tested a stricter stopping rule on eight development models. Requiring both diagnostics to reach 1.01 helped five of six models chosen for near misses. Both rules completed 22 of 24 runs. On the two completed funnel seeds the stricter rule reduced the worst standardized mean error but increased the worst relative standard deviation error.

A separate trial compared two compiled versions of the ten-dimensional funnel. The joint fit left one seed incomplete with 640 divergences. After Gaussian elimination all three seeds finished without divergences, yet only one passed the screen. This funnel admits an exact normal marginal. To learn how far the result travels, pair opaque and compiled versions of fresh model families. Hold the requested quantities, machine, deadline and stopping rule fixed. Record the route, pilot time, raw diagnostic inputs, readout and reason for each incomplete run. Report time to a prespecified error for each estimand, retaining timeouts.

#link("https://papers.numenomics.com/html/16-sota-posterior-engine.html")[Paper 16] evaluates a different engine. The #link("https://github.com/Numenomics/numenomics/blob/main/crates/numenomics-vnext/src/sota/plan.rs")[`SotaPlan` implementation] in Numenomics v0.5.1 fits a plan during warmup and freezes it for production. #link("https://github.com/Numenomics/apin/blob/main/apin_eval/referee_v2.py")[APIN Referee v2] uses split references to estimate error. Its #link("https://github.com/Numenomics/pudding/blob/main/lean/Cascade/RefereeRisk.lean")[risk calculation] distinguishes mean squared error from squared bias. Neither the diagnostic screen above nor the public Standard passes below measure that score.

#pagebreak(weak: true)

= Coupled final moves for a fitted posterior proposal

#include "coupled.typ"
