#import "/shared/typst/paper.typ": *

#show: paper.with(
  title: "Cascade for budgeted posterior inference",
  subtitle: "Proposal fitting, tempering and the conditions for reporting an estimate",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working draft",
  date: "December 2026",
  bib-path: "/15-cascade/manuscript/references.bib",
  abstract: [
    Cascade uses a pilot to decide whether to draw from a fitted proposal, introduce intermediate distributions, or continue with Markov chains. These decisions raise two questions. Which random draws can estimate a normalizing constant after model-dependent adaptation? How often does the sampler finish with useful diagnostics? We derive a finite-state identity that permits both the proposal and the production batch size to depend on the pilot. We then examine an archived experiment with 24 posterior model entries. Cascade completed 40 of 72 runs. On only one entry did all three runs complete with reported $hat(R) <= 1.01$ and zero divergences. The experiment identifies a gap between the sampler's stopping rule and the evaluation criterion. It leaves the benefits of structural model reduction unmeasured.
  ],
)

= What can a pilot decide?

Suppose a preliminary sample from a fitted density puts almost all its weight on one draw. The same computation has diagnosed a poor proposal and produced a highly variable estimate of the target mass. If we keep its estimate only when the weights look favorable, the decision to report depends on the quantity being reported. As a minimal example, let an estimate take values zero and two with equal probability. Its mean is one. Keeping the positive results alone gives two.

Cascade separates the pilot that selects the computation from the production draws used to estimate mass. A second decision concerns the posterior sample. A short set of chains can estimate moments within a basin accurately while missing another basin. For that reason the sampler can compare chain moments with a weighted ensemble before choosing which draws to return. The two decisions concern different mathematical objects. An expectation identity for a mass estimate does not establish that the returned draws have explored the posterior.

We study the ensemble route in engine revision `9ed045a`. A compiled model can first eliminate variables and later reconstruct them conditionally. For example, if the joint unnormalized density is $gamma(x,y)$, an exact reduction yields $g(x) = integral gamma(x,y) dif y$. Sampling the reduced law and then the conditional $gamma(x,y) / g(x)$ recovers the joint law wherever $g(x) > 0$. The experiments below supply only a log density and its gradient. They bypass this reduction.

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

The Lean proof expresses the marginal hypothesis through test functions. The companion Rust test uses two unit intervals of masses two and one. The pilot chooses either four draws with left probability $1/4$ or eight with left probability $3/4$. For each batch it checks the log-space implementation against a direct sum of the realized weights. This checks arithmetic on a finite example. A general link to continuous proposals still requires a conditional sampling argument, verification of the sampler against its density, and control of floating-point error.

#pagebreak(weak: true)

= What finished within the deadline?

We use the archived posterior suite for `9ed045a` on an eight-core x86-64 Colab worker. The runner executes three seeds per method and model entry with a 30-second subprocess limit. Eight entries are designated held out. The same ten-dimensional Neal funnel occurs in two collections. We count entries as scheduled and make no independence assumption across models.

Cascade uses the default contract, including an evaluation budget of five million and $epsilon = 0.1$. The two comparison rows use the project's NUTS implementation with different metric adaptation and four chains of 500 retained draws each. The Fisher variant runs on a smaller subset. These configurations give different amounts of work to the methods even under a shared timeout.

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

For the screen, each seed must finish with reported $hat(R) <= 1.01$ and zero divergences. This is a descriptive check. Cascade reports the larger of nested and split diagnostics on stationary runs. The NUTS runner computes rank-normalized split diagnostics @vehtari2021rank. The estimators therefore differ. A screen applied to the separate medians also has different semantics. For position-adapted NUTS it accepts eight entries, while the all-seed check accepts seven.

Cascade passes on the 250-dimensional Gaussian. The low-rank anisotropic Gaussian and the held-out periodic Gaussian process each time out on all three seeds. In the held-out group only eight of 24 Cascade runs finish. A reported diagnostic can also miss the screen even when the algorithm finishes. For example, the hierarchical logistic model finishes on every seed but its median reported $hat(R)$ is about 1.016. The stationary stopping threshold depends on the required effective sample size and the number of chain groups. A fixed evaluation threshold asks a different question.

= Limits and the next comparison

The archive gives reference mean errors for only four Cascade entries. It cannot tell us whether the runs that pass the screen estimate tail probabilities or separated mode masses accurately. Neither local NUTS configuration measures the performance of an external package. The structured route, the simulator and the continuous-time sampler require separate experiments.

A useful next experiment pairs each opaque target with its compiled representation, where available. Hold the model, requested quantities, machine and total time fixed. Save the selected route, time spent in the pilot, raw diagnostic inputs, readout type, and reason for every incomplete result. First test whether continuing stationary sampling improves error at the same deadline. Then vary structural reduction with the stopping rule fixed. Report time to a prespecified error for each estimand, with timeouts retained, and reserve fresh model families for confirmation.
