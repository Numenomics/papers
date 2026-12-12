#set document(title: "Coupled final moves for a fitted posterior proposal")
#set page(paper: "a4", margin: (x: 25mm, y: 22mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: .63em)
#let ink = rgb("#174c52")
#show heading: set text(fill: ink)
#show link: set text(fill: ink)
#let tag(body) = text(size: 9pt, fill: ink, weight: "bold", tracking: 0.6pt, body)
#tag[NUMENOMICS  /  CASCADE VNEXT     ·     WORKING NOTE  07     ·     DECEMBER 2026]
#v(6pt)
#text(size: 19pt, weight: "bold")[Coupled final moves for a fitted posterior proposal]

Can we reduce sampling noise by coordinating a batch of proposals without changing any individual Metropolis transition? We study a single final move for each saved state. A centered random frame gives Gaussian innovations with a variance bound for linear averages. We show why the bound can fail after acceptance, even though each transition retains its intended marginal law. A small public benchmark motivates further tests.

= The construction

Fix a pilot fit and an independence proposal density $q$ positive wherever the target density $pi$ is positive. Save $n$ states of a chain together with their log importance weights. Draw a new block of proposals, independent of every saved state conditional on the fit. For each state, apply one independence Metropolis step using the corresponding proposal and a fresh independent uniform. We allow dependence between rows of the block.

For $1 <= d < n$, let $P = I - bold(1) bold(1)^T/n$ and let $G$ have $n times d$ independent standard normal entries. Orthonormalize the columns of $P G$ in order, dividing each residual by its positive norm. Write $Q$ for the resulting frame. Independently sample $R_i$ from the chi law with $d$ degrees of freedom. Define

$ U_i = (Q^T e_i) / norm(Q^T e_i), quad Z_i = R_i U_i. $

The frame is Haar distributed in the subspace perpendicular to the constant vector. Indeed, the projected Gaussian law is invariant under every rotation of that subspace, and orthonormalization commutes with those rotations. Uniqueness of invariant probability on the frame space gives right orthogonal invariance as well. Each nonzero row therefore has uniform direction on the unit sphere. A row is zero with probability zero. The independent radius makes each $Z_i$ standard multivariate normal.

= A variance bound before acceptance

*Proposition.* For every fixed $h in RR^d$, the variance of the mean of $h^T Z_i$ is at most $norm(h)^2/n$.

*Proof.* For distinct $i,j$, normalize $P e_i$ and $P e_j$ to unit vectors $v_i,v_j$. Their inner product is $-a$, where $a = 1/(n-1)$. For $n>2$, write $v_j = -a v_i + b w$ with $w$ a perpendicular unit vector and $b=sqrt(1-a^2)$. Put $z=Q^T v_i$ and $y=Q^T w$. Reflection of $w$ fixes $v_i$, so $(z,y)$ and $(z,-y)$ have the same law. For fixed $z != 0$, the function

$ F(t) = (z^T (t z + b y)) / (norm(z) norm(t z + b y)) $

is nondecreasing. Resolve $b y$ along and perpendicular to $z$. Up to a positive change of scale the function is $s / sqrt(s^2+c^2)$, with $c$ the perpendicular length. At $c=0$ use the sign function with value zero at its jump. Reflection gives $EE F(0)=0$, hence $rho = EE [U_i^T U_j] = EE F(-a) <= 0$. For $n=2$ the two directions are opposite, which gives the same inequality directly.

#pagebreak()
#tag[COUPLED FINAL MOVES     /     MARGINALS AND LIMITS]

By right invariance and independence of the radii, with $mu_d=EE R_i$, the cross covariance is $(mu_d^2 rho /d) I$. Summing all covariance terms gives

$ op("Var")(1/n sum_(i=1)^n h^T Z_i) = norm(h)^2/n (1 + (n-1) mu_d^2 rho/d) <= norm(h)^2/n. quad square $

The proposition extends to a common affine map. Purely radial functions of $Z_i$ get no reduction from the frame, since the radii are independent. In the full frame case $d=n-1$ the directions form a regular simplex. Neither a nonlinear map nor a Metropolis decision is covered by this bound.

= What survives Metropolis correction?

Conditional on a fixed fit, each proposed row has law $q$ and is independent of its own incumbent. For mixtures we randomly permute equal strata of the component-choice uniform and use fresh jitter within each stratum. The permutation and jitters are independent of the frame. The numerical marginal sampler similarly stratifies interval selection. These choices preserve each single-row proposal law.

For each row, the probability of accepting a proposal $y$ from $x$ is $min(1, pi(y) q(x) / (pi(x) q(y)))$. Multiplying by $pi(x)q(y)$ gives a symmetric flow. Thus a stationary *marginal* remains stationary. Dependence persists between rows. With two identical fresh proposals and $q=pi$, both rows would always coincide. The same marginal argument would fail if successive proposals in a single chain depended on its preceding states through the shared block.

*Counterexample to a conditional variance guarantee.* Take $n=2$, $d=1$, standard normal $q$, and target proportional to $q(y)(1+bold(1)_(y>0))$. Start the two moves at $c>3m$ and $-1$, where $m=sqrt(2/pi)$ is the mean absolute standard normal. The proposals have opposite signs and independent magnitudes. Conditional on the first sign being positive or negative, the first output has mean $m$ or $(c-m)/2$. The second always accepts and has corresponding means $-m$ or $m$. Conditional independence given the signs therefore gives covariance $m(c-3m)/4>0$. Coupling increases the variance of the two-output mean relative to independent final proposals at these fixed starts.

= Relation to earlier work

#link("https://arxiv.org/abs/math/0505631")[Craiu and Meng (2005)] study antithetic coupling of parallel Markov chains, including Latin hypercube methods. #link("https://proceedings.mlr.press/v97/choromanski19a.html")[Choromanski et al. (2019)] study orthogonal Monte Carlo variance reduction. Here the orthonormal objects are centered columns across a batch. We normalize rows and resample radii. No priority claim is intended.

The #link("https://github.com/Numenomics/pudding/blob/d5a76e7/lean/CascadeVNext/Ensemble.lean")[finite Lean calculation] checks a two-state marginal identity and a failure of product stationarity. The continuous argument, frame law, pseudorandom numbers and floating-point implementation lie outside that check.

#pagebreak()
#tag[COUPLED FINAL MOVES     /     DEVELOPMENT EVIDENCE]

= Does the extra step explain the gain?

We compared three trusted Rust workers on the public APIN Frontier panel. All receive the same transformed log-density and gradient oracle, draw limit of 600 and ceiling of 100,000 evaluations. The first worker fits an affine, conditional or radial proposal in a pilot, freezes it, and applies an independence Metropolis correction. A failed fit falls back to a local Metropolis chain. The second and third workers apply the extra move only when a proposal was fitted. They use independent or coupled innovations, respectively.

Each row below counts Standard passes at 15 seconds for three matched seeds. The runner rotates worker order and pins all three to one CPU on a shared Colab VM. Every run stays in the denominator. The table comes from the #link("https://github.com/Numenomics/planning/blob/main/research/cascade-next/007/control/frontier.json")[public development record]. These runs did not undergo the competition's independent verification.

#let results = json("coupled.json")
#align(center, table(
  columns: (1fr, auto, auto, auto),
  align: (left, center, center, center),
  stroke: none, inset: (x: 7pt, y: 5pt),
  fill: (x, y) => if y == 0 or y == 7 { rgb("#e3efed") },
  table.header([*Problem*], [*Original*], [*Independent*], [*Coupled*]),
  ..results.flatten().map(v => [#v]),
))

Coupling retained all eight passes of the independent final-move control and gained six. Three gains came from the ill-conditioned Gaussian. Holding the proposal count fixed rules out a difference in the number of requested final moves. The comparison changes both the dependence of directions and the assignment of component strata. It does not separate those effects. A distinct comparison on 36 known-law and six hierarchical runs verified identical oracle counts for the two final-move variants. Their median end-to-end times in that comparison were 186 ms and 188 ms.

The aggregate conceals a reversal. On the third Student mixture replicate the normalized error rose from 1.65 for independent moves to 5.44 for coupled moves. Both missed the cutoff. The construction controls a linear average under a Gaussian law. Neither a heavy-tailed mixture nor a distributional discrepancy shares that guarantee.

= What to test next

Use more independent problem instances, report the full distribution of errors and measure effective costs for specified estimands. Separate stratification from the frame by switching one at a time. Compare methods with matched initialization and include all failed fits. A paper claiming a general improvement would also need independent reproduction on new posterior families.

#text(size: 9.5pt)[#link("https://github.com/Numenomics/numenomics/tree/daf7078/crates/cascade-next/src/transport")[Sampler and independent control] · #link("https://github.com/Numenomics/apin/blob/78603d8/contenders_cascade/trial.py")[Trial runner] · #link("https://github.com/Numenomics/planning/tree/main/research/cascade-next/007")[Evidence and limitations]]
