#import "/shared/typst/paper.typ": proposition, proof

We took one final Metropolis step from each saved state. Coupling the proposals across states preserves each transition law. A centered random frame bounds the variance of linear averages of the Gaussian innovations. The accept-or-reject step can reverse the gain.

== The construction

Fix a pilot fit and an independence proposal density $q$ positive wherever the target density $pi$ is positive. Save $n$ states of a chain together with their log importance weights. Draw a new block of proposals, independent of every saved state conditional on the fit. For each state, apply one independence Metropolis step using the corresponding proposal and a fresh independent uniform. We allow dependence between rows of the block.

For $1 <= d < n$, let $P = I - bold(1) bold(1)^T/n$ and let $G$ have $n times d$ independent standard normal entries. Orthonormalize the columns of $P G$ in order, dividing each residual by its positive norm. Write $Q$ for the resulting frame. Independently sample $R_i$ from the chi law with $d$ degrees of freedom. Define

$ U_i = (Q^T e_i) / norm(Q^T e_i), quad Z_i = R_i U_i. $

The frame is Haar distributed in the subspace perpendicular to the constant vector. Indeed, the projected Gaussian law is invariant under every rotation of that subspace, and orthonormalization commutes with those rotations. Uniqueness of invariant probability on the frame space gives right orthogonal invariance as well. Each nonzero row therefore has uniform direction on the unit sphere. A row is zero with probability zero. The independent radius makes each $Z_i$ standard multivariate normal.

== A variance bound before acceptance

#proposition(title: "Variance bound before acceptance")[
  For every fixed $h in RR^d$, the variance of the mean of $h^T Z_i$ is at most $norm(h)^2/n$.
]

#proof[
  For distinct $i,j$, normalize $P e_i$ and $P e_j$ to unit vectors $v_i,v_j$. Their inner product is $-a$, where $a = 1/(n-1)$. For $n>2$, write $v_j = -a v_i + b w$ with $w$ a perpendicular unit vector and $b=sqrt(1-a^2)$. Put $z=Q^T v_i$ and $y=Q^T w$. Reflection of $w$ fixes $v_i$, so $(z,y)$ and $(z,-y)$ have the same law. For fixed $z != 0$, the function

  $ F(t) = (z^T (t z + b y)) / (norm(z) norm(t z + b y)) $

  is nondecreasing. Resolve $b y$ along and perpendicular to $z$. Up to a positive change of scale the function is $s / sqrt(s^2+c^2)$, with $c$ the perpendicular length. At $c=0$ use the sign function with value zero at its jump. Reflection gives $EE F(0)=0$, hence $rho = EE [U_i^T U_j] = EE F(-a) <= 0$. For $n=2$ the two directions are opposite, which gives the same inequality directly.

  By right invariance and independence of the radii, with $mu_d=EE R_i$, the cross covariance is $(mu_d^2 rho /d) I$. Summing all covariance terms gives

  $ op("Var")(1/n sum_(i=1)^n h^T Z_i) = norm(h)^2/n (1 + (n-1) mu_d^2 rho/d) <= norm(h)^2/n. $
]

The same bound applies after a common affine map, with $h$ replaced by the corresponding linear coefficient. Purely radial functions of $Z_i$ get no reduction from the frame, since the radii are independent. In the full frame case $d=n-1$ the directions form a regular simplex. Neither a nonlinear map nor a Metropolis decision is covered by this bound.

== What survives Metropolis correction?

Conditional on a fixed fit, each proposed row has law $q$ and is independent of its own incumbent. For mixtures we randomly permute equal strata of the component-choice uniform and use fresh jitter within each stratum. The permutation and jitters are independent of the frame. The numerical marginal sampler similarly stratifies interval selection. These choices preserve each single-row proposal law.

For each row, the probability of accepting a proposal $y$ from $x$ is $min(1, pi(y) q(x) / (pi(x) q(y)))$ @tierney1994markov @mengersen1996rates. Multiplying by $pi(x)q(y)$ gives a symmetric flow. Thus a stationary *marginal* remains stationary. Dependence persists between rows. With two identical fresh proposals and $q=pi$, both rows would always coincide. The same marginal argument would fail if successive proposals in a single chain depended on its preceding states through the shared block.

*Counterexample to a conditional variance guarantee.* Take $n=2$, $d=1$, standard normal $q$, and target proportional to $q(y)(1+bold(1)_(y>0))$. Start the two moves at $c>3m$ and $-1$, where $m=sqrt(2/pi)$ is the mean absolute standard normal. The proposals have opposite signs and independent magnitudes. Conditional on the first sign being positive or negative, the first output has mean $m$ or $(c-m)/2$. The second always accepts and has corresponding means $-m$ or $m$. Conditional independence given the signs therefore gives covariance $m(c-3m)/4>0$. Coupling increases the variance of the two-output mean relative to independent final proposals at these fixed starts.

== Relation to earlier work

Craiu and Meng @craiu2005multiprocess and Craiu and Lemieux @craiu2007acceleration study antithetic and stratified coupling of parallel Markov chains and multiple-try proposals; see also @owen2013monte @gerber2015sequential. Choromanski et al. @choromanski2019unifying study orthogonal Monte Carlo variance reduction. Here the orthonormal objects are centered columns across a batch. We normalize rows and resample radii. No priority claim is intended.

A Lean 4 proof checks the marginal calculation on two states. Let $J(y,v)$ be the joint proposal mass, the same for every pair of incumbents, and let $M(x,y,z)$ be the probability of ending at $z$ given incumbent $x$ and proposal $y$. Summing out the other proposal gives
$ sum_(y,v) J(y,v) M(x,y,z) = sum_y q(y) M(x,y,z). $
The proof also checks failure of product stationarity. Start with two independent fair bits and give both rows the same fresh fair bit as their proposal. Both accept under the uniform target. Each output is fair, yet the probability of $(1,0)$ falls from $1/4$ to zero. The continuous argument, frame law, pseudorandom numbers and floating-point implementation lie outside this check.

== Does the extra step explain the gain?

We compared three Rust implementations across six benchmark targets wrapped in fixed affine coordinate transformations. Each worker received the transformed log-density and gradient oracle, a limit of 600 draws and a budget of 100,000 evaluations. The first worker fits an affine, conditional or radial proposal in a pilot, freezes it, and applies an independence Metropolis correction. A failed fit falls back to a local Metropolis chain. The second and third workers apply the extra move only when a proposal was fitted. They use independent or coupled innovations, respectively.

For each problem we ran three matched seeds, rotating execution order and pinning all three workers to one CPU on a shared Colab VM (retaining all 54 runs; these local runs did not undergo independent competition verification). A *Standard pass* required completion within 15 seconds and normalized error $e_"norm" <= 1$, defined as the maximum ratio of each active discrepancy to its tolerance:
- *Location* (tolerance $0.10$): maximum across coordinates $j$ of $|hat(mu)_j - mu_j| / sigma_j$ on coordinates with moderate kurtosis (all coordinates of the 2D bimodal, 4D multimodal and 100D ill-conditioned Gaussian targets, plus log-variance $v$ of the 10D funnel $v tilde cal(N)(0, 3^2)$, $x_1, dots, x_9 | v tilde cal(N)(0, e^v)$), and $|F_j (hat(q)_(j,0.5)) - 0.5|$ on the heavy-tailed coordinates (the nine funnel children $x_1, dots, x_9$, the 4D Student-$t_(1.5)$ target and the 10D three-component Student-$t_3$ mixture).
- *Spread* (tolerance $0.12$): maximum across coordinates $j$ of $|log(hat(sigma)_j / sigma_j)|$ on the moderate-kurtosis coordinates above, and $|log(hat("IQR")_j / "IQR"_j)|$ on the heavy-tailed coordinates.
- *Tails* (tolerance $0.025$): $max_(j, p in {0.05, 0.95}) |F_j (hat(q)_(j,p)) - p|$ using each coordinate's exact marginal CDF $F_j$.
- *Event probabilities* (tolerance $0.05$, omitted on the 100D Gaussian): maximum absolute probability error $|hat(P)(E) - P(E)|$ across the target's designated events $E$—nearest-center mode-occupancy masses on the 2D bimodal ($0.5, 0.5$), 4D multimodal ($0.45, 0.35, 0.20$) and 10D Student-$t_3$ mixture ($0.45, 0.35, 0.20$) targets; upper and lower 5% exceedances $P(t_1 > q_(0.95)) = P(t_1 <= -q_(0.95)) = 0.05$ on coordinate 1 of the 4D Student-$t_(1.5)$ target; and the three 10D funnel neck events $P(v < -3) = 0.1587$, $P(v < -3, |x_1| < 0.25) = 0.1467$, and $P(v < -2, max_(1 <= j <= 9) |x_j| < 1) = 0.2513$.
- *Rank correlation* (tolerance $0.15$): maximum off-diagonal absolute error of the weighted mid-rank Spearman correlation matrix on all six targets.
- *Kernel discrepancy* (case-calibrated cutoff): three-scale Gaussian-kernel maximum mean discrepancy @gretton2012kernel (bandwidths $0.5, 1, 2$ times the reference median distance) on $z_j = op("arsinh")((x_j - m_j) / s_j)$ with frozen reference medians $m_j$ and MAD scales $s_j$, divided by the $alpha = 0.01$ null threshold calibrated per target at 80% defect-detection power ($0.06884, 0.05509, 0.09622, 0.04361, 0.04206$ and $0.04554$ in table order).

#let results = json("coupled.json")
#table(
  columns: (1fr, auto, auto, auto),
  align: (left, center, center, center),
  stroke: none, inset: (x: 7pt, y: 5pt),
  fill: (x, y) => if y == 0 or y == 7 { rgb("#e3efed") },
  table.header([*Problem*], [*Original*], [*Independent*], [*Coupled*]),
  ..results.flatten().map(v => [#v]),
)

Coupling retained all eight passes of the independent final-move control and gained six. Three gains came from the ill-conditioned Gaussian, two from the Student distribution and one from the funnel. The independent and coupled workers requested the same number of final moves. Coupling changed the directions and the assignment of component strata together, so we cannot tell which helped. A distinct comparison on 36 known-law and six hierarchical runs verified identical oracle counts for the two final-move variants. Their median end-to-end times in that comparison were 186 ms and 188 ms.

On the third Student mixture replicate, however, the normalized error rose from 1.65 for independent moves to 5.44 for coupled moves. Both missed the cutoff. The construction controls a linear average under a Gaussian law. Neither a heavy-tailed mixture nor a distributional discrepancy shares that guarantee.

== Can one fitted direction capture the changing scale?

A separate experiment tested a change of coordinates inside Hamiltonian Monte Carlo (HMC). During warmup we fitted an affine map and chose one direction as a driver. The warp added a quadratic shift and an exponential change of scale in the remaining coordinates as functions of that driver. The affine control omitted both changes. We froze the maps before collecting 75 draws from each of eight chains. Each run cost 19,976 gradient evaluations including warmup and rejected trajectories.

Across eight paired seeds per case, the warp lowered median marginal distance in reference standard deviations in only one of four cases. It improved on the affine control for logistic regression (0.0659 versus 0.0767) and lost on rotated logistic regression, Poisson regression and rotated Poisson regression. On a separate hierarchy panel it passed none of the nine centered or three two-scale trials by 15 seconds. We dropped this warp. The comparison tested the coordinate fit and leaves the contribution of the coupled final move unresolved.

When several scales vary independently, a natural next test is to learn a subspace of drivers during warmup and freeze it for production. To score a scalar estimate $T$ of $theta$, use two independent unbiased reference estimates $A,B$ of $theta$, both independent of $T$. Then $bb(E)[(T-A)(T-B)] = bb(E)[(T-theta)^2]$. This split-reference score removes reference variance in expectation and measures mean squared error, including sampling variance. Neither table reports that score.

To isolate the effect of the frame, switch it and stratification on and off separately. Match initialization, include failed fits and report the full distribution of errors and costs for specified estimands over more independent instances. A general improvement would need independent reproduction on new posterior families.

#text(size: 9.5pt)[Supplementary resources include the #link("https://github.com/Numenomics/numenomics")[Rust reference implementation], #link("https://github.com/Numenomics/pudding")[Lean 4 proofs], an #link("https://atlas.numenomics.com")[interactive visualization] and live benchmarks at #link("https://apin.numenomics.com")[APIN] and #link("https://eval.numenomics.com")[Eval].]
