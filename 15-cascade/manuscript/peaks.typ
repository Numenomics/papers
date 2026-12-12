#set document(title: "Finding a second peak from transverse log-density gradients")
#set page(paper: "a4", margin: (x: 24mm, y: 22mm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11.6pt)
#set par(justify: true, leading: .57em)
#let ink = rgb("#174c52")
#show heading: set text(fill: ink)
#show link: set text(fill: ink)
#let labeltext(body) = text(size: 9pt, fill: ink, weight: "bold", tracking: 0.6pt, body)
#let repo = "https://github.com/Numenomics/"
#let record = repo + "planning/tree/main/research/cascade-next/010"
#let trial = json("peaks.json")
#labeltext[NUMENOMICS  /  CASCADE VNEXT     ·     WORKING NOTE  10     ·     DECEMBER 2026]
#v(6pt)
#align(left, text(size: 22pt, weight: "bold")[Finding a second peak from \ transverse log-density gradients])

A fitted proposal can match the neighborhood of one mode and miss half the probability mass. We ask whether gradients far from that mode contain enough information to choose a better line of search. For two elliptical components of common shape, a family of planes contains the line joining their centers. This remains true in the local coordinates of the mixture Hessian. We use this fact in a bounded pilot and compare it with a random line under the same search limits. On a fresh transformation of ten separated Student mixtures, the guided search passed 30 of 30 checks and the random search passed 14. The public Frontier result was unchanged. One development failure illustrates the risk of trusting a local fit.

= A line that survives whitening

Let a positive density have the form
$ p(z) = f_1(q_1) + f_2(q_2), quad q_i = (z-c_i)^T A (z-c_i). $
The symmetric matrix $A$ is positive definite, $c_1 != c_2$, and the twice differentiable profiles have negative first derivatives. They absorb scales and mixture weights. Place the origin at a stationary point where the negative log Hessian is positive definite. Change coordinates so that $-nabla^2 log p(0) = I$. This transforms the common matrix by congruence. It need not become the identity.

*Proposition.* Let $w = c_2 - c_1$. For any unit vector $u$ and radius $r>0$, the score $g = nabla log p(r u)$ lies in $"span"(u,w)$. If $t = g - (u^T g)u$ is nonzero, the plane spanned by $u$ and $t$ contains $w$.

*Proof.* Write $d_i = f_i'(q_i(0))$ and $e_i = f_i''(q_i(0))$. Stationarity implies $d_1 c_1 + d_2 c_2 = 0$ after canceling $A$. Thus $c_i = k_i w$ for scalars $k_i$. Write $v = A w$. The log Hessian at the origin has no outer product of first derivatives because the total gradient vanishes. Differentiating twice gives
$ I = alpha A + beta v v^T, quad
  alpha = - (2 sum_i d_i) / p(0) > 0, quad
  beta = - (4 sum_i e_i k_i^2) / p(0). $
Applying this identity to $w$ yields $w = (alpha + beta v^T w)v$. Applying it to $u$ gives $alpha A u = u - beta (v^T u)v$. At $r u$ the score is a linear combination of $A u$ and $v$, hence of $u$ and $w$. Subtracting the radial projection leaves a multiple of $w - (u^T w)u$. A nonzero remainder therefore gives the stated plane. #h(1fr) $square$

The result describes an axis. The existence of two components does not ensure two modes. Even if two modes exist, a finite set of probes can miss all transverse signals.

*Scope of the calculation.* The Hessian argument extends the original spherical calculation and was derived after scoring. It assumes an exact stationary point and exact curvature. The implementation uses numerical ascent and finite differences. The linked Lean files check the expanded coordinate identities over rationals. They assume the differential identities and do not verify the numerical implementation.

#pagebreak()
#labeltext[02    /    FROM THE IDENTITY TO A SEARCH RULE]
= Combining the planes

For retained probes set $v_i = t_i / norm(t_i)$ and $P_i = u_i u_i^T + v_i v_i^T$. With positive weights $a_i$ summing to one, let $M = sum_i a_i P_i$. In the ideal model, $M w = w$. For any unit $x$,
$ 1 - x^T M x = sum_i a_i norm((I-P_i)x)^2. $
Thus the leading eigenspace is precisely the intersection of the planes. In two dimensions all informative projectors equal the identity. In any dimension a single plane is insufficient. Nearly coincident planes can make the leading direction unstable.

*An error bound conditional on the observed planes.* Write $h=w/norm(w)$ and let $hat(h)$ be a unit leading eigenvector of an empirical $M$, with second largest eigenvalue $lambda_2 < 1$. Expanding $h$ in an orthonormal eigenbasis and bounding the largest eigenvalue by one gives
$ (1-lambda_2)(1-(h^T hat(h))^2) <= sum_i a_i norm((I-P_i)h)^2. $
If $g_i = b_i h + s_i u_i + epsilon_i$ and $b_i != 0$, the corresponding norm on the right is at most $min(1, norm(epsilon_i)/abs(b_i))$, since $P_i$ fixes both the observed score and the probe direction. A weak signal can make the bound vacuous. The bound concerns a leading eigenvector. The implemented iteration can stop short of it or start orthogonal to it.

= A bounded pilot

After a single radial peak is fitted in dimensions 2 through 128, the pilot draws 16 unit directions at each of six radii from $sqrt(d)$ to $32 sqrt(d)$ in factors of two. It discards $r norm(t)$ below $10^(-7)$ and caps each remaining weight at 0.01 before normalization. Starting with the weighted sum of unit tangents, it applies the projector sum twelve times, normalizing between steps. A zero direction aborts the search.

Both workers compute that estimate. The control substitutes an independent random direction. Each scans 29 logarithmically spaced points on each half-line from $0.5 sqrt(d)$ to $64 sqrt(d)$. It starts unconstrained ascent from the point of largest log target minus log proposal on each side. Each ascent has at most 72 evaluations. A distinct peak triggers a new mixture fit and fresh log-ratio checks. The extra pilot costs at most $390 + 6d$ oracle calls, subject to the existing global budget.

The proposal uses a Gaussian or Student profile per fitted peak. The probability of choosing a component is proportional to the fitted peak height times the integral of its unit-height profile. As a result the selection factor cancels the component normalization, and the score is the log of the sum of the height-weighted profiles up to a common constant.

The sampler reverts to the parent if expansion fails. Otherwise it freezes the enlarged proposal before sampling. The independence Metropolis ratio uses the whole fitted mixture. This correction cannot guarantee that a missing mode will be visited within the draw budget. The search uses a separate random stream. The control and guided workers can terminate at different times.

#pagebreak()
#labeltext[03    /    PAIRED EXPERIMENT 010]
= Where the direction helped

Each block contains ten eight-dimensional Student mixtures with common shape. Eight cross a gap of 12 or 24, mass 0.2 or 0.5 on the first component and a translation placing either the midpoint or the first peak near the initial cloud. The degrees of freedom are 2.5 and 12. Two further cases use 2.5 for both components and equal weights near the first peak. Each block shares one affine map. We froze the workers before drawing the second map. The same three sampler seeds recur across cases.

#let pair(m) = (trial.development.separated.at(m), trial.validation.separated.at(m))
#let row(name, key) = ([#name], ..pair(key).map(n => [#n / 30]))
#figure(
  table(
    columns: (1.7fr, 1fr, 1fr), align: (left, right, right),
    stroke: none, inset: (x: 6pt, y: 3pt),
    fill: (_, y) => if y == 0 { ink.lighten(87%) } else if y == 3 { ink.lighten(93%) },
    table.header([*Worker*], [*Development*], [*Fresh map*]),
    ..row([Local tails (parent)], "local_tails"),
    ..row([Additional random line], "random_ray"),
    ..row([*Additional guided line*], "guided"),
    ..row([Cascade v0.3], "v03"),
    ..row([CmdStan NUTS, diagonal], "cmdstan"),
    ..row([CmdStan NUTS, dense], "cmdstan_dense"),
    ..row([nutpie], "nutpie"),
    ..row([Direct reference draws], "iid"),
  ),
  caption: [Separated-case passes by 15 seconds on one Colab CPU, including failures in the denominator. The reference generator knows the target law.],
)

For 600 draws we require absolute errors at most 0.08 for mass, 0.14 for within-component radial probabilities and 0.16 for coordinate sign frequencies. We assign points by posterior responsibilities. CmdStan 2.40 and nutpie 0.16.11 use one chain and 400 warmup iterations. These settings and timing conventions limit comparisons. Stronger multimodal baselines and independent replications remain necessary.

*Failure and cost.* The guided search retained every parent pass. It missed a half-mass component at gap 24 in development. All three workers accepted single-peak fits on that run. On the fresh map, the parent accepted a single peak in #trial.validation.accepted_single.first() of 30 runs. Guided search fitted two in all 30. Its median paired increase was 315 oracle calls. On six single-peak controls per block it spent 96 extra gradients each time and preserved the parent draws. The parent and guided worker each passed 6/6 inferred-scale Eight Schools runs and 14/18 public Frontier Standard runs. Both failed every public Student mixture run.

*What the comparison isolates.* Extra search recovered some misses even with a random direction. The advantage of guidance appeared on unequal tails. On the six equal-tail runs per block the random line already passed six in development and five on the fresh map. Each block contains only one transformation, so treating the 30 rows as independent replications would overstate the evidence.

*Context.* #link("https://arxiv.org/abs/math/0602238")[Ray and Lindsay] and #link("https://www.uni-marburg.de/de/fb12/kooperationen/stoch/hajo_holzmann/publikationen-pdfs/alexandrovich_holzmann_ray.pdf")[Alexandrovich, Holzmann and Ray] locate critical points via ridgelines. #link("https://proceedings.mlr.press/v51/sasaki16.html")[Sasaki, Niu and Sugiyama] use estimated log-density gradients for subspace recovery. #link("https://arxiv.org/abs/1103.3508")[Bornkamp] iteratively fits residual density. Here we probe a gradient oracle to infer an unknown search line. This limited comparison leaves priority open.

#text(size: 9pt)[#link(record)[Plan and records]  ·  #link(repo + "numenomics/tree/e0eaec3/crates/cascade-next")[Sampler]  ·  #link(repo + "apin/tree/87c994b/research/tails")[Evaluator]  ·  #link(repo + "pudding/tree/69ba8d6/lean/CascadeVNext")[Lean algebra]  ·  Internal working draft]
