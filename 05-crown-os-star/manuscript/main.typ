#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
  subtitle: "Finite-Time Exact Bayesian Inference via Backward Linear Bound Propagation",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Exact continuous Bayesian samplers such as OS\* and A\* sampling generate independent, identically distributed (i.i.d.) draws in finite time with zero burn-in and zero Markov chain bias. In practice, they stall above five to eight dimensions because interval-arithmetic upper bounds suffer from the dependency problem and ignore local gradients. We connect neural-network verification and exact Bayesian sampling by propagating certified linear upper and lower bounds backward through JAX computation graphs (`jaxpr`) using CROWN-style linear relaxation. On each axis-aligned cell of an adaptive partition, we absorb the linear upper bound analytically into a factorized Gaussian base distribution, yielding closed-form $O(d)$ tilted box integrals and exact truncated-normal proposals with Robert extreme-tail rejection. Pairing the interior partition with disjoint exterior tail slabs covers all of $RR^d$ with zero truncation bias. Because OS\* accepts from an explicit piecewise mixture envelope, it avoids the non-nested tilt trap that breaks Gumbel-coupled A\* sampling when child boxes adopt new linear tilts. To remove midpoint-tangent slack, rotated-coordinate interval inflation, and empty-corner splits, we introduce $alpha$-CROWN-OS\*: exact forward affine fusion before the first nonlinearity, sound two-sided tangent-point optimization ($d^* = l + sigma(alpha)(u - l) in [l, u]$) on both upper (`sign = +1`) and lower (`sign = -1`) bounds, and variance-weighted two-point splitting with clamped tilted-mean cut points on asymmetric multimodal and neural targets. Running the negated backward propagator produces a deterministic certified evidence enclosure $[log L_"tot", log U_"tot"]$ containing $log Z$. Across 249 benchmark runs and 890,880 checked proposals spanning 2D to 16D Bayesian logistic regression, a 4D multimodal Gaussian mixture likelihood, 4D Student-$t$ robust regression, and 7D single-hidden-layer tanh and ReLU Bayesian neural networks, every method records zero soundness violations. On 2D to 16D Bayesian logistic regression ($K = 128$), $alpha$-CROWN-OS\* with affine-fused orthogonal pre-whitening $Q in O(d)$ raises exact acceptance from 54.9% to 70.3% in 4D, 13.6% to 33.9% in 6D (2.50x), 11.7% to 24.6% in 8D (2.10x), 3.36% to 9.38% in 12D (2.79x), and 5.71% to 11.82% in 16D (2.07x; 12.58% at $K = 512$), while shrinking certified enclosure width at every dimension from 4D to 16D (59.9 vs. 97.6 nats in 16D at $K = 512$). IBP-OS\* collapses to 0.00% past 2D. On non-log-concave and neural targets, $alpha$-CROWN-OS\* raises 4D 2-Mode GMM acceptance to 26.42% (39.26% at $K = 512$) with 7.3x tighter enclosures (33.4 to 4.6 nats; 2.18 nats at $K = 512$), lifts 4D Student-$t$ acceptance to 0.86% at $K = 128$ (4.8x over CROWN-OS\*) and 8.60% at $K = 512$ (215x over IBP-OS\*, width 4.8 nats), and tightens certified enclosures by 14.5x on 7D tanh BNN (479.1 to 33.1 nats) and 3.7x on 7D ReLU BNN (494.6 to 133.2 nats).
  ],
  keywords: (
    "exact Bayesian sampling",
    "OS* algorithm",
    "CROWN linear bound propagation",
    "certified evidence enclosures",
    "truncated normal simulation",
  ),
  bib-path: "/05-crown-os-star/manuscript/references.bib",
)

#show table: set text(size: 8.5pt)
#show table: set par(justify: false)

= Introduction

Standard Bayesian inference relies on asymptotic Markov chain Monte Carlo methods such as the No-U-Turn Sampler (NUTS) @hoffman2014nuts. NUTS scales to high-dimensional smooth posteriors, but it produces correlated draws, carries no finite-time total-variation guarantee, can trap in isolated modes, and does not output deterministic bounds on the marginal likelihood $Z$. Finite-time exact samplers provide a stronger guarantee: every accepted draw is an independent sample from the exact target density $pi(x) = ptilde(x) / Z$ with zero burn-in and zero discretization bias.

Two general-purpose finite-time exact frameworks for continuous densities are the OS\* algorithm @dymetman2012osstar and A\* sampling @maddison2014astar. Both refine a piecewise upper-bounding envelope over a partitioned state space. Earlier exact samplers handle univariate log-concave or $T$-concave densities @gilks1992ars @hormann1995tdr @hormann2004automatic @martino2011generalization, require problem-specific Markov couplings or diffusion drift bounds @propp1996cftp @murdoch1998exact @kendall2004geometric @beskos2005exact @pollock2020scale, or use zeroth-order interval arithmetic over compact domains @moore1966interval @moore2009interval @sainudiin2013autovalidating. Zeroth-order interval bounds treat correlated appearances of the same variable as independent (the interval dependency problem @neumaier1990interval @kearfott1996rigorous) and flatten the local log-likelihood to a constant on every box, incurring an $O(exp(d w norm(nabla o)))$ volume penalty on boxes of width $w$.

Neural-network verification developed backward linear bound propagation, including CROWN @zhang2018crown, DeepPoly @singh2019abstract, `auto_LiRPA` @xu2020autolirpa, and $alpha,beta$-CROWN @xu2021fast @wang2021beta. Given a computation graph and an input hyperrectangle $B = [l, u]$, CROWN computes certified affine bounds $a_L^top x + c_L <= f(x) <= a_U^top x + c_U$ for all $x in B$ in a single backward pass. Linear relaxations preserve inter-variable dependencies through affine layers and reduce local approximation error on smooth functions from $O(w)$ to $O(w^2)$.

We connect these two fields in CROWN-OS\*, an automated finite-time exact sampler and certified evidence bounder for differentiable Bayesian models expressed as JAX computation graphs (`jaxpr`). Our contributions are:

1. *Automated backward linear bound propagation over Bayesian `jaxpr` graphs.* We trace an arbitrary differentiable log-likelihood $o(x)$ once into a flat `jaxpr` and propagate certified upper and lower linear bounds backward using exact `jax.vjp` transposes for affine primitives, sign-switched convex, concave, and S-shaped relaxations for unary primitives, and midpoint McCormick envelopes @mccormick1976computability for bilinear products and matrix multiplications.
2. *Closed-form piecewise-tilted Gaussian integration and exact unbounded tail coverage.* Absorbing the linear tilt $a_B^top x$ into a factorized Gaussian prior shifts only the coordinate means, keeping box integrals and exact sampling $O(d)$ closed form via stable log-CDF differences @maechler2012accurately and Robert extreme-tail rejection @robert1995simulation. Disjoint exterior tail slabs cover $RR^d without Omega_0$ with zero truncation bias.
3. *Sound two-sided $alpha$-CROWN tangent optimization, affine-fused forward bounds, and adaptive tilted-mean splitting.* We propagate exact symbolic affine forms $z_t(x) = A_t x + b_t$ before the first nonlinearity to remove $O(sqrt(d))$ forward IBP inflation under orthogonal pre-whitening $X (Q z)$. We prove that parameterizing tangent contact points as $d^* = l + sigma(alpha)(u - l) in [l, u]$ (and crossing ReLU slopes as $lambda = sigma(alpha) in [0, 1]$) preserves unconditional soundness for every $alpha in RR^(n_alpha)$ on both upper (`sign = +1`) and lower (`sign = -1`) passes. Finally, we pair variance-weighted two-point axis selection with clamped tilted-mean split points $m_j = clip(EE_(tilde(q)_k)[x_j], l_j + 0.2 w_j, u_j - 0.2 w_j)$ on asymmetric multimodal and BNN targets.
4. *Piecewise-tilted OS\* with monotonic volume shrinkage, certified evidence, and 16D scaling.* We prove that OS\* preserves finite-time exactness without requiring child envelopes to sit pointwise below parent envelopes, avoiding the non-nested tilt trap of Gumbel A\* sampling. Comparing fresh CROWN bounds against forward IBP bounds and inherited parent planes guarantees monotonic shrinkage of $log U_"tot"$ on every split, while a negated backward pass (`sign = -1`, optionally tightened with lower-bound $alpha$-CROWN) gives a deterministic enclosure $log L_"tot" <= log Z <= log U_"tot"$. We benchmark $alpha$-CROWN-OS\* against midpoint CROWN-OS\*, unrefined single-box CROWN, and IBP-OS\* across 2D to 16D logistic regression (up to $K = 512$), 4D multimodal GMM, 4D Student-$t$ robust regression, 7D tanh and ReLU BNNs, and correlated posteriors ($rho = 0.85$).

= Related work

Table-based comparisons in exact sampling separate methods along three axes: whether the bound construction is automated for arbitrary graphs, whether the proposal absorbs first-order slopes, and whether unbounded support is handled without truncation.

Adaptive Rejection Sampling (ARS) @gilks1992ars constructs piecewise-exponential envelopes from tangents to 1D log-concave densities. Transformed Density Rejection @hormann1995tdr @hormann2004automatic and Generalized ARS @martino2010generalized @martino2011generalization relax log-concavity to $T$-concave or multimodal 1D densities, yet remain univariate and enter multivariate models only inside Gibbs updates. Coupling From The Past (CFTP) @propp1996cftp @murdoch1998exact @kendall2004geometric and exact diffusion algorithms @beskos2005exact @pollock2020scale yield exact draws on continuous spaces when problem-specific monotonicity, minorization, or global drift bounds exist, which are unavailable for general differentiable graphs.

The Moore Rejection Sampler @sainudiin2013autovalidating automates exact rejection sampling via interval arithmetic @moore2009interval, producing validated enclosures on compact domains. Zeroth-order interval bounds suffer from the dependency problem and require compact truncation of unbounded priors. OS\* @dymetman2012osstar and A\* sampling @maddison2014astar generalize adaptive upper-bound sampling to multivariate spaces, and ADAPART @kuck2019approximating uses adaptive partitions for permanent approximation and partition-function bounds. None of these methods automate first-order linear bound propagation over differentiable computation graphs with analytically absorbed tilts.

In Bayesian evidence estimation, Nested Sampling @skilling2006nested estimates $log Z$ via stochastic likelihood-contour shrinkage, and SunBURST @wolfson2026sunburst accelerates evidence estimation with mode-centric Laplace integration. Neither produces finite-time exact i.i.d. draws from arbitrary non-Gaussian posteriors or deterministic certified enclosures $[log L_"tot", log U_"tot"]$.

In neural-network verification, Interval Bound Propagation (IBP) @gowal2018effectiveness propagates axis-aligned boxes in $O(1)$ overhead per forward pass, while CROWN @zhang2018crown, DeepPoly @singh2019abstract, and `auto_LiRPA` @xu2020autolirpa propagate linear relaxations backward through general computation graphs. Jia and Rinard @jia2021exploiting showed that floating-point rounding can break real-arithmetic verification bounds unless outward rounding or conservative padding is enforced. We apply this lesson directly in double precision (`float64`) with outward intercept padding and per-proposal soundness monitoring.

= Mathematical formulation and theory

== Target decomposition and unbounded $RR^d$ coverage

Consider an unnormalized posterior density on $RR^d$ factored into a tractable base log-density $i(x)$ and a differentiable log-likelihood computation graph $o(x)$:
$ ptilde(x) = exp(i(x) + o(x)), quad i(x) = sum_(j=1)^d i_j(x_j), quad Z = integral_(RR^d) ptilde(x) dif x. $ <eq:target>
We focus on a factorized Gaussian prior $i_j(x_j) = -(x_j - mu_(0,j))^2 / (2 sigma_(0,j)^2) - 1/2 log(2 pi sigma_(0,j)^2)$, so $exp(i(x)) = Normal(x; mu_0, diag(sigma_0^2))$. We assume a known global ceiling $M_"global" >= sup_(x in RR^d) o(x)$. This ceiling is automatic and equals $0$ (up to known normalizing constants) for standard log-likelihoods including Bernoulli, Categorical, Gaussian, and Student-$t$ regression.

Because CROWN bounds functions over compact hyperrectangles, exactness on $RR^d$ requires covering the exterior without truncation. We split $RR^d = Omega_0 union.sq Omega_"tail"$, where $Omega_0 = product_(j=1)^d [L_(0,j), U_(0,j)]$ is a wide core hyperrectangle (for example, $mu_0 plus.minus R sigma_0$ with $R in [5.5, 8]$). Inside $Omega_0$, we maintain a finite partition $cal(P) = {B_1, dots, B_K}$ of disjoint axis-aligned boxes $B_k = [l_k, u_k]$, each with a certified linear upper bound $o(x) <= a_k^top x + c_k$ on $B_k$. On $Omega_"tail"$, we apply the uniform bound $o(x) <= M_"global"$.

#proposition(title: "Exact Unbounded Coverage via Disjoint Tail Slabs")[
  Define the $d$ pairwise-disjoint exterior slabs
  $ S_j := (product_(m=1)^(j-1) [L_(0,m), U_(0,m)]) times (RR without [L_(0,j), U_(0,j)]) times RR^(d-j), quad j = 1, dots, d. $
  Then $Omega_"tail" = union.sq.big_(j=1)^d S_j$. Letting $p_m = integral_(L_(0,m))^(U_(0,m)) exp(i_m(t)) dif t$, each slab has exact base probability $PP_0(S_j) = (1 - p_j) product_(m=1)^(j-1) p_m$, the total exterior envelope mass is
  $ U(Omega_"tail") = exp(M_"global") (1 - product_(j=1)^d p_j), $
  and drawing $X ~ exp(i(x)) |_(Omega_"tail")$ requires $O(d)$ time with zero rejections at the slab level.
]

#proof[
  Every $x in RR^d without Omega_0$ has a unique smallest coordinate index $j^* in {1, dots, d}$ such that $x_(j^*) in.not [L_(0,j^*), U_(0,j^*)]$. By definition, $x in S_(j^*)$, and the sets $S_1, dots, S_d$ are pairwise disjoint. Because $exp(i(x))$ factorizes across coordinates, $PP_0(S_j) = (product_(m < j) p_m)(1 - p_j) product_(m > j) 1 = (1 - p_j) product_(m < j) p_m$. Summing the telescoping series gives $sum_(j=1)^d PP_0(S_j) = 1 - product_(j=1)^d p_j$. Integrating $exp(i(x) + M_"global")$ over $Omega_"tail"$ yields $U(Omega_"tail")$. Sampling selects $j^*$ from the categorical distribution proportional to $PP_0(S_j)$, draws $x_m$ truncated to $[L_(0,m), U_(0,m)]$ for $m < j^*$, draws $x_(j^*)$ from the two-sided exterior $( -infinity, L_(0,j^*) ) union ( U_(0,j^*), infinity )$, and draws $x_m ~ Normal(mu_(0,m), sigma_(0,m)^2)$ for $m > j^*$.
]

== Sign-switched backward CROWN propagation over `jaxpr` graphs

Let the traced `jaxpr` of $o(x)$ consist of topologically ordered nodes $z_0 = x, z_1, dots, z_L = o(x)$. Given a box $B = [l, u] subset RR^d$, propagation runs in two passes.

First, forward Interval Bound Propagation (IBP) computes certified elementwise intervals $z_t in [l^((t)), u^((t))]$ for $t = 1, dots, L$, with midpoint $m^((t)) = 1/2 (l^((t)) + u^((t)))$ and radius $r^((t)) = 1/2 (u^((t)) - l^((t))) >= 0$. For every purely affine subgraph reachable from the input $x$ before the first nonlinearity (for example, $X (mu_0 + sigma_0 dot.o (Q z))$ under orthogonal pre-whitening), we propagate the exact symbolic affine map $z_t(x) = A_t x + b_t$ via `jax.linearize` and evaluate exact box intervals $[A_t m_x + b_t - |A_t| r_x, A_t m_x + b_t + |A_t| r_x]$ (padded outward by $epsilon_"sound"$), eliminating the $O(sqrt(d))$ interval-dependency inflation of chained matrix products. Beyond the first nonlinearity, interval propagation is exact for monotone primitives, and midpoint-radius arithmetic gives $m_"out" = m_1 m_2$ and $r_"out" = r_1 |m_2| + |m_1| r_2 + r_1 r_2$ for bilinear `dot_general`$(A, B)$.

Second, backward linear accumulation maintains an affine upper bound on $s dot z_L$ for fixed sign $s in {+1, -1}$:
$ s dot z_L <= sum_v chevron.l Lambda_v, v chevron.r + c, $ <eq:invariant>
initialized at $Lambda_(z_L) = s$ and $c = 0$. Walking backward from $t = L$ down to $1$, we eliminate $z_t$ according to its primitive class:

- *Affine primitives* ($z_t = W z_"in" + b$, including `add`, `sub`, `neg`, `reduce_sum`, `broadcast_in_dim`, `reshape`, `squeeze`, `transpose`, `slice`, `concatenate`, and `dot_general`, `mul`, or `div` with at most one non-constant operand): evaluate $b = f(0)$ and exact adjoint $W^top Lambda_t$ via `jax.vjp` at zero, updating $Lambda_"in" <- Lambda_"in" + W^top Lambda_t$ and $c <- c + chevron.l Lambda_t, b chevron.r$.
- *Nonlinear unary primitives* ($z_t = phi(z_s)$ with sound elementwise linear bounds $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ on $[l^((s)), u^((s))]$): split $Lambda_t^+ = max(Lambda_t, 0)$ and $Lambda_t^- = min(Lambda_t, 0)$, and update
  $ Lambda_s <- Lambda_s + Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), quad c <- c + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r. $
- *Bilinear primitives* ($z_t = z_(s_1) dot.o z_(s_2)$ or bilinear `dot_general`$(z_(s_1), z_(s_2))$): using the identity $z_(s_1) z_(s_2) = z_(s_1) m_2 + m_1 z_(s_2) - m_1 m_2 + (z_(s_1) - m_1)(z_(s_2) - m_2)$ and $|(z_(s_1) - m_1)(z_(s_2) - m_2)| <= r_1 r_2$, apply the midpoint McCormick relaxation @mccormick1976computability:
  $ Lambda_(s_1) <- Lambda_(s_1) + Lambda_t dot.o m_2, quad Lambda_(s_2) <- Lambda_(s_2) + Lambda_t dot.o m_1, quad c <- c - chevron.l Lambda_t, m_1 dot.o m_2 chevron.r + chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r, $
  with the corresponding `jax.vjp` contractions for bilinear `dot_general`.

For convex primitives ($v^2$, $exp(v)$, $op("softplus")(v)$, $max(v, c)$), $overline(alpha) v + overline(beta)$ is the secant across $[l, u]$ and $underline(alpha) v + underline(beta)$ is the midpoint tangent (or optimal triangle lower slope for ReLU). For concave primitives ($log(v)$, $log(1+v)$, $sqrt(v)$), the upper bound is the midpoint tangent and the lower bound is the secant. For S-shaped $tanh(v)$ (convex on $v <= 0$, concave on $v >= 0$), a 20-step vectorized bisection finds the crossing tangent roots $t_U in [0, u]$ and $t_L in [l, 0]$, and clamps the interior extremum check to $[l, u]$ before setting the intercept to the exact maximum over endpoints and tangent point.

#theorem(title: "Soundness of Sign-Switched Backward CROWN Propagation")[
  Suppose every forward IBP interval satisfies $z_t(x) in [l^((t)), u^((t))]$ for all $x in B$, and every unary relaxation satisfies $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ for all $v in [l^((s)), u^((s))]$. Then at termination, the returned pair $(a_B, c_B) := (Lambda_(z_0), c)$ satisfies $o(x) <= a_B^top x + c_B$ for all $x in B$ when $s = +1$, and $o(x) >= -a_B^top x - c_B$ for all $x in B$ when $s = -1$.
]

#proof[
  We proceed by backward induction on $t = L, dots, 1$. At initialization, $s dot z_L = chevron.l Lambda_(z_L), z_L chevron.r + 0$, so @eq:invariant holds with equality. Assume @eq:invariant holds before processing equation $t$.
  (1) If equation $t$ is affine, $z_t = W z_"in" + b$, then $chevron.l Lambda_t, z_t chevron.r = chevron.l W^top Lambda_t, z_"in" chevron.r + chevron.l Lambda_t, b chevron.r$ identically.
  (2) If equation $t$ is unary $z_t = phi(z_s)$, then since $Lambda_t^+ >= 0$ and $Lambda_t^- <= 0$,
  $ chevron.l Lambda_t, phi(z_s) chevron.r = chevron.l Lambda_t^+, phi(z_s) chevron.r + chevron.l Lambda_t^-, phi(z_s) chevron.r <= chevron.l Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), z_s chevron.r + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r. $
  (3) If equation $t$ is bilinear $z_t = z_(s_1) dot.o z_(s_2)$, write $delta_i = z_(s_i) - m_i$ with $|delta_i| <= r_i$. Then $z_t = z_(s_1) dot.o m_2 + m_1 dot.o z_(s_2) - m_1 dot.o m_2 + delta_1 dot.o delta_2$, and $chevron.l Lambda_t, delta_1 dot.o delta_2 chevron.r <= chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r$. The identical argument holds entrywise for bilinear `dot_general` because $|delta_1 delta_2| <= r_1 r_2$ elementwise by the triangle inequality.
  After processing $t = 1$, only $z_0 = x$ remains in the active map, yielding $s dot o(x) <= a_B^top x + c_B$ for all $x in B$. Setting $s = +1$ gives $o(x) <= a_B^top x + c_B$; setting $s = -1$ gives $-o(x) <= a_B^top x + c_B$, i.e., $o(x) >= -a_B^top x - c_B$.
]

To guard against IEEE-754 rounding error @jia2021exploiting @singh2019abstract, we execute all bound propagation in `float64` and pad every unary relaxation intercept and the final accumulated intercept outward by $epsilon_"sound" (1 + |b|)$ with $epsilon_"sound" = 10^(-12)$.

== Sound $alpha$-CROWN tangent-point optimization

Standard CROWN fixes every tangent contact point at the interval midpoint $d^* = 1/2 (l + u)$ and every crossing ReLU lower slope at $II(u > -l)$. On wide or asymmetric boxes, the tilted Gaussian measure $tilde(q)_k$ often concentrates far from the midpoint of the IBP pre-activation interval $[l^((s)), u^((s))]$, leaving substantial relaxation slack on the heaviest cells that dominate $U_"tot"$.

Following $alpha$-CROWN @xu2021fast, we introduce an unconstrained parameter vector $alpha in RR^(n_alpha)$ collecting one scalar per element of every parameterized nonlinear primitive in the traced `jaxpr`:
- *Convex primitives* ($v^2$, $exp(v)$, $op("softplus")(v)$): set $d^* = l + sigma(alpha)(u - l) in [l, u]$ and take the lower tangent $underline(alpha) = phi'(d^*)$, $underline(beta) = phi(d^*) - phi'(d^*) d^*$.
- *Concave primitives* ($log(v)$, $log(1 + v)$, $sqrt(v)$): set $d^* = l + sigma(alpha)(u - l) in [l, u]$ and take the upper tangent $overline(alpha) = phi'(d^*)$, $overline(beta) = phi(d^*) - phi'(d^*) d^*$.
- *Crossing ReLU / $max(v, c)$* ($l < c < u$): set the lower slope to $underline(alpha) = sigma(alpha) in [0, 1]$ with $underline(beta) = c(1 - underline(alpha))$.
- *Non-crossing $tanh(v)$*: set $d^* = l + sigma(alpha)(u - l) in [l, u]$ for the upper tangent when $l >= 0$ (concave) and for the lower tangent when $u <= 0$ (convex), retaining exact bisection roots on crossing intervals.

#theorem(title: "Unconditional Soundness and Monotonicity of alpha-CROWN Tangent Optimization")[
  Let $(a_B(alpha), c_B(alpha))$ be the affine bound produced by backward CROWN propagation with parameter vector $alpha in RR^(n_alpha)$ and sign $s = +1$ on box $B = [l, u]$. Then:
  1. *Unconditional soundness:* For every $alpha in RR^(n_alpha)$ and every $x in B$, $o(x) <= a_B(alpha)^top x + c_B(alpha)$.
  2. *Monotonic tightening:* Let $(a_k^((0)), c_k^((0)))$ be any existing sound bound on $B_k$ with tilted log-mass $log U_k^((0))$, and let $alpha^((0)), dots, alpha^((T))$ be any finite sequence of projected gradient updates minimizing $J(alpha) := log U(B_k; a_B(alpha), c_B(alpha))$. Selecting $(a_k^*, c_k^*) = arg min_({(a_k^((0)), c_k^((0)))} union {(a_B(alpha^((t))), c_B(alpha^((t))))_(t=0)^T}) log U(B_k; a, c)$ preserves pointwise soundness and guarantees $log U(B_k; a_k^*, c_k^*) <= log U_k^((0))$.
]

#proof[
  (1) Because $sigma(alpha) in (0, 1)$, every contact point $d^* = l + sigma(alpha)(u - l)$ satisfies $d^* in [l, u]$. By convexity, any tangent $phi(d^*) + phi'(d^*)(v - d^*)$ lies pointwise below $phi(v)$ on $[l, u]$; by concavity, any tangent lies pointwise above $phi(v)$ on $[l, u]$. For crossing ReLU on $l < c < u$, any $lambda = sigma(alpha) in (0, 1)$ satisfies $c + lambda(v - c) <= max(v, c)$ because $v - c <= max(0, v - c)$ and $0 <= max(0, v - c)$. For $tanh$, $l >= 0$ lies strictly in the concave half-line and $u <= 0$ strictly in the convex half-line, and endpoint verification clamps the intercept outward. Thus every primitive relaxation satisfies the hypothesis of Theorem 1 for every $alpha in RR^(n_alpha)$, so backward induction yields $o(x) <= a_B(alpha)^top x + c_B(alpha)$ unconditionally.
  (2) Every candidate in the finite minimization set is pointwise sound on $B_k$ by part (1) and hypothesis, so the minimizer is sound and its tilted box log-mass cannot exceed $log U_k^((0))$.
]

Because $J(alpha)$ is smooth in $alpha$ through @eq:box-mass, we run $T = 6$ steps of projected Adam (clipping $alpha in [-6, 6]$) vectorized via `jax.vmap` over the top-$M$ heaviest boxes ($M = 24$) at dyadic refinement checkpoints ($K in {M, 2M, dots, K_"max"}$). Refreshing at dyadic checkpoints keeps the `vmap` batch size fixed at $M$ (zero extra XLA recompilation) while feeding tightened tilts into subsequent split decisions. Running the identical sound parameterization with negated output sign (`sign = -1`) maximizes the lower tilted box log-mass $log L(B_k; -a_B(alpha), -c_B(alpha))$ on the top-$M$ cells, tightening the deterministic certified enclosure $[log L_"tot", log U_"tot"]$ from both sides on non-log-concave and neural targets.

== Closed-form piecewise-tilted Gaussian integration and exact sampling

On each interior box $B_k = [l_k, u_k]$, we absorb the linear tilt $a_k^top x$ directly into the factorized Gaussian base:
$ overline(p)_k(x) := exp(i(x) + a_k^top x + c_k) >= ptilde(x), quad forall x in B_k. $
Completing the square per coordinate shifts only the mean to $tilde(mu)_(k,j) = mu_(0,j) + sigma_(0,j)^2 a_(k,j)$:
$ log U(B_k) = c_k + sum_(j=1)^d [ a_(k,j) mu_(0,j) + 1/2 sigma_(0,j)^2 a_(k,j)^2 + log(Phi(tilde(u)_(k,j)) - Phi(tilde(l)_(k,j))) ], $ <eq:box-mass>
where $tilde(l)_(k,j) = (l_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$ and $tilde(u)_(k,j) = (u_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$.

Evaluating $log(Phi(b) - Phi(a))$ naively suffers catastrophic cancellation when $a$ and $b$ lie in the same tail. We use a three-branch evaluation built on `log_ndtr` and Mächler's optimal two-branch `log1mexp` @maechler2012accurately (switching at $r = -log 2$):
1. Left tail ($b <= 0$): $log Phi(b) + op("log1mexp")(log Phi(a) - log Phi(b))$.
2. Right tail ($a >= 0$): $log Phi(-a) + op("log1mexp")(log Phi(-b) - log Phi(-a))$.
3. Bulk straddling zero ($a < 0 < b$): $log(1/2 (op("erf")(b / sqrt(2)) + op("erf")(-a / sqrt(2))))$, summing two positive terms.

Exact i.i.d. draws from the truncated normal $Normal(tilde(mu)_(k,j), sigma_(0,j)^2) |_[l_(k,j), u_(k,j)]$ use inverse-CDF sampling in the bulk ($a <= 5$ and $b >= -5$) and switch automatically to Robert's translated-exponential rejection sampler @robert1995simulation (with rate $lambda = max(a, 1)$ on $[a, b]$ and acceptance probability $exp(-1/2 (z - a)^2) >= 98%$ for $a >= 5$) in extreme tails where `ndtri` loses precision.

== Exactness of piecewise-tilted OS\*, monotonic shrinkage, and certified evidence

One structural difference separates OS\* @dymetman2012osstar from Gumbel-coupled A\* sampling @maddison2014astar under cell-specific linear tilts. Classical A\* sampling couples a global Gumbel process over a fixed base measure; refining a region $B$ into $B_L, B_R$ requires the child envelopes to stay pointwise below the parent envelope ($overline(p)_"child" (x) <= overline(p)_"parent" (x)$) to thin the underlying Poisson process validly. With CROWN tangents on concave functions, a child's midpoint tangent can slightly exceed the parent's tangent near the parent midpoint, breaking nestedness unless one takes pointwise minima of hyperplanes (which destroys closed-form Gaussian integration). Piecewise-tilted OS\* avoids this requirement.

#theorem(title: "Finite-Time Exactness Without Nested Child Envelopes")[
  Let $cal(P)_t = {B_1, dots, B_K}$ be any finite partition of $Omega_0$ with pointwise sound upper bounds $overline(p)_k (x) >= ptilde(x)$ on $B_k$, paired with the exterior envelope $overline(p)_"tail" (x) = exp(i(x) + M_"global") >= ptilde(x)$ on $Omega_"tail"$. Define the global mixture proposal $q_t (x) = overline(p)_t (x) / U_"tot" (cal(P)_t)$, where $U_"tot" (cal(P)_t) = sum_(k=1)^K U(B_k) + U(Omega_"tail")$. Draw $X ~ q_t$ and accept with probability $ptilde(X) / overline(p)_t (X)$. Then, conditional on acceptance, $X ~ pi(x) = ptilde(x) / Z$ exactly, independently of $cal(P)_t$, and regardless of whether child envelopes sit pointwise below parent envelopes.
]

#proof[
  Because $Omega_0 = union.sq.big_(k=1)^K B_k$ and $RR^d = Omega_0 union.sq Omega_"tail"$, the piecewise envelope $overline(p)_t (x)$ satisfies $overline(p)_t (x) >= ptilde(x)$ for every $x in RR^d$, so the acceptance probability $alpha_t (x) = ptilde(x) / overline(p)_t (x)$ lies in $[0, 1]$ everywhere. For any measurable set $A subset RR^d$,
  $ PP(X in A, "accept") = integral_A q_t (x) (ptilde(x) / overline(p)_t (x)) dif x = integral_A (overline(p)_t (x) / U_"tot" (cal(P)_t)) (ptilde(x) / overline(p)_t (x)) dif x = (1 / U_"tot" (cal(P)_t)) integral_A ptilde(x) dif x. $
  Setting $A = RR^d$ gives $PP("accept") = Z / U_"tot" (cal(P)_t)$. Dividing gives $PP(X in A | "accept") = (1 / Z) integral_A ptilde(x) dif x = pi(A)$, independent of $cal(P)_t$ and $t$.
]

To refine the partition, we iteratively select the box $k^* = arg max_k log U(B_k)$ with largest envelope mass. Standard gradient-gap splitting scores each axis by $(u_(k,j) - l_(k,j)) |a_(k,j) - partial_j o(hat(x)_k)|$ at a single clipped point $hat(x)_k = clip(tilde(mu)_k, l_k, u_k)$. This rule has two failure modes: it can waste splits on wide coordinates where the tilted Gaussian $tilde(q)_k$ places negligible probability mass (empty box corners), and it stalls at symmetric saddle points such as $theta = 0$ in Bayesian neural networks where $partial_j o(0) = 0$ for all hidden weights.

We resolve both issues with a *coordinate-tilted variance-weighted two-point split rule*. On box $B_k$, each coordinate of the tilted proposal $tilde(q)_(k,j) = Normal(tilde(mu)_(k,j), sigma_(0,j)^2) |_[l_(k,j), u_(k,j)]$ has exact closed-form mean and variance computable in log-space from $log p_j = log(Phi(tilde(u)_(k,j)) - Phi(tilde(l)_(k,j)))$:
$ EE_(tilde(q)_k)[x_j] = tilde(mu)_(k,j) + sigma_(0,j)(r_(l,j) - r_(u,j)), quad Var_(tilde(q)_k)(x_j) = sigma_(0,j)^2 [1 + tilde(l)_(k,j) r_(l,j) - tilde(u)_(k,j) r_(u,j) - (r_(l,j) - r_(u,j))^2], $ <eq:box-moments>
where $r_(l,j) = exp(log phi(tilde(l)_(k,j)) - log p_j)$ and $r_(u,j) = exp(log phi(tilde(u)_(k,j)) - log p_j)$ (with uniform fallback $(tilde(u) - tilde(l))^2 / 12$ for ultra-narrow intervals $tilde(u) - tilde(l) < 10^(-4)$). Letting $s_(k,j) = sqrt(Var_(tilde(q)_k)(x_j))$ and probing the symmetric pair $hat(x)_k^(plus.minus) = clip(EE_(tilde(q)_k)[x] plus.minus 1/2 s_k, l_k, u_k)$, we bisect along
$ j^* = arg max_(j in {1, dots, d}) [ w_"eff",j dot 1/2 (|a_(k,j) - partial_j o(hat(x)_k^+)| + |a_(k,j) - partial_j o(hat(x)_k^-)|) + 10^(-3) w_"eff",j / sigma_(0,j) ], $ <eq:var-split>
where $w_"eff",j = sqrt(Var_(tilde(q)_k)(x_j) (u_(k,j) - l_(k,j)))$ is the geometric mean of tilted probability spread and geometric box width. The factor $w_"eff",j$ has units of length, vanishes on empty box corners ($Var_(tilde(q)_k)(x_j) -> 0$), still prioritizes shrinking wide cells where quadratic relaxation error scales as $O(w^2)$, and the two-point probe detects both first-order slope mismatch and second-order curvature at symmetric saddle points.

Once axis $j^*$ is selected, we support two split-point placements: geometric midpoint $m_(j^*) = 1/2 (l_(k,j^*) + u_(k,j^*))$ and the *clamped tilted-mean split point*
$ m_(j^*) = clip(EE_(tilde(q)_k)[x_(j^*)], l_(k,j^*) + 0.2 w_(k,j^*), u_(k,j^*) - 0.2 w_(k,j^*)), $ <eq:tilted-cut>
where $w_(k,j^*) = u_(k,j^*) - l_(k,j^*)$. The two cut points reflect a geometric trade-off: on symmetric, curvature-dominated unimodal boxes (such as rotated logistic regression and Student-$t$ regression), geometric midpoint minimizes $max(w_L^2, w_R^2) = 0.25 w^2$ and worst-case quadratic relaxation error across both children; on asymmetric multimodal and BNN boxes where $tilde(q)_k$ concentrates off-center inside a wide box, @eq:tilted-cut bisects probability mass directly and isolates low-mass tail volume in a single split.

#proposition(title: "Monotonic Volume Shrinkage and CROWN-IBP Selection")[
  When splitting $B_k = B_L union.sq B_R$, compute on each child $B_c in {B_L, B_R}$ the fresh CROWN bound $(a_"cr", c_"cr")$, the free forward IBP constant bound $(0, c_"ibp")$, and the inherited parent bound $(a_k, c_k)$, and select the bound minimizing $log U(B_c)$. Then every child bound is pointwise sound and $U_"tot"(cal(P)_(t+1)) <= U_"tot"(cal(P)_t)$ on every split.
]

#proof[
  Both $(a_"cr", c_"cr")$ and $(0, c_"ibp")$ are sound on $B_c$ by Theorem 1 and forward IBP soundness. Because $B_c subset B_k$, the parent bound $(a_k, c_k)$ also remains sound on $B_c$. Hence the minimum-mass selection is sound. Moreover, $U_"sel"(B_L) + U_"sel"(B_R) <= U_"parent"(B_L) + U_"parent"(B_R) = U(B_k)$ by additivity of the integral of $overline(p)_k$ over $B_L union.sq B_R = B_k$. All other boxes and $Omega_"tail"$ are unchanged, so $U_"tot"(cal(P)_(t+1)) <= U_"tot"(cal(P)_t)$.
]

#theorem(title: "Certified Deterministic Evidence Enclosures")[
  For any partition $cal(P) = {B_1, dots, B_K}$ of $Omega_0$, run backward CROWN propagation with $s = -1$ on each box $B_k$ to obtain $(a_(k,"neg"), c_(k,"neg"))$ satisfying $o(x) >= (-a_(k,"neg"))^top x - c_(k,"neg")$ on $B_k$, and let $L(B_k)$ be the larger of the resulting tilted lower box mass and the IBP lower box mass. Setting $L_"tot" = sum_(k=1)^K L(B_k)$ gives the deterministic certified enclosure
  $ log L_"tot" <= log Z <= log U_"tot". $
]

#proof[
  By Theorem 1 with $s = -1$, $exp(i(x) - a_(k,"neg")^top x - c_(k,"neg")) <= ptilde(x)$ on $B_k$, and likewise for the IBP lower constant, so $L(B_k) <= integral_(B_k) ptilde(x) dif x$. Summing over $k = 1, dots, K$ and noting $integral_(Omega_"tail") ptilde(x) dif x >= 0$ yields $L_"tot" <= integral_(Omega_0) ptilde(x) dif x <= Z$. The upper inequality $Z <= U_"tot"$ follows directly from pointwise soundness of the upper envelope on $Omega_0 union.sq Omega_"tail" = RR^d$.
]

== Pre-whitening orthogonal rotation $Q in O(d)$

Axis-aligned hyperrectangles wrap poorly around strongly correlated posteriors. When the prior is factorized Gaussian, standardizing $y = (x - mu_0) / sigma_0$ yields the rotationally invariant base $Normal(0, I_d)$. A brief preliminary damped-Newton probe locates an approximate mode $hat(y)$ and eigendecomposes the negative log-posterior Hessian at $hat(y)$ to produce a frozen orthogonal matrix $Q in O(d)$.

#proposition(title: "Exactness Under Frozen Orthogonal Pre-Whitening")[
  Let $Q in O(d)$ be any fixed orthogonal matrix ($Q^top Q = I_d$), and define $o_"rot"(z) := o(mu_0 + sigma_0 dot.o (Q z))$. Running CROWN-OS\* on target $exp(-1/2 norm(z)^2 - d/2 log(2 pi) + o_"rot"(z))$ and mapping accepted draws back via $x = mu_0 + sigma_0 dot.o (Q z)$ yields exact i.i.d. samples from $pi(x)$ with identical normalizing constant $Z$.
]

#proof[
  Under the change of variables $x = T(z) = mu_0 + sigma_0 dot.o (Q z)$, the Jacobian determinant is $|det(diag(sigma_0) Q)| = product_(j=1)^d sigma_(0,j)$ since $|det Q| = 1$. Meanwhile, $norm(z)^2 = norm(Q z)^2 = sum_(j=1)^d ((x_j - mu_(0,j)) / sigma_(0,j))^2$, so $Normal(z; 0, I_d) dif z = Normal(x; mu_0, diag(sigma_0^2)) dif x$. Because $Q$ is frozen before any CROWN bounds or random draws occur, the transformed density has exact marginal likelihood $Z$ and pushing forward accepted $z$-draws via $T$ recovers $pi(x)$ exactly.
]

#algorithm(title: "alpha-CROWN-Accelerated Piecewise-Tilted OS*")[
  1. *Input:* Differentiable `o_fn`, factorized Gaussian prior $(mu_0, sigma_0)$, global ceiling $M_"global"$, box budget $K$, core radius $R$, tangent optimization batch size $M$ and steps $T$, proposal batch size $N$.
  2. *Optional pre-whitening:* For unimodal or correlated targets, compute frozen $Q in O(d)$ via damped Newton Hessian eigendecomposition and set $o_"rot"(z) = o(mu_0 + sigma_0 dot.o (Q z))$.
  3. *Trace once:* Compile `jaxpr` of `o_fn` into parameterized forward IBP + backward $alpha$-CROWN bounder `(l, u, alpha, sign) -> (a, c, c_ibp)`.
  4. *Initialize:* Set $Omega_0 = [mu_0 - R sigma_0, mu_0 + R sigma_0]$, compute $log U(Omega_"tail")$, and bound root box $B_1 = Omega_0$ by taking the tighter of CROWN and IBP.
  5. *Refine:* For $t = 1, dots, K - 1$: select $k^* = arg max_k log U(B_k)$, split $B_(k^*)$ along the variance-weighted two-point axis $j^*$ (@eq:var-split) at the midpoint or clamped tilted mean (@eq:tilted-cut), and on each child select $arg min {"CROWN", "IBP", "parent"}$ by @eq:box-mass. At dyadic checkpoints $K_"cur" in {M, 2M, dots, K}$, run $T$ projected Adam steps optimizing $alpha$ on the top-$M$ heaviest boxes, keeping the tighter bound on every box (Theorem 2).
  6. *Certify lower bound:* Run `sign = -1` across all $K$ boxes (plus $T$-step lower-bound $alpha$-CROWN on the top-$M$ cells for non-log-concave/neural models) to obtain $[log L_"tot", log U_"tot"]$.
  7. *Sample:* Draw $N$ box indices from $softmax(log U(B_1), dots, log U(B_K), log U(Omega_"tail"))$, sample tilted truncated normals (or exterior slabs), verify $o(x) <= overline(o)(x) + 10^(-9)$ on every proposal, and accept when $log u <= o(x) - overline(o)(x)$.
]

= Experimental evaluation

All experiments run in `float64` JAX (v0.12.1) on CPU. Across all four experiments, we evaluate 249 runs totaling 890,880 proposals and assert zero soundness violations (`o(x) <= log_env(x) + 1e-9`) on every proposal. We compare four methods: *$alpha$-CROWN-OS\** (dyadic 6-step $alpha$-CROWN tangent optimization on the top-$M = 24$ heaviest boxes, variance-weighted two-point splitting, affine-fused pre-whitening $Q$ on unimodal logistic regression, and clamped tilted-mean splitting plus lower-bound `sign = -1` $alpha$-CROWN on multimodal and BNN targets), *CROWN-OS\** (standard midpoint tangents with gradient-gap splitting and monotonic shrinkage), *Unrefined CROWN-OS\** (single root box $K = 1$), and *IBP-OS\** (zeroth-order piecewise-constant interval arithmetic with the same partitioner and exact tail slabs).

== Dimensional scaling on Bayesian logistic regression (2D to 16D)

We construct Bayesian logistic regression posteriors with $N = 24$ observations, standard normal design scaled by $1 / sqrt(d)$, $Normal(0, I_d)$ prior, $M_"global" = 0$, core radius $R = 6$, and $K = 128$ boxes across $d in {2, 4, 6, 8, 10, 12, 16}$ (plus $K = 512$ at $d = 16$; 3 independent sampling seeds of 4,096 proposals each). For $alpha$-CROWN-OS\*, we use $M = 24$, $T = 6$, variance-weighted two-point splitting, and frozen orthogonal pre-whitening $Q$ with exact forward affine fusion.

#figure(
  image("../results/figures/fig1_scaling_logreg.svg", width: 98%),
  caption: [Dimensional scaling on Bayesian logistic regression ($d in {2, 4, 6, 8, 10, 12, 16}$, $K = 128$). Left: exact i.i.d. acceptance rate (%). Right: certified deterministic evidence enclosure width ($log U_"tot" - log L_"tot"$, nats). With affine-fused pre-whitening $Q$, $alpha$-CROWN-OS\* raises exact acceptance (reaching 11.82% in 16D at $K = 128$ and 12.58% at $K = 512$) and tightens certified evidence enclosures at every dimension from 4D to 16D, whereas IBP-OS\* collapses to 0.00% above 2D.],
) <fig:scaling>

#figure(
  include "../results/tables/table_scaling.typ",
  caption: [Dimensional scaling summary on 2D to 16D Bayesian logistic regression (mean across 3 seeds, 4,096 proposals per seed, $K = 128$ for 2D to 16D plus $K = 512$ at 16D; $K = 1$ for Unrefined CROWN-OS\*). Soundness violations equal zero on every run.],
) <tab:scaling>

As shown in @fig:scaling and @tab:scaling, standard CROWN-OS\* achieves 86.43% exact acceptance in 2D and 54.87% in 4D, declining to 11.72% in 8D, 3.36% in 12D, and 5.71% in 16D ($K = 128$). IBP-OS\* collapses to 0.00% past 2D due to the interval dependency problem in $y_n (X_n^top x) - op("softplus")(X_n^top x)$.

With exact affine-fused pre-whitening $Q$, $alpha$-CROWN-OS\* improves both exact acceptance and certified enclosure width at every dimension $d >= 4$: from 54.87% to 70.31% in 4D (width 2.46 to 1.66 nats), 13.57% to 33.89% in 6D (2.50x; width 11.17 to 7.81 nats), 11.72% to 24.62% in 8D (2.10x; width 24.12 to 21.08 nats), 8.91% to 11.08% in 10D (width 63.41 to 49.00 nats), 3.36% to 9.38% in 12D (2.79x; width 74.49 to 55.09 nats), and 5.71% to 11.82% in 16D (2.07x; width 114.74 to 77.42 nats). Scaling the box budget to $K = 512$ in 16D raises $alpha$-CROWN-OS\* to 12.58% exact acceptance (2.11x over CROWN-OS\* at 5.96%) and shrinks the 16D certified evidence enclosure to 59.89 nats ($[-75.02, -15.14]$, vs. 97.59 nats for CROWN-OS\* and 549.67 nats for IBP-OS\*). Exact forward affine fusion removes the $O(sqrt(d))$ rotated-IBP lower-bound degradation: in 12D, $log L_"tot"$ improves from $-266.54$ (unfused $X (Q z)$) to $-68.85$ (affine-fused), beating axis-aligned CROWN-OS\* ($-87.24$).

== Non-log-concave and nonlinear benchmarks

To test primitives beyond concave logistic regression, we evaluate four non-log-concave and nonlinear targets (without single-mode rotation $Q$, since multimodal and BNN targets are not unimodal):
- *2-Mode GMM Likelihood (4D):* $o(x) = log(0.4 exp(-norm(x - c_1)^2 / (2 s^2)) + 0.6 exp(-norm(x - c_2)^2 / (2 s^2)))$ with $s = 0.85$ and exact analytical $log Z = -3.2852$, exercising `integer_pow`, `exp`, and `log`.
- *Student-$t$ Robust Regression (4D, $nu = 3$):* $N = 20$ observations including 3 severe outliers, exercising `integer_pow` and `log1p`.
- *Single-Hidden-Layer tanh BNN (7D):* 1 input, 2 tanh hidden units, 1 output ($W_1 in RR^(1 times 2), b_1 in RR^2, W_2 in RR^2, b_2 in RR$) on $N = 12$ observations, exercising bilinear `dot_general` ($h W_2$) and S-shaped `tanh`.
- *Single-Hidden-Layer ReLU BNN (7D):* identical architecture with `max(0, z)` activations, exercising bilinear `dot_general` and triangle ReLU relaxations with learnable crossing slopes.

#figure(
  include "../results/tables/table_model_zoo.typ",
  caption: [Non-log-concave and nonlinear benchmarks ($K = 128$ for 4D GMM, $K = 128$ and $K = 512$ for 4D Student-$t$, $K = 256$ for 7D BNNs; 3 seeds of 4,096 proposals each; two-sided $alpha$-CROWN with $M = 24, T = 6$ and clamped tilted-mean splitting on GMM and BNNs). Every method achieves zero soundness violations, and every certified interval on 2-Mode GMM encloses the exact analytical $log Z = -3.2852$.],
) <tab:nonlogconcave>

@tab:nonlogconcave shows the gains on non-log-concave and nonlinear posteriors from combining two-sided $alpha$-CROWN (`sign = +1` and `sign = -1`), variance-weighted two-point splitting, and clamped tilted-mean split points (@eq:tilted-cut). On 4D 2-Mode GMM ($K = 128$), every certified enclosure contains the exact analytical $log Z = -3.2852$. Switching from midpoint to clamped tilted-mean splitting with lower-bound $alpha$-CROWN raises exact acceptance to 26.42% (vs. 25.42% for standard CROWN-OS\*) and shrinks certified enclosure width by 7.3x from 33.4 nats ($[-35.3, -1.89]$) to 4.6 nats ($[-6.5, -1.91]$).

On 4D Student-$t$ robust regression, $alpha$-CROWN-OS\* raises exact acceptance by 4.8x at $K = 128$ (0.18% to 0.86%, shrinking width from 19.3 to 14.2 nats while IBP-OS\* accepts zero draws) and reaches 8.60% exact acceptance at $K = 512$ (215x over IBP-OS\* at 0.04%, enclosure width 4.8 nats, $[-22.9, -18.09]$). On the 7D BNNs ($K = 256$), the variance-weighted two-point probe escapes the origin saddle point ($(partial o) / (partial W_1) = (partial o) / (partial b_1) = (partial o) / (partial W_2) = 0$ at $theta = 0$). Clamped tilted-mean splitting and lower-bound $alpha$-CROWN shrink certified enclosure width by 14.5x on the 7D tanh BNN (479.1 to 33.1 nats, acceptance 0.94% to 1.04%) and by 3.7x on the 7D ReLU BNN (494.6 to 133.2 nats, pushing $log U_"tot"$ below the trivial prior bound from $-0.01$ to $-0.12$).

== Certified evidence enclosure convergence

We track the deterministic enclosure width $log U_"tot" - log L_"tot"$ across $K in {1, 4, 16, 64, 128, 256, 512}$ on 4D logistic regression, 4D Student-$t$ regression, and 4D 2-Mode GMM without pre-whitening $Q$ (@fig:conv).

#figure(
  image("../results/figures/fig2_enclosure_convergence.svg", width: 98%),
  caption: [Deterministic certified evidence enclosure width ($log U_"tot" - log L_"tot"$, nats, log10 scale) vs. box count $K in {1, 4, 16, 64, 128, 256, 512}$. $alpha$-CROWN-OS\* strictly outperforms both standard CROWN-OS\* and IBP-OS\* at $K = 512$ on every target: 0.98 vs. 1.30 nats (4D logistic regression), 4.79 vs. 5.03 nats (4D Student-$t$), and 2.18 vs. 10.88 nats (4D 2-Mode GMM).],
) <fig:conv>

At $K = 512$, axis-aligned $alpha$-CROWN-OS\* outperforms both standard CROWN-OS\* and IBP-OS\* on all three targets. On 4D logistic regression, exact acceptance reaches 78.08% (vs. 67.14% for CROWN-OS\*) and certified width drops below one nat to 0.98 nats ($[-17.17, -16.18]$, vs. 1.30 nats for CROWN-OS\* and 78.64 nats for IBP-OS\*). On 4D Student-$t$ regression, exact acceptance reaches 8.54% (vs. 7.18% for CROWN-OS\* and 0.05% for IBP-OS\*) with enclosure width 4.79 nats (vs. 5.03 and 19.18 nats). On 4D 2-Mode GMM, exact acceptance climbs to 39.26% (vs. 29.74%) while certified enclosure width drops by 5.0x from 10.88 nats to 2.18 nats ($[-4.54, -2.36]$, bracketing exact $log Z = -3.2852$).

== Pre-whitening rotation $Q$ and $alpha$-CROWN ablation on correlated posteriors

To test axis-aligned wrapping mitigation under strong posterior correlation, we evaluate correlated Bayesian logistic regression ($N = 32$, AR(1) feature covariance $Sigma_(i j) = 0.85^(|i-j|)$, $sigma_0 = 1.2$, $K = 128$) at $d in {4, 6, 8}$ across IBP-OS\*, axis-aligned CROWN-OS\*, rotated CROWN-OS\* ($Q in O(d)$), and rotated $alpha$-CROWN-OS\*.

#figure(
  image("../results/figures/fig3_prewhitening_ablation.svg", width: 96%),
  caption: [Pre-whitening orthogonal rotation $Q in O(d)$ and $alpha$-CROWN ablation on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$). Rotating into principal posterior curvature with affine-fused forward bounds raises acceptance by 1.5x to 3.3x over axis-aligned CROWN-OS\* while also tightening certified enclosure width at every dimension and preserving zero soundness violations.],
) <fig:prewhiten>

#figure(
  include "../results/tables/table_prewhitening.typ",
  caption: [Pre-whitening rotation $Q$ and $alpha$-CROWN ablation on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$, 3 seeds of 4,096 proposals).],
) <tab:prewhiten>

@fig:prewhiten and @tab:prewhiten show the gains from affine-fused orthogonal pre-whitening and $alpha$-CROWN tangent optimization. Relative to axis-aligned CROWN-OS\*, rotated $alpha$-CROWN-OS\* raises exact acceptance from 8.50% to 13.96% in 4D (1.64x), 1.48% to 2.22% in 6D (1.50x), and 0.22% to 0.73% in 8D (3.32x, outperforming midpoint rotated CROWN-OS\* at 0.68%). Exact forward affine fusion removes the lower-bound rotation penalty: rotated $alpha$-CROWN-OS\* shrinks certified evidence enclosure width relative to axis-aligned CROWN-OS\* at all three dimensions, by 2.52x in 4D (9.13 to 3.62 nats), 1.72x in 6D (16.84 to 9.79 nats), and 1.46x in 8D (32.40 to 22.19 nats). IBP-OS\* stays at 0.00% across all three dimensions. Single-mode Hessian rotation $Q$ applies only to unimodal targets; on multimodal targets such as 2-Mode GMM, a local Hessian at one mode misaligns the axes of other modes.

== Reference comparison against BlackJAX NUTS, Adaptive SMC, and `posteriordb`

To place $alpha$-CROWN-OS\* alongside standard asymptotic inference, we compare it against BlackJAX window-adapted NUTS @hoffman2014nuts (4 chains, 300 to 400 warmup steps, 400 to 500 draws per chain) and BlackJAX adaptive tempered SMC (512 particles, isotropic Gaussian base, 5 random-walk Metropolis steps per temperature) on five benchmarks from above (`logreg_4d`, `logreg_12d`, `gmm_4d_2mode`, `student_t_4d`, and `bnn_7d_tanh`) plus the 6D `posteriordb` `blr` model (Bayesian linear regression with a non-conjugate half-normal prior on $sigma$). For `blr`, we apply the exact QR standardization $beta = hat(beta)_"OLS" + sigma R^(-1) u$ with Jacobian determinant $sigma^5 / |det R|$ before running $alpha$-CROWN-OS\* ($K = 64$); this smooth bijection preserves both the target posterior and $log Z$ exactly. NUTS and SMC run directly on the unconstrained `posteriordb` target.

#figure(
  include "../results/tables/table_sota_posteriordb.typ",
  caption: [Comparison of $alpha$-CROWN-OS\* (4,096 proposals; $K = 128$ on 4D/12D LogReg and 4D GMM, $K = 256$ on 4D Student-$t$ and 7D tanh BNN, $K = 64$ on `posteriordb` `blr`) against BlackJAX window-adapted NUTS and BlackJAX adaptive tempered SMC. ESS / $n$ reports exact accepted i.i.d. draws for $alpha$-CROWN-OS\*, minimum chain ESS for NUTS, and particle count for SMC. Diagnostics report acceptance rate, mode-1 weight $m_1$ on 2-Mode GMM (true $0.40$), maximum standardized mean error $z$ against `posteriordb` reference moments on `blr`, Gelman-Rubin $hat(R)$, and soundness violations.],
) <tab:sota>

@tab:sota shows the trade-off between asymptotic throughput and finite-time guarantees. On smooth 12D logistic regression, 4D Student-$t$, and the 7D tanh BNN, BlackJAX NUTS achieves higher ESS in less wall time (2,616 min ESS in 3.2 s vs. 354 exact draws in 7.4 s in 12D; 570 in 6.1 s vs. 40 in 12.2 s on the 7D BNN), but produces dependent chains without marginal likelihood bounds. Adaptive SMC supplies a fast stochastic estimate $log hat(Z)$ without deterministic lower or upper bounds; its point estimates sit inside our certified enclosures on the five synthetic benchmarks, though they differ from $alpha$-CROWN-OS\*'s unbiased $log hat(Z)$ by 1.35 nats in 12D ($-14.86$ vs. $-16.21$) and 0.24 nats on 2-Mode GMM ($-3.05$ vs. exact $-3.25$). On 2-Mode GMM, $alpha$-CROWN-OS\* draws 1,027 exact i.i.d. samples with mode-1 fraction $0.41$ (exact $0.40$) and certified enclosure $[-6.48, -1.91]$, whereas NUTS drops to 264 min ESS with $hat(R) = 1.02$ and mode-1 fraction $0.46$ due to slow inter-mode mixing.

On the 6D `posteriordb` `blr` model, $alpha$-CROWN-OS\* reaches 98.7% exact acceptance (4,042 i.i.d. draws in 9.9 s), certifies $log Z in [-195.69, -195.65]$ (width 0.047 nats), and records zero soundness violations. Scored against the `posteriordb` reference moments, its maximum standardized mean error across all six parameters is $0.032 sigma$ (maximum relative SD error 1.5%), compared with $0.083 sigma$ (3.1% relative SD error, 262 min ESS in 3.6 s) for NUTS. Default isotropic-base SMC fails on the unstandardized `blr` coordinates ($213.3 sigma$ mean error, $log hat(Z) = -453.00$) because the posterior scale of $beta$ ($approx 10^(-3)$) is three orders of magnitude narrower than the prior scale ($10$).

= Discussion and limitations

Axis-aligned partitioning scales exponentially in the worst case with dimension $d$. Linear tilting reduces local error from $O(w)$ to $O(w^2)$, and combining sound two-sided $alpha$-CROWN tangent optimization, variance-weighted two-point splitting, exact forward affine fusion, and orthogonal pre-whitening $Q$ extends exact CPU sampling to 11.82% acceptance in 16D logistic regression at $K = 128$ (12.58% at $K = 512$, width 59.89 nats) and 8.60% at $K = 512$ on non-log-concave 4D Student-$t$ regression. Pushing past 20D requires GPU-batched splitting ($K >= 4,096$) or non-axis-aligned polytope sampling via minimax tilting @botev2017normal. For 100D+ smooth unimodal models where asymptotic MCMC suffices, NUTS @hoffman2014nuts is much faster; $alpha$-CROWN-OS\* targets moderate-dimensional settings ($d <= 16$ to $20$) where exact i.i.d. draws, guaranteed mode discovery, or certified $log Z$ bounds are required.

In multi-layer BNNs, variance-weighted two-point splitting, clamped tilted-mean cuts, and lower-bound $alpha$-CROWN escape the origin saddle point and shrink certified enclosure widths by 3.7x to 14.5x, but exact acceptance rates at $K = 256$ remain around 0.1% to 1.0% because bilinear matrix products ($h W_2$) incur midpoint McCormick error proportional to $r_1 r_2$ on 7D boxes of width $> 1$. Parameterizing the McCormick facet interpolation weights alongside unary $alpha$ parameters and adding branch-and-bound split constraints ($beta$-CROWN @wang2021beta) is a direct way to tighten BNN upper envelopes further.

Unbounded $RR^d$ coverage requires a valid global ceiling $M_"global"$ on $o(x)$ outside $Omega_0$. While $M_"global" = 0$ holds automatically for standard log-likelihoods, custom unnormalized energies require an analytical tail bound. Our implementation guards against IEEE-754 rounding @jia2021exploiting via `float64` arithmetic, three-branch `log1mexp` @maechler2012accurately, and outward intercept padding ($10^(-12)$), verified with zero violations across 890,880 proposals; formal directed-rounding interval arithmetic @rump1999intlab would turn this empirical check into a hardware-level proof.

= Conclusion

Propagating linear relaxations backward through `jaxpr` computation graphs and absorbing the resulting tilts into factorized Gaussian bases turns OS\* into an automated, finite-time exact Bayesian sampler on unbounded $RR^d$. By avoiding the non-nested tilt trap of Gumbel A\* sampling, pairing interior refinement with disjoint exterior tail slabs, fusing purely affine forward subgraphs under orthogonal pre-whitening $Q$, optimizing upper and lower tangent contact points with sound $alpha$-CROWN updates, and guiding splits with variance-weighted two-point probes and clamped tilted-mean cuts, $alpha$-CROWN-OS\* extends exact i.i.d. sampling to 16D logistic regression (12.58% acceptance at $K = 512$, 2.11x over standard CROWN-OS\*). It achieves 8.60% acceptance on 4D Student-$t$ regression ($K = 512$), 39.26% acceptance and 2.18-nat enclosure width on 4D 2-Mode GMM ($K = 512$), and up to 14.5x tighter certified evidence enclosures on 7D BNNs, with zero soundness violations across 890,880 checked proposals.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
