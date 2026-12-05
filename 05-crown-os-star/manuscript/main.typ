#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
  subtitle: "Tier 0 Finite-Time Exact Bayesian Inference via Backward Linear Bound Propagation",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Project #109",
      email: "research@numenomics.org",
    ),
  ),
  venue: "Working Preprint",
  abstract: [
    Exact continuous Bayesian samplers such as OS\* and A\* sampling generate independent, identically distributed (i.i.d.) draws in finite time with zero burn-in and zero Markov chain bias. In practice, these methods stall above five to eight dimensions because interval-arithmetic upper bounds suffer from the dependency problem and ignore local gradients. We bridge neural-network verification and exact Bayesian sampling by propagating certified linear upper and lower bounds backward through JAX computation graphs (`jaxpr`) using CROWN-style linear relaxation. On each axis-aligned cell of an adaptive partition, we absorb the linear upper bound analytically into a factorized Gaussian base distribution, yielding closed-form $O(d)$ tilted box integrals and exact truncated-normal proposals with Robert extreme-tail rejection. Pairing the interior partition with disjoint exterior tail slabs covers all of $RR^d$ with zero truncation bias. Because OS\* accepts from an explicit piecewise mixture envelope, it avoids the non-nested tilt trap that breaks Gumbel-coupled A\* sampling when child boxes adopt new linear tilts. Running the same backward propagator with negated output sign produces a deterministic certified evidence enclosure $[log L_"tot", log U_"tot"]$ containing $log Z$. Across 153 benchmark runs and 552,960 checked proposals spanning 2D to 12D Bayesian logistic regression, a 4D multimodal Gaussian mixture likelihood, 4D Student-$t$ robust regression, and 7D single-hidden-layer tanh and ReLU Bayesian neural networks, CROWN-OS\* records zero soundness violations. On Bayesian logistic regression, CROWN-OS\* sustains exact acceptance rates from 86.4% (2D) to 3.4% (12D), while interval-arithmetic IBP-OS\* collapses to 0.00% past 2D. On strongly correlated posteriors ($rho = 0.85$), an orthogonal pre-whitening rotation $Q in O(d)$ increases exact acceptance rates by 1.5x to 3.1x while preserving unit Jacobian exactness.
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

= Introduction

Standard Bayesian inference relies on asymptotic Markov chain Monte Carlo methods such as the No-U-Turn Sampler (NUTS) @hoffman2014nuts. NUTS scales to high-dimensional smooth posteriors, yet it produces correlated draws, carries no finite-time total-variation guarantee, can trap in isolated modes, and does not output deterministic bounds on the marginal likelihood $Z$. Finite-time exact samplers occupy a different inferential class (Tier 0): every accepted draw is an independent sample from the exact target density $pi(x) = ptilde(x) / Z$ with zero burn-in and zero discretization bias.

Two general-purpose Tier 0 frameworks for continuous densities are the OS\* algorithm @dymetman2012osstar and A\* sampling @maddison2014astar. Both refine a piecewise upper-bounding envelope over a partitioned state space. Earlier exact samplers either handle univariate log-concave or $T$-concave densities @gilks1992ars @hormann1995tdr @hormann2004automatic @martino2011generalization, require problem-specific Markov couplings or diffusion drift bounds @propp1996cftp @murdoch1998exact @kendall2004geometric @beskos2005exact @pollock2020scale, or rely on zeroth-order interval arithmetic over compact domains @moore1966interval @moore2009interval @sainudiin2013autovalidating. Zeroth-order interval bounds treat correlated appearances of the same variable as independent (the interval dependency problem @neumaier1990interval @kearfott1996rigorous) and collapse the local log-likelihood to a flat constant on every box, incurring an $O(exp(d w norm(nabla o)))$ volume penalty on boxes of width $w$.

Meanwhile, neural-network verification developed backward linear bound propagation, notably CROWN @zhang2018crown, DeepPoly @singh2019abstract, `auto_LiRPA` @xu2020autolirpa, and $alpha,beta$-CROWN @xu2021fast @wang2021beta. Given a computation graph and an input hyperrectangle $B = [l, u]$, CROWN computes certified affine bounds $a_L^top x + c_L <= f(x) <= a_U^top x + c_U$ for all $x in B$ in a single backward pass. Linear relaxations preserve inter-variable dependencies through affine layers and reduce local approximation error on smooth functions from first-order $O(w)$ to second-order $O(w^2)$.

We connect these two fields in CROWN-OS\*, an automated Tier 0 exact sampler and certified evidence bounding method for differentiable Bayesian models expressed as JAX computation graphs (`jaxpr`). Our contributions are:

1. *Automated backward linear bound propagation over Bayesian `jaxpr` graphs.* We trace an arbitrary differentiable log-likelihood $o(x)$ once into a flat `jaxpr` and propagate certified upper and lower linear bounds backward using exact `jax.vjp` transposes for all affine primitives, sign-switched convex, concave, and S-shaped relaxations for unary primitives, and midpoint McCormick envelopes @mccormick1976computability for bilinear products and matrix multiplications.
2. *Closed-form piecewise-tilted Gaussian integration and exact unbounded tail coverage.* Absorbing the linear tilt $a_B^top x$ into a factorized Gaussian prior shifts only the coordinate means, keeping box integrals and exact sampling $O(d)$ closed form via numerically stable log-CDF differences @maechler2012accurately and Robert extreme-tail rejection @robert1995simulation. Disjoint exterior tail slabs cover $RR^d without Omega_0$ with zero truncation bias.
3. *Piecewise-tilted OS\* with monotonic volume shrinkage and certified evidence enclosures.* We prove that OS\* preserves Tier 0 exactness without requiring child envelopes to sit pointwise below parent envelopes, bypassing the non-nested tilt trap of Gumbel A\* sampling. Comparing fresh CROWN bounds against free forward IBP bounds and inherited parent planes enforces monotonic shrinkage of $log U_"tot"$ on every split, while a negated backward pass (`sign = -1`) yields a deterministic lower bound $log L_"tot" <= log Z <= log U_"tot"$.
4. *Empirical scaling, pre-whitening ablation, and honest boundary analysis.* We benchmark CROWN-OS\* against interval-arithmetic IBP-OS\* and unrefined single-box CROWN across 2D to 12D Bayesian logistic regression, a 4D multimodal Gaussian mixture likelihood, 4D Student-$t$ robust regression, and 7D tanh and ReLU Bayesian neural networks, and evaluate orthogonal pre-whitening $Q in O(d)$ on correlated posteriors ($rho = 0.85$).

= Related work

Table-based comparisons in exact sampling separate methods along three axes: whether the bound construction is automated for arbitrary graphs, whether the proposal absorbs first-order slopes, and whether unbounded support is handled without truncation.

Adaptive Rejection Sampling (ARS) @gilks1992ars constructs piecewise-exponential envelopes from tangents to 1D log-concave densities. Transformed Density Rejection @hormann1995tdr @hormann2004automatic and Generalized ARS @martino2010generalized @martino2011generalization relax log-concavity to $T$-concave or multimodal 1D densities, yet remain univariate and enter multivariate models only inside Gibbs updates. Coupling From The Past (CFTP) @propp1996cftp @murdoch1998exact @kendall2004geometric and exact diffusion algorithms @beskos2005exact @pollock2020scale yield exact draws on continuous spaces when problem-specific monotonicity, minorization, or global drift bounds exist, which are unavailable for general differentiable graphs.

The Moore Rejection Sampler @sainudiin2013autovalidating automates exact rejection sampling via interval arithmetic @moore2009interval, producing validated enclosures on compact domains. However, zeroth-order interval bounds suffer from the dependency problem and require compact truncation of unbounded priors. OS\* @dymetman2012osstar and A\* sampling @maddison2014astar generalize adaptive upper-bound sampling to multivariate spaces, and ADAPART @kuck2019approximating uses adaptive partitions for permanent approximation and partition-function bounds. None of these methods automate first-order linear bound propagation over differentiable computation graphs with analytically absorbed tilts.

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

First, forward Interval Bound Propagation (IBP) computes certified elementwise intervals $z_t in [l^((t)), u^((t))]$ for $t = 1, dots, L$, with midpoint $m^((t)) = 1/2 (l^((t)) + u^((t)))$ and radius $r^((t)) = 1/2 (u^((t)) - l^((t))) >= 0$. For affine and monotone primitives, interval propagation is exact. For matrix products `dot_general`$(A, B)$, midpoint-radius arithmetic gives $m_"out" = m_1 m_2$ and $r_"out" = r_1 |m_2| + |m_1| r_2 + r_1 r_2$.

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

== Tier 0 exactness of piecewise-tilted OS\*, monotonic shrinkage, and certified evidence

One structural difference separates OS\* @dymetman2012osstar from Gumbel-coupled A\* sampling @maddison2014astar under cell-specific linear tilts. Classical A\* sampling couples a global Gumbel process over a fixed base measure; refining a region $B$ into $B_L, B_R$ requires the child envelopes to stay pointwise below the parent envelope ($overline(p)_"child"(x) <= overline(p)_"parent"(x)$) to thin the underlying Poisson process validly. With CROWN tangents on concave functions, a child's midpoint tangent can slightly exceed the parent's tangent near the parent midpoint, breaking nestedness unless one takes pointwise minima of hyperplanes (which destroys closed-form Gaussian integration). Piecewise-tilted OS\* avoids this trap altogether.

#theorem(title: "Tier 0 Exactness Without Nested Child Envelopes")[
  Let $cal(P)_t = {B_1, dots, B_K}$ be any finite partition of $Omega_0$ with pointwise sound upper bounds $overline(p)_k(x) >= ptilde(x)$ on $B_k$, paired with the exterior envelope $overline(p)_"tail"(x) = exp(i(x) + M_"global") >= ptilde(x)$ on $Omega_"tail"$. Define the global mixture proposal $q_t(x) = overline(p)_t(x) / U_"tot"(cal(P)_t)$, where $U_"tot"(cal(P)_t) = sum_(k=1)^K U(B_k) + U(Omega_"tail")$. Draw $X ~ q_t$ and accept with probability $ptilde(X) / overline(p)_t(X)$. Then, conditional on acceptance, $X ~ pi(x) = ptilde(x) / Z$ exactly, independently of $cal(P)_t$, and regardless of whether child envelopes sit pointwise below parent envelopes.
]

#proof[
  Because $Omega_0 = union.sq.big_(k=1)^K B_k$ and $RR^d = Omega_0 union.sq Omega_"tail"$, the piecewise envelope $overline(p)_t(x)$ satisfies $overline(p)_t(x) >= ptilde(x)$ for every $x in RR^d$, so the acceptance probability $alpha_t(x) = ptilde(x) / overline(p)_t(x)$ lies in $[0, 1]$ everywhere. For any measurable set $A subset RR^d$,
  $ PP(X in A, "accept") = integral_A q_t(x) (ptilde(x) / overline(p)_t(x)) dif x = integral_A (overline(p)_t(x) / U_"tot"(cal(P)_t)) (ptilde(x) / overline(p)_t(x)) dif x = (1 / U_"tot"(cal(P)_t)) integral_A ptilde(x) dif x. $
  Setting $A = RR^d$ gives $PP("accept") = Z / U_"tot"(cal(P)_t)$. Dividing gives $PP(X in A | "accept") = (1 / Z) integral_A ptilde(x) dif x = pi(A)$, independent of $cal(P)_t$ and $t$.
]

To refine the partition, we iteratively select the box $k^* = arg max_k log U(B_k)$ with largest envelope mass, probe the tilted box center $hat(x)_k = clip(mu_0 + sigma_0^2 a_k, l_k, u_k)$, and bisect along the coordinate maximizing the weighted gradient-gap heuristic:
$ j^* = arg max_(j in {1, dots, d}) [ (u_(k,j) - l_(k,j)) |a_(k,j) - partial_j o(hat(x)_k)| + 10^(-3) (u_(k,j) - l_(k,j)) / sigma_(0,j) ]. $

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

Axis-aligned hyperrectangles wrap poorly around strongly correlated posteriors. When the prior is factorized Gaussian, standardizing $y = (x - mu_0) / sigma_0$ yields the rotationally invariant base $Normal(0, I_d)$. A brief Stage 0 damped-Newton probe locates an approximate mode $hat(y)$ and eigendecomposes the negative log-posterior Hessian at $hat(y)$ to produce a frozen orthogonal matrix $Q in O(d)$.

#proposition(title: "Exactness Under Frozen Orthogonal Pre-Whitening")[
  Let $Q in O(d)$ be any fixed orthogonal matrix ($Q^top Q = I_d$), and define $o_"rot"(z) := o(mu_0 + sigma_0 dot.o (Q z))$. Running CROWN-OS\* on target $exp(-1/2 norm(z)^2 - d/2 log(2 pi) + o_"rot"(z))$ and mapping accepted draws back via $x = mu_0 + sigma_0 dot.o (Q z)$ yields exact i.i.d. samples from $pi(x)$ with identical normalizing constant $Z$.
]

#proof[
  Under the change of variables $x = T(z) = mu_0 + sigma_0 dot.o (Q z)$, the Jacobian determinant is $|det(diag(sigma_0) Q)| = product_(j=1)^d sigma_(0,j)$ since $|det Q| = 1$. Meanwhile, $norm(z)^2 = norm(Q z)^2 = sum_(j=1)^d ((x_j - mu_(0,j)) / sigma_(0,j))^2$, so $Normal(z; 0, I_d) dif z = Normal(x; mu_0, diag(sigma_0^2)) dif x$. Because $Q$ is frozen before any CROWN bounds or random draws occur, the transformed density has exact marginal likelihood $Z$ and pushing forward accepted $z$-draws via $T$ recovers $pi(x)$ exactly.
]

#algorithm(title: "CROWN-Accelerated Piecewise-Tilted OS*")[
  1. *Input:* Differentiable `o_fn`, factorized Gaussian prior $(mu_0, sigma_0)$, global ceiling $M_"global"$, box budget $K$, core radius $R$, proposal batch size $N$.
  2. *Trace once:* Compile `jaxpr` of `o_fn` into forward IBP + backward CROWN bounder `(l, u, sign) -> (a, c, c_ibp)`.
  3. *Initialize:* Set $Omega_0 = [mu_0 - R sigma_0, mu_0 + R sigma_0]$, compute $log U(Omega_"tail")$, and bound root box $B_1 = Omega_0$ by taking the tighter of CROWN and IBP.
  4. *Refine:* For $t = 1, dots, K - 1$: select $k^* = arg max_k log U(B_k)$, bisect $B_(k^*)$ along the max gradient-gap axis $j^*$, and on each child select $arg min {"CROWN", "IBP", "parent"}$ by @eq:box-mass.
  5. *Certify lower bound:* Run `sign = -1` across all $K$ boxes to obtain $[log L_"tot", log U_"tot"]$.
  6. *Sample:* Draw $N$ box indices from $softmax(log U(B_1), dots, log U(B_K), log U(Omega_"tail"))$, sample tilted truncated normals (or exterior slabs), verify $o(x) <= overline(o)(x) + 10^(-9)$ on every proposal, and accept when $log u <= o(x) - overline(o)(x)$.
]

= Experimental evaluation

All experiments run in `float64` JAX (v0.12.1) on CPU. Across all four experiments, we evaluate 153 runs totaling 552,960 proposals and assert zero soundness violations (`o(x) <= log_env(x) + 1e-9`) on every proposal. We compare three methods: *CROWN-OS\** (piecewise-tilted backward linear bounds with CROWN-IBP and monotonic shrinkage), *Unrefined CROWN-OS\** (single root box $K = 1$), and *IBP-OS\** (zeroth-order piecewise-constant interval arithmetic with the same partitioner and exact tail slabs).

== Dimensional scaling on Bayesian logistic regression (2D to 12D)

We construct Bayesian logistic regression posteriors with $N = 24$ observations, standard normal design scaled by $1 / sqrt(d)$, $Normal(0, I_d)$ prior, $M_"global" = 0$, core radius $R = 6$, and $K = 128$ boxes across $d in {2, 4, 6, 8, 10, 12}$ (3 independent sampling seeds of 4,096 proposals each).

#figure(
  image("../results/figures/fig1_scaling_logreg.svg", width: 98%),
  caption: [Dimensional scaling on Bayesian logistic regression ($d in {2, 4, 6, 8, 10, 12}$, $K = 128$). Left: exact i.i.d. acceptance rate (%). Right: certified deterministic evidence enclosure width ($log U_"tot" - log L_"tot"$, nats). CROWN-OS\* maintains usable acceptance rates through 12D, whereas interval-arithmetic IBP-OS\* collapses to 0.00% above 2D.],
) <fig:scaling>

#figure(
  include "../results/tables/table_scaling.typ",
  caption: [Dimensional scaling summary on 2D to 12D Bayesian logistic regression (mean across 3 seeds, 4,096 proposals per seed, $K = 128$ for CROWN-OS\* and IBP-OS\*, $K = 1$ for Unrefined CROWN-OS\*). Soundness violations equal zero on every run.],
) <tab:scaling>

As shown in @fig:scaling and @tab:scaling, CROWN-OS\* achieves 86.43% exact acceptance in 2D (1,062 exact i.i.d. draws/sec, certified enclosure width 0.21 nats) and 54.87% in 4D (width 2.46 nats), remaining at 8.91% in 10D and 3.36% in 12D (59.2 exact draws/sec). In contrast, IBP-OS\* records only 0.06% acceptance in 2D and collapses to 0.00% (zero accepted draws out of 12,288 proposals) at every dimension from 4D to 12D. The reason is the interval dependency problem: in $y_n (X_n^top x) - op("softplus")(X_n^top x)$, forward IBP bounds $y_n (X_n^top x)$ and $-op("softplus")(X_n^top x)$ separately, pushing $log U_"tot"$ to $+37.68$ in 4D and $+155.84$ in 12D even though $o(x) <= 0$ everywhere. Backward CROWN cancels the linear dependence through the graph and absorbs the resulting tilt into the Gaussian prior.

== Non-log-concave and nonlinear model zoo

To test primitives beyond concave logistic regression, we evaluate four non-log-concave and nonlinear targets:
- *2-Mode GMM Likelihood (4D):* $o(x) = log(0.4 exp(-norm(x - c_1)^2 / (2 s^2)) + 0.6 exp(-norm(x - c_2)^2 / (2 s^2)))$ with $s = 0.85$ and exact analytical $log Z = -3.2852$, exercising `integer_pow`, `exp`, and `log`.
- *Student-$t$ Robust Regression (4D, $nu = 3$):* $N = 20$ observations including 3 severe outliers, exercising `integer_pow` and `log1p`.
- *Single-Hidden-Layer tanh BNN (7D):* 1 input, 2 tanh hidden units, 1 output ($W_1 in RR^(1 times 2), b_1 in RR^2, W_2 in RR^2, b_2 in RR$) on $N = 12$ observations, exercising bilinear `dot_general` ($h W_2$) and S-shaped `tanh`.
- *Single-Hidden-Layer ReLU BNN (7D):* identical architecture with `max(0, z)` activations, exercising bilinear `dot_general` and triangle ReLU relaxations.

#figure(
  include "../results/tables/table_model_zoo.typ",
  caption: [Non-log-concave and nonlinear model zoo ($K = 128$ for 4D targets, $K = 256$ for 7D BNNs; 3 seeds of 4,096 proposals each). Every method achieves zero soundness violations, and every certified interval on 2-Mode GMM encloses the exact analytical $log Z = -3.2852$.],
) <tab:zoo>

@tab:zoo highlights where linear relaxations help most and where they meet their limits. On 4D Student-$t$ robust regression, CROWN-OS\* accepts exact draws at $K = 128$ (0.18%, climbing to 2.29% at $K = 256$ in @fig:conv) with half the enclosure width of IBP-OS\* (19.3 vs. 38.3 nats), while IBP-OS\* accepts zero draws at $K = 128$. On 4D 2-Mode GMM, the exact analytical evidence $log Z = -3.2852$ sits strictly inside the certified enclosure $[-35.30, -1.89]$, and the unbiased OS\* estimate is $-3.26$. Because `exp(q)` over wide negative intervals $[-60, 0]$ has a loose convex secant, our CROWN-IBP selector automatically falls back to the tighter constant bound on wide cells, matching IBP-OS\* at 25.42% acceptance without losing soundness. On the 7D tanh and ReLU BNNs, CROWN-OS\* achieves exact i.i.d. sampling with zero soundness violations and tighter lower bounds than IBP-OS\* (reducing ReLU enclosure width from 619.0 to 494.6 nats, and from 14,904.7 nats unrefined), yet acceptance rates remain below 1% due to bilinear McCormick looseness across $h W_2$ in 7D.

== Certified evidence enclosure convergence

We track the deterministic enclosure width $log U_"tot" - log L_"tot"$ across $K in {1, 4, 16, 64, 128, 256}$ on 4D logistic regression, 4D Student-$t$ regression, and 4D 2-Mode GMM (@fig:conv).

#figure(
  image("../results/figures/fig2_enclosure_convergence.svg", width: 98%),
  caption: [Deterministic certified evidence enclosure width ($log U_"tot" - log L_"tot"$, nats, log10 scale) vs. box count $K in {1, 4, 16, 64, 128, 256}$. On 4D logistic regression, CROWN-OS\* tightens the enclosure from 78.24 nats ($K = 1$) to 1.82 nats ($K = 256$, 61.1% acceptance), while IBP-OS\* stays at 102.14 nats (0.00% acceptance).],
) <fig:conv>

On 4D logistic regression, CROWN-OS\* shrinks the certified enclosure width by 43x (from 78.24 nats at $K = 1$ to 1.82 nats at $K = 256$) while exact acceptance climbs monotonically from 10.35% to 61.08%. On 4D Student-$t$ regression, CROWN-OS\* shrinks the width from 125.67 to 8.68 nats (2.29% acceptance at $K = 256$), compared to 28.44 nats (0.05% acceptance) for IBP-OS\*.

== Pre-whitening rotation $Q$ ablation on correlated posteriors

To test axis-aligned wrapping mitigation, we evaluate correlated Bayesian logistic regression ($N = 32$, AR(1) feature covariance $Sigma_(i j) = 0.85^(|i-j|)$, $sigma_0 = 1.2$, $K = 128$) at $d in {4, 6, 8}$ with and without the frozen orthogonal pre-whitening rotation $Q in O(d)$ from Proposition 3.

#figure(
  image("../results/figures/fig3_prewhitening_ablation.svg", width: 94%),
  caption: [Pre-whitening orthogonal rotation $Q in O(d)$ ablation on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$). Aligning axis-aligned splits with principal posterior curvature increases exact acceptance rates by 1.72x (4D), 1.49x (6D), and 3.09x (8D) while preserving zero soundness violations.],
) <fig:prewhiten>

#figure(
  include "../results/tables/table_prewhitening.typ",
  caption: [Pre-whitening rotation $Q$ ablation on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$, 3 seeds of 4,096 proposals).],
) <tab:prewhiten>

@fig:prewhiten and @tab:prewhiten show consistent gains in exact sampling efficiency: pre-whitening raises acceptance rates from 8.50% to 14.60% in 4D (1.72x), from 1.48% to 2.20% in 6D (1.49x), and from 0.22% to 0.68% in 8D (3.09x, increasing throughput from 5.4 to 15.4 exact draws/sec). IBP-OS\* remains at 0.00% across all three dimensions. We also observe an informative trade-off: rotating by $Q$ tightens the upper envelope $log U_"tot"$ and acceptance rate, while widening the certified lower bound $log L_"tot"$ because multiplying $X$ by dense $Q$ widens the forward IBP pre-activation intervals used in the `sign = -1` pass.

= Discussion and limitations

CROWN-OS\* provides Tier 0 finite-time exact i.i.d. draws and deterministic evidence enclosures for arbitrary differentiable computation graphs, yet its scope has clear mathematical boundaries that we state plainly.

Axis-aligned partitioning scales exponentially in the worst case with dimension $d$. Linear tilting reduces local error from $O(w)$ to $O(w^2)$, extending practical exact sampling from 2D to 4D (interval arithmetic) up to 8D to 12D on smooth posteriors with only $K = 128$ boxes on CPU. Pushing past 15D to 20D requires GPU-batched splitting ($K >= 4,096$), $alpha$-CROWN tangent optimization on high-mass boxes @xu2021fast, or non-axis-aligned polytope sampling via minimax tilting @botev2017normal. For 100D+ smooth unimodal models where asymptotic MCMC suffices, NUTS @hoffman2014nuts remains far faster; CROWN-OS\* targets moderate-dimensional settings ($d <= 15$) where exact i.i.d. draws, guaranteed mode discovery, or certified $log Z$ bounds are required.

In multi-layer BNNs, bilinear matrix products ($h W_2$) incur midpoint McCormick error proportional to $r_1 r_2$, and exponential compositions (`exp` inside `logsumexp`) produce loose secants on wide boxes. Combining CROWN-IBP selection with tighter $alpha$-CROWN slopes or branch-and-bound split constraints ($beta$-CROWN @wang2021beta) is a direct path to tightening BNN envelopes.

Unbounded $RR^d$ coverage requires a valid global ceiling $M_"global"$ on $o(x)$ outside $Omega_0$. While $M_"global" = 0$ holds automatically for standard log-likelihoods, custom unnormalized energies require an analytical tail domination bound. Finally, our implementation guards against IEEE-754 rounding @jia2021exploiting via `float64` arithmetic, three-branch `log1mexp` @maechler2012accurately, and outward intercept padding ($10^(-12)$), verified with zero violations across 552,960 proposals; formal directed-rounding interval arithmetic @rump1999intlab would convert this empirical guarantee into a hardware-level proof.

= Conclusion

Propagating linear relaxations backward through `jaxpr` computation graphs and absorbing the resulting tilts into factorized Gaussian bases turns OS\* into an automated, finite-time exact Bayesian sampler on unbounded $RR^d$. By avoiding the non-nested tilt trap of Gumbel A\* sampling, pairing interior refinement with disjoint exterior tail slabs, and running a negated backward pass for deterministic lower bounds, CROWN-OS\* delivers exact i.i.d. draws and certified evidence enclosures $[log L_"tot", log U_"tot"]$ with zero soundness violations across 552,960 checked proposals.
