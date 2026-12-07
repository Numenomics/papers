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
    Continuous exact samplers such as OS\* and A\* sampling draw independent posterior samples in finite time without burn-in, yet stall when zeroth-order interval bounds discard local slopes or dimension grows. We introduce CROWN-OS\*, which propagates linear upper and lower bounds backward through differentiable log-likelihood computation graphs and absorbs each cell's tilt analytically into a factorized Gaussian prior. This yields $O(d)$ tilted box integrals, local-coordinate truncated-normal proposals, and disjoint exterior tail slabs covering $RR^d$ without truncation. In static piecewise-tilted OS\*, child boxes adopt cell-specific tilts directly without nested envelopes, while pairing double-precision partition search with outward-rounded floating-point verification certifies deterministic evidence enclosures without heuristic padding. On general benchmarks up to $d = 16$, orthogonal pre-whitening, affine fusion, and variance-weighted splitting reach 12.83% acceptance on 16D logistic regression ($K = 512$), and QR standardization yields 98.6% acceptance and a 0.0469-nat enclosure on 6D Bayesian linear regression. Structured extensions reach higher dimensions and non-Gaussian priors: active-subspace decomposition attains 81.2% acceptance and a 2.47-nat certified enclosure on 100D low-rank Gaussian-process classification, 1D-factorized integration handles Laplace and Student-$t$ priors, and sparse-hub factorization certifies hierarchical models up to $d = 502$.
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

Two general-purpose finite-time exact frameworks for continuous densities are the OS\* algorithm @dymetman2012osstar and A\* sampling @maddison2014astar, both of which refine a piecewise upper-bounding envelope over a partitioned state space. Earlier exact samplers handle univariate log-concave or $T$-concave densities @gilks1992ars @hormann1995tdr @hormann2004automatic @martino2011generalization, require problem-specific Markov couplings or diffusion drift bounds @propp1996cftp @murdoch1998exact @kendall2004geometric @beskos2005exact @pollock2020scale, or use zeroth-order interval arithmetic over compact domains @moore1966interval @moore2009interval @sainudiin2013autovalidating. Zeroth-order interval bounds suffer from the interval dependency problem @neumaier1990interval @kearfott1996rigorous and flatten the local log-likelihood to a constant on every box, incurring an $O(exp(d w norm(nabla o)))$ volume penalty on boxes of width $w$.

Neural-network verification developed backward linear bound propagation, including CROWN @zhang2018crown, DeepPoly @singh2019abstract, auto_LiRPA @xu2020autolirpa, and $alpha,beta$-CROWN @xu2021fast @wang2021beta. Given a computation graph and an input box $B = [l, u]$, CROWN computes affine bounds $a_L^top x + c_L <= f(x) <= a_U^top x + c_U$ on $B$ in a single backward pass, preserving inter-variable dependencies through affine layers and reducing local approximation error from $O(w)$ to $O(w^2)$ on smooth, kink-free subgraphs with bounded curvature.

We connect these two fields in CROWN-OS\*, a finite-time sampler and deterministic evidence bounder. Automated backward linear bound propagation covers general differentiable targets up to $d = 16$, paired with an outward-rounded IEEE-754 binary64 evidence verifier. Three structured pipelines extend the method to higher dimensions and non-Gaussian priors. Our contributions are:

1. _Automated backward CROWN-OS\* with piecewise-tilted Gaussian integration ($d <= 16$)._ We trace a log-likelihood $o(x)$ into a flat computation graph, propagate sign-switched linear bounds backward through affine, nonlinear unary, and bilinear primitives @mccormick1976computability, absorb each cell's tilt $a_k^top x$ into a factorized Gaussian prior in $O(d)$ time @maechler2012accurately @robert1995simulation, and cover $RR^d$ without truncation via disjoint exterior tail slabs.
2. _Affine-fused pre-whitening, two-sided $alpha$-CROWN, and variance-weighted splitting._ Symbolic affine fusion eliminates $O(sqrt(d))$ forward IBP inflation under orthogonal pre-whitening $Q in O(d)$. Sound $alpha$-CROWN tangent optimization @xu2021fast tightens both upper and lower bounds, paired with variance-weighted two-point axis selection and clamped tilted-mean cuts.
3. _Outward-rounded IEEE-754 binary64 evidence enclosures._ A standalone NumPy verifier re-certifies fixed partitions and 100D active-subspace decompositions without heuristic intercept padding, avoiding FPU state mutation and external error-function inaccuracies @rump1999intlab.
4. _Structured high-dimensional and non-Gaussian extensions._ Active-subspace orthogonal-complement decomposition $Q = [Q_r, Q_perp]$ scales to $d = 100$ on low-rank GP and GLM targets; 1D-factorized core-shell integration handles Laplace and Student-$t$ priors in 4D to 6D; and decoupled global-hub / local-block factorization certifies hierarchical factor graphs up to $d = 502$.

= Related work

Exact continuous samplers differ along three axes: automated bound construction for general graphs, absorption of first-order slopes into the proposal, and unbounded support without truncation.

Adaptive Rejection Sampling @gilks1992ars, Transformed Density Rejection @hormann1995tdr @hormann2004automatic, and Generalized ARS @martino2010generalized @martino2011generalization build piecewise-exponential envelopes for 1D log-concave, $T$-concave, or multimodal densities, entering multivariate models only inside Gibbs updates. Coupling From The Past @propp1996cftp @murdoch1998exact @kendall2004geometric and exact diffusion samplers @beskos2005exact @pollock2020scale require problem-specific monotonicity, minorization, or global drift bounds unavailable for general graphs.

The Moore Rejection Sampler @sainudiin2013autovalidating automates exact rejection via interval arithmetic @moore2009interval on compact domains, and Beutner, Ong, and Zaiser @beutner2022guaranteed compute guaranteed bounds for probabilistic programs using interval and linear relaxations. In multivariate log-concave sampling, Leydold @leydold1998rejection, Evans and Swartz @evans1998random, and Görür and Teh @gorur2011concave construct tangent-hyperplane envelopes, which our 100D log-concave active-subspace upper envelope instantiates in $RR^r$. OS\* @dymetman2012osstar, A\* sampling @maddison2014astar, and ADAPART @kuck2019approximating generalize adaptive upper-bound sampling and partition-function bounds to multivariate spaces. Classical A\* sampling maximizes regional linear bounds into scalar ceilings over a coupled Gumbel base (noting node-specific proposals in discussion), whereas CROWN-OS\* automates backward CROWN propagation and absorbs cell-specific linear tilts analytically into factorized Gaussian bases inside OS\*.

For Bayesian evidence estimation, Nested Sampling @skilling2006nested and SunBURST @wolfson2026sunburst estimate $log Z$ stochastically or via mode-centric Laplace integration without finite-time exact draws or deterministic certified enclosures. In neural verification, IBP @gowal2018effectiveness, CROWN @zhang2018crown, DeepPoly @singh2019abstract, and auto_LiRPA @xu2020autolirpa propagate interval and linear bounds through computation graphs. Because floating-point rounding can break real-arithmetic bounds @jia2021exploiting, we decouple fast double-precision partition search from an outward-rounded IEEE-754 binary64 certification pass under documented math-library ULP bounds @rump1999intlab.

= Mathematical formulation and theory

== Target decomposition and unbounded $RR^d$ coverage

Consider an unnormalized posterior density on $RR^d$ factored into a tractable base log-density $i(x)$ and a differentiable log-likelihood computation graph $o(x)$:
$ ptilde(x) = exp(i(x) + o(x)), quad i(x) = sum_(j=1)^d i_j(x_j), quad Z = integral_(RR^d) ptilde(x) dif x. $ <eq:target>
We focus on a factorized Gaussian prior $exp(i(x)) = Normal(x; mu_0, diag(sigma_0^2))$ and assume a known global ceiling $M_"global" >= sup_(x in RR^d) o(x)$. For discrete Bernoulli or Categorical log-likelihoods and fixed-scale regression kernels (dropping additive constants), $M_"global" = 0$ holds automatically; continuous densities with unknown scale parameters require a model-specific ceiling, as derived for posteriordb BLR in Appendix B.

To cover $RR^d$ without truncation, we split $RR^d = Omega_0 union.sq Omega_"tail"$, where $Omega_0 = product_(j=1)^d [L_(0,j), U_(0,j)]$ is a wide core box (e.g., $mu_0 plus.minus R sigma_0$ with $R in [5.5, 8]$). Inside $Omega_0$, we maintain a finite partition $cal(P) = {B_1, dots, B_K}$ of axis-aligned boxes $B_k = [l_k, u_k]$ disjoint up to Gaussian null sets, each with a linear upper bound $o(x) <= a_k^top x + c_k$. On $Omega_"tail"$, we apply $o(x) <= M_"global"$.

#proposition(title: "Exact Unbounded Coverage via Disjoint Tail Slabs")[
  Define the $d$ pairwise-disjoint exterior slabs
  $ S_j := (product_(m=1)^(j-1) [L_(0,m), U_(0,m)]) times (RR without [L_(0,j), U_(0,j)]) times RR^(d-j), quad j = 1, dots, d. $
  Then $Omega_"tail" = union.sq.big_(j=1)^d S_j$. Letting $p_m = integral_(L_(0,m))^(U_(0,m)) exp(i_m(t)) dif t$, each slab has exact base probability $PP_0(S_j) = (1 - p_j) product_(m=1)^(j-1) p_m$, the total exterior envelope mass is
  $ U(Omega_"tail") = exp(M_"global") (1 - product_(j=1)^d p_j), $
  and drawing $X ~ exp(i(x)) |_(Omega_"tail")$ requires $O(d)$ time with zero rejections at the slab level.
]

_Proof sketch._ Partitioning $RR^d without Omega_0$ by the smallest coordinate index $j^*$ exiting $[L_(0,j^*), U_(0,j^*)]$ yields the disjoint slabs $S_j$ whose base probabilities telescope to $1 - product_j p_j$ (full proof in Appendix A). In double precision, we evaluate $log U(Omega_"tail") = M_"global" + op("logsumexp")_j (log PP_0(S_j))$ directly to avoid $10^(-16)$ floor inflation on wide cores, sampling the exit coordinate $x_(j^*)$ on the untruncated half-lines $(-infinity, L_(0,j^*))$ and $(U_(0,j^*), infinity)$.

== Sign-switched backward CROWN propagation over computation graphs

Let the traced computation graph (a flat JAX `jaxpr`) of $o(x)$ have topologically ordered nodes $z_0 = x, z_1, dots, z_L = o(x)$. On a box $B = [l, u] subset RR^d$, propagation runs in two passes.

First, forward IBP computes certified intervals $z_t in [l^((t)), u^((t))]$ with midpoint $m^((t))$ and radius $r^((t))$. For every purely affine subgraph reachable from $x$ before the first nonlinearity (such as $X (mu_0 + sigma_0 dot.o (Q z))$ under pre-whitening), we propagate the exact symbolic affine map $z_t(x) = A_t x + b_t$ via `jax.linearize` and evaluate $[A_t m_x + b_t - |A_t| r_x, A_t m_x + b_t + |A_t| r_x]$ (padded by $epsilon_"sound"$), removing $O(sqrt(d))$ interval-dependency inflation. Beyond the first nonlinearity, forward propagation uses exact monotone intervals and midpoint-radius bilinear arithmetic.

Second, backward linear accumulation maintains an affine upper bound on $s dot z_L$ for fixed sign $s in {+1, -1}$:
$ s dot z_L <= sum_v chevron.l Lambda_v, v chevron.r + c, $ <eq:invariant>
initialized at $Lambda_(z_L) = s$ and $c = 0$. Walking backward from $t = L$ to $1$, we eliminate $z_t$ by primitive class:
- _Affine primitives_ ($z_t = W z_"in" + b$): evaluate $b = f(0)$ and exact adjoint $W^top Lambda_t$ via `jax.vjp` at zero, updating $Lambda_"in" <- Lambda_"in" + W^top Lambda_t$ and $c <- c + chevron.l Lambda_t, b chevron.r$.
- _Nonlinear unary and binary primitives_ ($z_t = phi(z_s)$ with sound linear bounds $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ on $[l^((s)), u^((s))]$): split $Lambda_t^+ = max(Lambda_t, 0)$ and $Lambda_t^- = min(Lambda_t, 0)$, reduce broadcasted cotangents, and update
  $ Lambda_s <- Lambda_s + Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), quad c <- c + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r. $
  Supported primitives enforce domain-valid intervals: $v^2$, $exp(v)$, $op("softplus")(v)$, $max(v, c)$, $tanh(v)$ on $RR$; $log(v)$ and $sqrt(v)$ on $v > 0$; $log(1 + v)$ on $v > -1$; and validated $op("logaddexp")(u, v)$ via $u + op("softplus")(v - u)$. Both IBP and CROWN validate primitive identities and reject unrecognized custom-JVP calls, non-double casts, zero divisors, unsupported primitives, or mismatched targets.
- _Bilinear primitives_ ($z_t = z_(s_1) dot.o z_(s_2)$ or bilinear contractions): apply the midpoint McCormick relaxation @mccormick1976computability,
  $ Lambda_(s_1) <- Lambda_(s_1) + Lambda_t dot.o m_2, quad Lambda_(s_2) <- Lambda_(s_2) + Lambda_t dot.o m_1, quad c <- c - chevron.l Lambda_t, m_1 dot.o m_2 chevron.r + chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r. $

Convex primitives use the secant above and midpoint tangent below (triangle lower slope for ReLU); concave primitives reverse this; crossing $tanh(v)$ uses exact stationary-point intercepts on $[l, u]$ (details in Appendix B).

#theorem(title: "Soundness of Sign-Switched Backward CROWN Propagation")[
  Suppose every forward IBP interval satisfies $z_t(x) in [l^((t)), u^((t))]$ for all $x in B$, and every unary relaxation satisfies $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ for all $v in [l^((s)), u^((s))]$. Then at termination, the returned pair $(a_B, c_B) := (Lambda_(z_0), c)$ satisfies $o(x) <= a_B^top x + c_B$ for all $x in B$ when $s = +1$, and $o(x) >= -a_B^top x - c_B$ for all $x in B$ when $s = -1$.
]

_Proof sketch._ Backward induction in reverse topological order preserves @eq:invariant through exact affine adjoints, sign-split unary bounds, and midpoint McCormick error bounds (full proof in Appendix A). Theorems 1 and 2 hold in exact real arithmetic; floating-point rounding @jia2021exploiting @singh2019abstract is guarded empirically by $epsilon_"sound" = 10^(-12)$ during fast JAX search and removed entirely by our outward-rounded IEEE-754 verifier in Section 3.6.

== Sound $alpha$-CROWN tangent-point optimization

Fixing tangent points at the IBP midpoint leaves slack when the tilted Gaussian $tilde(q)_k$ concentrates off-center. Following $alpha$-CROWN @xu2021fast, we introduce an unconstrained vector $alpha in RR^(n_alpha)$ parameterizing each nonlinear element: convex lower tangents and concave upper tangents (plus non-crossing $tanh$) use $d^* = l + sigma(alpha)(u - l) in [l, u]$, and crossing ReLU uses lower slope $underline(alpha) = sigma(alpha) in [0, 1]$ with $underline(beta) = c(1 - underline(alpha))$.

#theorem(title: "Soundness and Monotonicity of Two-Sided alpha-CROWN")[
  Let $(a_B(alpha), c_B(alpha))$ be the affine bound produced by backward CROWN propagation in exact real arithmetic with parameter vector $alpha in RR^(n_alpha)$ and sign $s in {+1, -1}$ on box $B = [l, u]$. Then:
  1. *Soundness:* For every $alpha in RR^(n_alpha)$ and every $x in B$, $o(x) <= a_B(alpha)^top x + c_B(alpha)$ when $s = +1$, and $o(x) >= -a_B(alpha)^top x - c_B(alpha)$ when $s = -1$.
  2. *Monotonic tightening:* Let $(a_k^((0)), c_k^((0)))$ be any existing sound upper bound on $B_k$ with tilted log-mass $log U_k^((0))$, and let $alpha^((0)), dots, alpha^((T)) in RR^(n_alpha)$ be any finite sequence of parameter iterates. Selecting $(a_k^*, c_k^*) = arg min_({(a_k^((0)), c_k^((0)))} union {(a_B(alpha^((t))), c_B(alpha^((t))))_(t=0)^T}) log U(B_k; a, c)$ preserves pointwise soundness and guarantees $log U(B_k; a_k^*, c_k^*) <= log U_k^((0))$. Symmetrically, for $s = -1$, maximizing $log L(B_k; -a, -c)$ over any existing sound lower bound and any finite set of iterates preserves pointwise lower-bound soundness and never decreases $log L(B_k)$.
]

_Proof sketch._ Since $sigma(alpha) in (0, 1)$, every contact point $d^*$ lies in $[l, u]$ and every ReLU slope lies in $(0, 1)$, satisfying Theorem 1 for all $alpha$; finite min/max selection over sound candidates preserves soundness and monotonicity (full proof in Appendix A). In practice, we run $T = 6$ steps of projected Adam (learning rate $0.8$, $beta_1 = 0.8$, $beta_2 = 0.99$, $alpha in [-6, 6]$) vectorized over the top-$M = 24$ heaviest boxes at dyadic checkpoints $K in {M, 2M, dots, K_"max"}$, and symmetrically with $s = -1$ on non-log-concave and BNN targets.

== Closed-form piecewise-tilted Gaussian integration and exact sampling

On each interior box $B_k = [l_k, u_k]$, absorbing the linear tilt $a_k^top x$ into the factorized Gaussian base shifts only the coordinate means to $tilde(mu)_(k,j) = mu_(0,j) + sigma_(0,j)^2 a_(k,j)$:
$ log U(B_k) = c_k + sum_(j=1)^d [ a_(k,j) mu_(0,j) + 1/2 sigma_(0,j)^2 a_(k,j)^2 + log(Phi(tilde(u)_(k,j)) - Phi(tilde(l)_(k,j))) ], $ <eq:box-mass>
where $tilde(l)_(k,j) = (l_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$ and $tilde(u)_(k,j) = (u_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$.

To avoid catastrophic cancellation on narrow boxes or extreme tilts @maechler2012accurately, we anchor each coordinate at its local maximizer $y^* = clip(sigma_(0,j) a_(k,j), y_l, y_u)$ in standardized base coordinates, reducing the remaining integral to $J(lambda, w) = integral_0^w exp(-lambda t - 1/2 t^2) dif t$, evaluated via 16-point Gauss-Legendre quadrature when $lambda w + 1/2 w^2 < 0.5$ and via $op("erfcx")$ otherwise. Exact truncated-normal draws use local-coordinate inverse-CDF, uniform-envelope rejection, or Robert's translated-exponential rejection @robert1995simulation depending on $(lambda, w)$ (full numerical details in Appendix B).

== Exactness of piecewise-tilted OS\*, monotonic shrinkage, and evidence enclosures

Unlike fixed-base Gumbel A\* sampling @maddison2014astar, piecewise-tilted OS\* @dymetman2012osstar draws from a fresh piecewise mixture envelope, so each child box can adopt its own linear tilt directly without nested envelopes. We use a static two-phase protocol: offline adaptive partitioning followed by static rejection sampling on the frozen partition $cal(P)_K$.

#proposition(title: "Exactness of Static Two-Phase Piecewise-Tilted OS*")[
  Let $cal(P)_K = {B_1, dots, B_K}$ be any finite partition of $Omega_0$ (disjoint up to Gaussian null sets) with pointwise sound upper bounds $overline(p)_k (x) >= ptilde(x)$ on $B_k$, paired with the exterior envelope $overline(p)_"tail" (x) = exp(i(x) + M_"global") >= ptilde(x)$ on $Omega_"tail"$. Suppose $0 < Z <= U_"tot" (cal(P)_K) < infinity$, where $U_"tot" (cal(P)_K) = sum_(k=1)^K U(B_k) + U(Omega_"tail")$, and define the global mixture proposal $q(x) = overline(p)(x) / U_"tot" (cal(P)_K)$. Draw $X ~ q$ independently and accept with probability $ptilde(X) / overline(p)(X)$. Then accepted draws are exact i.i.d. samples from $pi(x) = ptilde(x) / Z$ regardless of whether child envelopes sit pointwise below parent envelopes, and rejection sampling terminates almost surely with geometric waiting time of mean $U_"tot" (cal(P)_K) / Z$ (a fixed proposal batch $N$ can still accept zero draws with probability $(1 - Z / U_"tot")^N$).
]

To refine the partition, we select the heaviest box $k^* = arg max_k log U(B_k)$. Single-point gradient-gap splitting wastes splits on low-mass box corners and stalls at symmetric zero-gradient points (such as $theta = 0$ in BNNs). We instead compute the closed-form truncated-normal mean and variance of $tilde(q)_(k,j)$:
$ EE_(tilde(q)_k)[x_j] = tilde(mu)_(k,j) + sigma_(0,j)(r_(l,j) - r_(u,j)), quad Var_(tilde(q)_k)(x_j) = sigma_(0,j)^2 [1 + tilde(l)_(k,j) r_(l,j) - tilde(u)_(k,j) r_(u,j) - (r_(l,j) - r_(u,j))^2], $ <eq:box-moments>
probe $hat(x)_k^(plus.minus) = clip(EE_(tilde(q)_k)[x] plus.minus 1/2 s_k, l_k, u_k)$ with $s_(k,j) = sqrt(max(Var_(tilde(q)_k)(x_j), 10^(-12)))$, and bisect along
$ j^* = arg max_(j in {1, dots, d}) [ w_"eff",j dot 1/2 (|a_(k,j) - partial_j o(hat(x)_k^+)| + |a_(k,j) - partial_j o(hat(x)_k^-)|) + 10^(-3) w_"eff",j / sigma_(0,j) ], $ <eq:var-split>
where $w_"eff",j = sqrt(max(Var_(tilde(q)_k)(x_j), 10^(-12)) (u_(k,j) - l_(k,j)))$. We cut either at the geometric midpoint (optimal on symmetric unimodal curvature) or at the _clamped tilted-mean split point_
$ m_(j^*) = clip(EE_(tilde(q)_k)[x_(j^*)], l_(k,j^*) + 0.2 w_(k,j^*), u_(k,j^*) - 0.2 w_(k,j^*)), $ <eq:tilted-cut>
which isolates off-center mass on multimodal and BNN boxes.

#proposition(title: "Monotonic Nonincrease of Upper Mass via Candidate Selection")[
  When splitting $B_k = B_L union.sq B_R$, compute on each child $B_c in {B_L, B_R}$ the fresh CROWN bound $(a_"cr", c_"cr")$, the free forward IBP constant bound $(0, c_"ibp")$, the global ceiling constant $(0, M_"global")$, and the inherited parent bound $(a_k, c_k)$, and select the bound minimizing $log U(B_c)$. Then every child bound is pointwise sound and $U_"tot"(cal(P)_(t+1)) <= U_"tot"(cal(P)_t)$ on every split (with equality whenever the parent envelope is already exact on both children).
]

#theorem(title: "Deterministic Evidence Enclosures in Exact Arithmetic")[
  For any partition $cal(P) = {B_1, dots, B_K}$ of $Omega_0$, run backward CROWN propagation with $s = -1$ on each box $B_k$ to obtain $(a_(k,"neg"), c_(k,"neg"))$ satisfying $o(x) >= (-a_(k,"neg"))^top x - c_(k,"neg")$ on $B_k$, and let $L(B_k)$ be the larger of the resulting tilted lower box mass and the IBP lower box mass. Setting $L_"tot" = sum_(k=1)^K L(B_k)$ gives the exact-arithmetic deterministic enclosure
  $ log L_"tot" <= log Z <= log U_"tot". $
]

Proofs of Propositions 2 and 3 and Theorem 3 appear in Appendix A. Because lower bounds are recomputed on the final partition without inheritance and $Omega_"tail"$ contributes $0$ to $L_"tot"$ but $U(Omega_"tail") > 0$ to $U_"tot"$, enclosure width need not decrease monotonically on every split and vanishes only when both interior slack and $U(Omega_"tail")$ vanish.

== Pre-whitening orthogonal rotation $Q in O(d)$ and IEEE-754 certification

For correlated unimodal posteriors under a factorized Gaussian prior, standardizing $y = (x - mu_0) / sigma_0$ yields the rotationally invariant base $Normal(0, I_d)$. A brief damped-Newton probe eigendecomposes the negative log-posterior Hessian at an approximate mode $hat(y)$ to produce a frozen orthogonal matrix $Q in O(d)$.

#proposition(title: "Exactness Under Frozen Orthogonal Pre-Whitening")[
  Let $Q in O(d)$ be any fixed orthogonal matrix ($Q^top Q = I_d$), and define $o_"rot"(z) := o(mu_0 + sigma_0 dot.o (Q z))$. Running CROWN-OS\* on target $exp(-1/2 norm(z)^2 - d/2 log(2 pi) + o_"rot"(z))$ and mapping accepted draws back via $x = mu_0 + sigma_0 dot.o (Q z)$ yields exact i.i.d. samples from $pi(x)$ with identical normalizing constant $Z$.
]

To remove heuristic intercept padding ($epsilon_"sound" = 10^(-12)$) from evidence bounds without mutating FPU rounding state, a standalone NumPy verifier re-certifies fixed partitions ${(l_k, u_k)}_(k=1)^K$ and ancestor-box provenance $(l_("src",k), u_("src",k))$ directly in outward-rounded IEEE-754 binary64. It combines 1-ULP `np.nextafter` outward shifts on basic operations, Higham's order-independent summation and Rump's interval matrix multiplication @rump1999intlab, conservative 4-ULP margins on host $exp$, $log$, $log(1+x)$, and scalar $tanh$, interval-cotangent backward CROWN, exact binary64 guillotine-partition validation, alternating degree-15/16 Taylor series plus self-contained Kummer / Laplace continued-fraction $op("erfcx")$ (avoiding external error-function inaccuracies), and double-double error-free peak summation (full mechanics in Appendix B).

#theorem(title: "Conditional Outward-Rounded IEEE-754 Evidence Enclosure")[
  Assume: (A1) IEEE-754 binary64 round-to-nearest-even semantics for addition, subtraction, multiplication, division, and square root; (A2) the host $exp$, $log$, $log(1 + x)$, and scalar $tanh$ kernels satisfy $<= 4$ ULPs on all finite inputs evaluated; (A3) the Kummer ($K = 36$), Laplace continued-fraction, degree-15/16 Taylor, double-double peak-sum, and $tanh$ critical-point evaluators satisfy their real-arithmetic bracketing bounds; and (A4) the supplied computation-graph target, global ceiling $M_"global" >= sup_(x in RR^d) o(x)$, and validated guillotine partition $cal(P) = {B_1, dots, B_K}$ with ancestor boxes $B_("src",k) supset.eq B_k$ are exact for the target of interest. If the outward-rounded verifier returns finite endpoints $[log L_"cert", log U_"cert"]$, then
  $ log L_"cert" <= log Z <= log U_"cert" $
  holds in exact real arithmetic without heuristic intercept padding.
]

Proofs of Proposition 4 and Theorem 4 appear in Appendix A.

== Structured extensions: active subspaces, non-Gaussian priors, and sparse hubs

Full-$d$ partitioning degrades above $d = 16$. Three structured extensions lift this ceiling while retaining exactness:

1. _Active-subspace / orthogonal-complement decomposition ($d <= 100$)._ For a Gaussian prior $Normal(mu_0, L_0 L_0^top)$, standardize $theta = mu_0 + L_0 y$ and decompose $y = Q_r z + Q_perp w$ with $Q = [Q_r, Q_perp] in O(d)$, where $Q_r in RR^(d times r)$ spans the top-$r$ likelihood Hessian (or design SVD) directions. For a GLM or latent GP likelihood $tilde(o)(z, w) = sum_(i=1)^N phi_i(eta_(0,i) + (A_r z)_i + (E w)_i)$ with $E = tilde(X) Q_perp = U_E diag(s_E) V_E^top$:
   - _Log-concave case:_ Global concavity at box tangent $bar(eta)_k$ gives $tilde(o)(z, w) <= c_k + a_k^top z + b_k^top w$, instantiating multivariate tangent hyperplanes @leydold1998rejection @evans1998random @gorur2011concave in $RR^r$ while integrating $w ~ Normal(0, I_(d-r))$ analytically:
     $ log U(B_k) = log U_z(B_k; a_k, c_k) + 1/2 norm(b_(k,E))_2^2, quad w | (z in B_k) ~ Normal(V_E b_(k,E), I_(d-r)). $
     Global $(-lambda_"min")$-smoothness yields the $r$-dimensional lower surrogate $tilde(o)(z, w_"map") - 1/2 norm(w_"map")_2^2 - 1/2 log det(I_(d-r) + lambda_"min" E^top E)$. To extend Theorem 4 to $d = 100$ without forming $Q in O(d)$ in interval arithmetic, we certify the polar factor $Q_r^*$ of $hat(Q)_r$, bound $norm(b_k^*)_2^2$ via orthogonal projection, and bound $1/2 log det(I + 1/4 (E^*)^top E^*)$ via Loewner domination and Weyl's theorem (Appendix B).
   - _Non-log-concave smooth case:_ When $phi_i'' in [-lambda_"min", lambda_"max"]$ with $lambda_"max" norm(E)_2^2 < 1$ ($P_+ = I - lambda_"max" E^top E succ 0$), Taylor's theorem yields a conditional Gaussian proposal $w | z ~ Normal(m_+(z), P_+^(-1))$ and traceable $RR^r$ upper/lower surrogates (Appendix B).

#proposition(title: "Exactness of Active-Subspace Orthogonal-Complement CROWN-OS*")[
  Under either construction above, let $cal(P)_K$ be a partition of $Omega_0^z subset RR^r$ paired with exterior tail slabs $Omega_"tail"^z times RR^(d-r)$ and conditional Gaussian proposals $w | (z, k)$. Drawing $(z, w)$ from the resulting piecewise mixture on $RR^r times RR^(d-r)$, accepting with exact full-$d$ ratio $exp(tilde(o)(z, w) - overline(o)_k(z, w)) in [0, 1]$, and pushing forward via $theta = mu_0 + L_0 (Q_r z + Q_perp w)$ produces exact i.i.d. draws from the full $d$-dimensional posterior $pi(theta)$ with identical normalizing constant $Z$.
]

Because the lower surrogate pays $1/2 log det(I_(d-r) + lambda_"min" E^top E)$ and the upper envelope retains a Jensen gap in $w$, active-subspace widths do not vanish with $K$ unless $E = 0$. When $N$ is large, setting $R_sigma$ adaptively so $log PP_0(Omega_"tail"^z) <= psi(z_"map") - 14$ prevents exterior mass from dominating.

2. _Core-shell 1D-factorized non-Gaussian priors._ Keeping CROWN strictly on $o(theta)$ and integrating $p_(0,j)(t) exp(a_j t)$ in 1D handles Laplace priors exactly via a 2-segment split at $mu_j$, and Student-$t(nu)$ priors via exact tangent/secant piecewise-exponential bounds over $M = 28$ to $48$ $op("sinh")$-spaced breakpoints split at $mu_j$ and inflection points $mu_j plus.minus s_j sqrt(nu)$. Initializing $[-R_"outer", R_"outer"]^d$ as one compact core box plus $2d$ outer slabs prevents linear tilts from overflowing polynomial tails.

3. _Decoupled global-hub + local-block sparse factorization ($d <= 502$)._ For hierarchical models $ptilde(theta, x_1, dots, x_M) = p_0(theta) product_(m=1)^M p_0(x_m) exp(o_m(theta, x_m))$ with a 2D global hub $theta$ and $M$ conditionally independent 1D blocks $x_m$ of known variance, picking a shared global slope $a_("shared",k,m)$ on each global cell $B_k$ and absorbing the residual $delta_(k,m,j) = max_(theta in B_k)(a_(k,m,j) - a_("shared",k,m))^top theta$ into each local cell's intercept decouples the $M$ blocks completely:
   $ log U(B_k) = log integral_(B_k) p_0(theta) exp(A_k^top theta) dif theta + sum_(m=1)^M log ( sum_(j=1)^(K_"loc") Z_(k,m,j) + Z_(k,m,"tail") ), quad A_k = sum_(m=1)^M a_("shared",k,m). $
   Each cell takes the tighter of this factorized bound and the zero-tilt prior ceiling $log PP_0(B_k) + M_"tot"$, followed by chunked outward-rounded IEEE-754 verification and proposal-aligned hierarchical rejection sampling.

#algorithm(title: "alpha-CROWN-Accelerated Piecewise-Tilted OS* (Double Precision with Outward Padding)")[
  1. *Input:* Supported log-likelihood graph $o$, factorized Gaussian prior $(mu_0, sigma_0)$, proven global ceiling $M_"global"$, box budget $K$, core radius $R$, tangent optimization batch size $M$ and steps $T$, proposal batch size $N$.
  2. *Optional pre-whitening:* For unimodal or correlated targets, compute frozen $Q in O(d)$ via damped Newton Hessian eigendecomposition, replace $o$ with $o_"rot"(z) = o(mu_0 + sigma_0 dot.o (Q z))$, and set the working prior to $(0, I_d)$.
  3. *Trace once:* Compile the working computation graph into a parameterized forward IBP and backward $alpha$-CROWN bounder $(l, u, alpha, s) |-> (a, c, c_"ibp")$.
  4. *Initialize:* Validate scales and bounds, set $Omega_0 = [mu_"work" - R sigma_"work", mu_"work" + R sigma_"work"]$, compute $log U(Omega_"tail")$ from the disjoint log-slab probabilities, and bound root box $B_1 = Omega_0$ by taking the tighter of CROWN, IBP, and $(0, M_"global")$.
  5. *Refine:* For $t = 1, dots, K - 1$: select $k^* = arg max_k log U(B_k)$, split $B_(k^*)$ along the variance-weighted two-point axis $j^*$ (@eq:var-split) at the midpoint or clamped tilted mean (@eq:tilted-cut), and on each child select $arg min {"CROWN", "IBP", "ceiling", "parent"}$ by anchored @eq:box-mass. At dyadic checkpoints $K_"cur" in {M, 2M, dots, K}$, run $T$ projected Adam steps optimizing $alpha$ on the top-$M$ heaviest boxes, keeping the tighter bound on every box (Theorem 2).
  6. *Compute lower bound:* Run $s = -1$ across all $K$ boxes (plus $T$-step lower-bound $alpha$-CROWN on the top-$M$ cells for non-log-concave and neural models), verify finite masses and $log L_"tot" <= log U_"tot"$, and store the lower planes on the partition.
  7. *Sample:* Draw $N$ box indices from $op("softmax")(log U(B_1), dots, log U(B_K), log U(Omega_"tail"))$, sample tilted truncated normals in local coordinates (or exact half-line exterior slabs), verify finite positions and envelopes, reject non-finite or $+infinity$ target values (allowing genuine $-infinity$ zero-density points), check upper domination $o(x) <= overline(o)(x) + 10^(-9)$ and interior lower planes (failing on any violation), accept when $log u <= o(x) - overline(o)(x)$, and map accepted $z$-draws back via $x = mu_0 + sigma_0 dot.o (Q z)$ if rotated.
]

= Experimental evaluation

All experiments run in double-precision JAX (v0.12.1) on CPU. Across all suites (core, SOTA, 100D active-subspace, non-Gaussian priors, and sparse-hub), we check 1,374,208 proposals plus 30,000 pointwise IEEE-754 spot checks with zero soundness violations (maximum core upper gap $-2.10 times 10^(-6)$, minimum interior lower gap $+4.78 times 10^(-3)$ across the 890,880 core proposals). Every method (including IBP-OS\*) receives the global ceiling $(0, M_"global")$. Displayed enclosures are rounded outward, while widths use raw endpoints. Unless noted otherwise, Draws/s in Section 4.1 denotes accepted draws divided by preprocessing plus build plus sampling time (Section 4.2 includes lower-bound time; Sections 4.4 and 4.5 report sampling-stage throughput). We compare _$alpha$-CROWN-OS\*_ (dyadic 6-step $alpha$-CROWN on top-$M = 24$ boxes, variance-weighted two-point splitting, affine-fused $Q$ on unimodal logistic regression, and clamped tilted-mean cuts plus lower-bound $alpha$-CROWN on multimodal and BNN targets), _CROWN-OS\*_ (midpoint tangents, gradient-gap splitting), _Unrefined CROWN-OS\*_ ($K = 1$), and _IBP-OS\*_.

== Dimensional scaling, non-log-concave benchmarks, and refinement ($d <= 16$)

*Bayesian logistic regression (2D to 16D).* We evaluate $N = 24$ observations with $1 / sqrt(d)$-scaled standard normal design, $Normal(0, I_d)$ prior, $M_"global" = 0$, $R = 6$, and $K = 128$ across $d in {2, dots, 16}$ (plus $K = 512$ at 16D; 3 seeds of 4,096 proposals each). Fixing $N = 24$ with $1 / sqrt(d)$ scaling keeps $log Z approx -16.64$ in a prior-dominated regime (explaining why even $K = 1$ CROWN gets 5.09% acceptance at 16D). As shown in @fig:scaling and @tab:scaling, IBP-OS\* collapses to 0.00% past 2D (width 409.52 to 447.93 nats at 16D). Combining affine-fused $Q$, variance-weighted splitting, and $alpha$-CROWN raises acceptance by 2.1× to 2.9× from 6D to 16D, reaching 12.83% at 16D ($K = 512$, width 59.89 nats vs. 6.05% and 97.59 nats for axis-aligned CROWN-OS\*). From 8D upward, 21 to 115-nat enclosures are too wide for model comparison and serve as looseness diagnostics.

#figure(
  image("../results/figures/fig1_scaling_logreg.svg", width: 98%),
  caption: [Dimensional scaling on Bayesian logistic regression ($N = 24$, $d in {2, 4, 6, 8, 10, 12, 16}$, $K = 128$). Left: acceptance rate (%). Right: double-precision evidence enclosure width ($log U_"tot" - log L_"tot"$, nats). Combining affine-fused pre-whitening $Q$, variance-weighted splitting, and $alpha$-CROWN raises acceptance (reaching 12.03% in 16D at $K = 128$ and 12.83% at $K = 512$) and narrows enclosures from 4D to 16D, whereas IBP-OS\* collapses to 0.00% above 2D.],
) <fig:scaling>

#figure(
  include "../results/tables/table_scaling.typ",
  caption: [Dimensional scaling summary on 2D to 16D Bayesian logistic regression ($N = 24$, mean across 3 sampling seeds of 4,096 proposals each on one dataset and partition per dimension; $K = 128$ for 2D to 16D plus $K = 512$ at 16D; $K = 1$ for Unrefined CROWN-OS\*). Here $alpha$-CROWN-OS\* bundles affine-fused pre-whitening $Q$, variance-weighted splitting, and $alpha$-CROWN (inactive at 16D $K = 512$; see Appendix D), while CROWN-OS\* is axis-aligned. Displayed double-precision enclosures are rounded outward; soundness violations equal zero on every run.],
) <tab:scaling>

*Component attribution and concentrated regimes (Appendix D).* Three secondary ablations in Appendix D isolate individual effects:
1. A full $2 times 2 times 2$ factorial ablation ($Q times "split" times alpha$-CROWN; @tab:factorial) confirms that all three components help at 8D, whereas at 16D $alpha$-CROWN is completely inactive ($Delta W_alpha = 0.000$) because inherited parent planes already beat fresh leaf midpoint planes by 1.18 nats median; all 16D gains come from $Q$ ($+4.85$ pp, $-29.52$ nats) and variance splitting ($+1.93$ pp, $-8.18$ nats).
2. On strongly concentrated logistic regression ($N = 10 d$, unscaled $X$; @tab:concentrated), MAP-centered rotated CROWN-OS\* reaches 59.51% acceptance and a 2.25-nat certified enclosure at 4D (where Prior-IS ESS/n drops to 1.33%), while at 8D to 16D Prior-IS collapses (underestimating $log Z_"ref"$ by up to 8.41 nats) and fixed-$K = 512$ full-$d$ CROWN-OS\* remains certified but drops to $<= 0.02\%$ acceptance.
3. On correlated AR(1) logistic regression ($rho = 0.85$; @fig:prewhiten, @tab:prewhiten), rotation $Q$ drives 1.33× to 2.80× population acceptance gains while the $alpha$-CROWN/variance-split bundle shrinks widths by up to 1.89× on top of $Q$.

*Non-log-concave and nonlinear benchmarks.* Without single-mode rotation $Q$, we evaluate four targets (@tab:nonlogconcave): a 4D 2-Mode GMM likelihood (exact $log Z = -3.2527$), 4D Student-$t$ robust regression ($N = 20, nu = 3$, 3 outliers), and 7D single-hidden-layer $tanh$ and ReLU BNNs (2 hidden units, $N = 12$). On 4D GMM ($K = 128$), every enclosure brackets $-3.2527$ and the two-sided $alpha$-CROWN + tilted-mean bundle shrinks width 7.3× (33.4 to 4.6 nats) at 26.77% acceptance. On 4D Student-$t$, it lifts acceptance 6.7× at $K = 128$ (0.12% to 0.82%) and reaches 8.74% (4.8-nat width) at $K = 512$. On the 7D BNNs ($K = 256$), the bundle shrinks widths by 14.5× ($tanh$: 479.1 to 33.1 nats) and 3.7× (ReLU: 494.6 to 133.2 nats), driven almost entirely by $log L_"tot"$; acceptance stays at 1.00% ($tanh$, barely above prior rejection) and 0.08% (ReLU) due to loose bilinear $h W_2$ upper envelopes.

#figure(
  include "../results/tables/table_model_zoo.typ",
  caption: [Non-log-concave and nonlinear benchmarks ($K = 128$ for 4D GMM, $K = 128$ and $K = 512$ for 4D Student-$t$, $K = 256$ for 7D BNNs; 3 sampling seeds of 4,096 proposals each; two-sided $alpha$-CROWN with $M = 24, T = 6$ and clamped tilted-mean splitting on GMM and BNNs). Displayed double-precision enclosures are rounded outward; every method records zero soundness violations, and every interval on 2-Mode GMM encloses exact $log Z = -3.2527$.],
) <tab:nonlogconcave>

*Enclosure refinement across $K$.* Tracking width across $K in {1, 4, 16, 64, 128, 256, 512}$ without rotation $Q$ (@fig:conv, 1 seed of 2,048 proposals), $alpha$-CROWN-OS\* beats standard CROWN-OS\* and IBP-OS\* on all three 4D targets at $K = 512$: 0.98 vs. 1.30 nats (78.27% acceptance) on logistic regression, 4.79 vs. 5.03 nats (8.40% acceptance) on Student-$t$, and 2.18 vs. 10.88 nats (40.19% acceptance) on 2-Mode GMM.

#figure(
  image("../results/figures/fig2_enclosure_convergence.svg", width: 98%),
  caption: [Double-precision evidence enclosure width ($log U_"tot" - log L_"tot"$, nats, $log_10$ scale) vs. box count $K in {1, 4, 16, 64, 128, 256, 512}$ (1 seed of 2,048 proposals per snapshot). $alpha$-CROWN-OS\* outperforms both standard CROWN-OS\* and IBP-OS\* at $K = 512$ on every target: 0.98 vs. 1.30 nats (4D logistic regression), 4.79 vs. 5.03 nats (4D Student-$t$), and 2.18 vs. 10.88 nats (4D 2-Mode GMM).],
) <fig:conv>

== Reference comparison against BlackJAX NUTS, Adaptive SMC, and posteriordb

We compare $alpha$-CROWN-OS\* against BlackJAX window-adapted NUTS @hoffman2014nuts (4 chains, 300 to 400 warmup, 400 to 500 draws/chain) and BlackJAX adaptive tempered SMC (512 particles, isotropic $Normal(0, 2.5^2 I_d)$ base, 5 RWM steps/temperature) on single-seed runs of five benchmarks above plus the 6D posteriordb BLR model (`sblrc`, $N = 100, D = 5$, unnormalized half-normal prior on $sigma > 0$). For BLR, an exact QR bijection reduces $o(w)$ to $g(s) - norm(beta)^2 / 200$ with analytical ceiling $M_"global" = -193.8414$ (derivation in Appendix B). To separate reparameterization from the sampler, we run NUTS and SMC on both raw and QR-standardized targets, scoring ESS and $hat(R)$ on the common constrained $(beta, sigma)$ parameters.

#figure(
  include "../results/tables/table_sota_posteriordb.typ",
  caption: [Single-seed reference comparison of $alpha$-CROWN-OS\* (4,096 proposals; $K = 128$ on 4D/12D LogReg and 4D GMM, $K = 256$ on 4D Student-$t$ and 7D $tanh$ BNN, $K = 64$ on posteriordb BLR; wall time includes all stages) against BlackJAX window-adapted NUTS and BlackJAX adaptive tempered SMC. ESS / $n$ reports exact accepted i.i.d. draws for $alpha$-CROWN-OS\*, minimum chain ESS for NUTS, and final weight ESS out of 512 particles (wESS/P) for SMC. Displayed double-precision enclosures are rounded outward; violation counts come directly from runtime checks.],
) <tab:sota>

@tab:sota illustrates the throughput-versus-guarantee trade-off. On smooth 12D logistic regression, 4D Student-$t$, and the 7D $tanh$ BNN, NUTS achieves higher ESS in less wall time (e.g., 2,616 min ESS in 3.0 s vs. 353 i.i.d. draws in 9.3 s at 12D), without finite-time exactness or evidence bounds. Under-tuned isotropic SMC supplies stochastic $log hat(Z)$ estimates that deviate by 0.20 nats on 2-Mode GMM and 1.36 nats at 12D. On 2-Mode GMM, $alpha$-CROWN-OS\* draws 1,040 exact i.i.d. samples with mode-1 fraction 0.41 (true 0.404; NUTS 0.46, SMC 0.35).

On 6D posteriordb BLR, $alpha$-CROWN-OS\* reaches 98.6% acceptance at $K = 64$ (4,039 i.i.d. draws in 16.0 s end-to-end), enclosing $log Z in [-195.6925, -195.6455]$ (raw width 0.0469 nats; $+log 2$ under normalized half-normal) with maximum mean error $0.021 sigma$ and relative SD error 1.7% against posteriordb references. On raw coordinates, NUTS gets 259 min ESS ($0.083 sigma$) while isotropic SMC fails ($211.9 sigma$, $log hat(Z) = -453.00$) due to the $10^4$ prior-to-posterior scale mismatch. On the same QR target, NUTS (QR) jumps to 2,526 min ESS in 3.0 s ($0.041 sigma$, excluding shared QR setup), beating $alpha$-CROWN-OS\* in raw speed, while SMC (QR) improves to $0.245 sigma$ but still overestimates $log hat(Z) = -195.18$ by 0.47 nats above our upper endpoint because of its mismatched $Normal(0, 2.5^2 I_6)$ base.

== Outward-rounded IEEE-754 enclosures (4D to 100D)

We validate the standalone IEEE-754 binary64 verifier through (i) a 28-test / 35-subtest regression suite and a 50-digit `mpmath` audit of host math-library ULPs, $op("erfcx")$, tilted box integrals, and partition-level sums (all passing with zero violations; details in Appendix C), (ii) six 4D to 16D benchmarks with 30,000 pointwise checks (@tab:ieee754), and (iii) five 100D active-subspace benchmarks (@tab:ieee754-100d).

#figure(
  include "../results/tables/table_ieee754.typ",
  caption: [Outward-rounded IEEE-754 binary64 evidence certification (no heuristic padding, retaining ancestor-box provenance; built with variance splitting, midpoint cuts, and $alpha$-CROWN disabled) vs. the double-precision JAX evidence pass across six 4D to 16D benchmarks. $Delta W = W_"cert" - W_"fp64"$ is negative because removing the $10^(-12)$ pad tightens the interval; vs. fp64 compares against the cold (XLA-compiled) JAX pass; Viol. counts pointwise violations across 5,000 random points per benchmark (30,000 total).],
) <tab:ieee754>

Across 4D to 16D (@tab:ieee754), removing heuristic $10^(-12)$ padding shifts widths by $Delta W in [-5.91 times 10^(-10), -1.08 times 10^(-10)]$ nats with zero pointwise violations. Certification takes 1.3 to 4.3 s (5.6% to 30.8% of build time; roughly 75× to 140× slower than warm compiled JAX, which takes 7 to 15 ms). At $d = 100$ (@tab:ieee754-100d), polar-factor defects stay within $delta_Q <= 3.2 times 10^(-14)$, Weyl margins within $tau <= 3.8 times 10^(-12)$, and width shifts within $[-2.11 times 10^(-10), -3.20 times 10^(-11)]$ nats. Dense 100D RBF-GP classification ($N = d = 100, K = 256$) certifies $log Z in [-71.240, -68.771]$ (2.47-nat width) in 3.2 s (10.4% of preprocessing plus build time) with 81.2% double-precision acceptance; the other four 100D runs certify in 0.7 to 1.7 s (3.6% to 5.9%), all with zero violations.

#figure(
  include "../results/tables/table_ieee754_100d.typ",
  caption: [End-to-end outward-rounded IEEE-754 machine evidence certification at $d = 100$ for logistic and RBF-GP classification (8,192 full-100D double-precision proposals per benchmark, 40,960 total) using polar-factor bounds ($delta_Q <= 3.2 times 10^(-14)$) and Loewner/Weyl spectral residuals ($tau <= 3.8 times 10^(-12)$). Viol. reports strict 0.0 double-precision / strict 0.0 outward-rounded pointwise violations (0/0 on every run).],
) <tab:ieee754-100d>

== Scaling to $d = 100$ and $d = 502$ via structured decompositions

*Active-subspace decomposition ($d = 16$ to $100$).* We evaluate 33 configurations (270,336 full-$d$ proposals) across logistic regression ($N = 24, K = 128$, $1 / sqrt(d)$ design scaling), latent RBF-GP classification ($Sigma_0 = K$, lengthscale $0.35$, $r = 4, K = 256$, sparse $N = 24$ and dense $N = d$), and non-log-concave Student-$t$ regression ($N = 12, nu = 4, r = 4, K = 256$). Only the five $d = 100$ classification runs in @tab:ieee754-100d are outward-rounded certified; the remaining runs in @tab:active-subspace use double-precision enclosures.

#figure(
  image("../results/figures/fig4_active_subspace_highd.svg", width: 98%),
  caption: [High-dimensional scaling of active-subspace orthogonal-complement CROWN-OS\* across $d in {32, 64, 100}$ ($r = 4$). Left: empirical double-precision acceptance rate (%). Right: evidence enclosure width (nats; outward-rounded binary64 for the five $d = 100$ classification runs in @tab:ieee754-100d, double precision otherwise). Dense 100D RBF-GP ($N = d = 100$) maintains 81.2% acceptance and 2.47-nat width, while all six $r = 4$ regimes remain below 6.9 nats at $d = 100$.],
) <fig:active-subspace>

#figure(
  include "../results/tables/table_active_subspace.typ",
  caption: [High-dimensional active-subspace CROWN-OS\* benchmarks ($d = 16, 32, 64, 100$, 8,192 full-$d$ proposals per run; $K = 128$ for LogReg, $K = 256$ for RBF-GP and Student-$t$). Displays 27 of 33 runs, omitting six $r = 8$ runs on 32D--100D AR(1) and isotropic designs (widths 24.06 to 51.04 nats). Draws/s reports sampling-stage throughput; Viol. is 0/0 at the $-10^(-9)$ lower-gap tolerance across all 33 runs.],
) <tab:active-subspace>

In @fig:active-subspace and @tab:active-subspace, replacing full-16D partitioning on 16D logistic regression (11.6% acceptance, 77.40 nats) with active-subspace CROWN-OS\* triples acceptance to 35.0% and shrinks width 32.4× to 2.39 nats at $r = 4$. At $d = 100$, $r = 4$ keeps enclosures within 2.89 to 2.99 nats on prior-dominated logistic regression (17.4% to 54.4% acceptance across designs). On 100D dense RBF-GP classification ($N = d = 100$), four eigen-directions carry 99.58% of prior variance ($norm(E)_F^2 = 0.421$); with adaptive $R_sigma = 13.5$, acceptance reaches 81.2% (2.47-nat certified width, 6,771 sampling-stage draws/s; 93.0% and 1.26 nats at $N = 24$). On 100D non-log-concave Student-$t$ regression, the quadratic-$w$ surrogate attains 10.4% acceptance (5.53-nat width) in the low-rank regime and 4.4% (6.89-nat width) in factor-plus-noise, with zero violations.

*Sparse-hub factorization ($d = 52$ to $502$).* We test hierarchical logistic and non-log-concave Student-$t$ regression ($nu = 4$, 5% outliers) with a 2D global hub ($d_g = 2$), $M in {50, 100, 200, 500}$ conditionally independent 1D blocks of known scale $sigma_m = 0.5$ ($n_m = 4$ observations/group, $d in {52, 102, 202, 502}$, 4,096 proposals/run). In @fig:sparse-hub and @tab:sparse-hub, hierarchical logistic acceptance declines gently from 50.7% at $d = 52$ (1.51-nat certified width) to 18.4% at $d = 502$ ($N = 2000$, outward-rounded $[-1351.90, -1348.37]$, 3.52-nat width, 10.6 s build / 232.4 s IEEE-754 verification / 3.6 s sampling). Hierarchical Student-$t$ encloses $log Z$ across all dimensions, moving from 8.1% acceptance (5.33-nat width) at $d = 52$ to 0.12% (5 draws, 13.39-nat width) at $d = 502$, with zero violations. This $d = 502$ scaling depends specifically on conditional independence given a low-dimensional hub and known block variance.

#figure(
  image("../results/figures/fig5_sparse_hub_scaling.svg", width: 98%),
  caption: [Scaling of decoupled global-hub + local-block sparse CROWN-OS\* across $d in {52, 102, 202, 502}$ ($d_g = 2$, $M in {50, 100, 200, 500}$ conditionally independent 1D blocks of known variance). Left: empirical double-precision acceptance rate (%). Right: outward-rounded IEEE-754 evidence enclosure width (nats), all with 0/0 violations.],
) <fig:sparse-hub>

#figure(
  include "../results/tables/table_sparse_hub.typ",
  caption: [Decoupled global-hub + local-block sparse CROWN-OS\* benchmarks ($d = 52$ to $502$, $d_g = 2$, $d_"loc" = 1$, $n_m = 4$, 4,096 proposals per run, 32,768 total). Bld / Cert (s) lists double-precision build and chunked outward-rounded IEEE-754 verification times; Viol. is 0/0 on all eight runs.],
) <tab:sparse-hub>

== Non-Gaussian priors: Laplace and heavy-tailed Student-$t$

@tab:nongaussian evaluates 1D-factorized non-Gaussian prior CROWN-OS\* across seven 4D and 6D benchmarks under Laplace, Student-$t(nu = 5, 3)$, and Cauchy ($nu = 1$) priors (16,384 proposals/run, 0/0 violations at $-10^(-9)$ tolerance). Because the 2-segment tilted-Laplace integral is exact, Bayesian Lasso logistic regression reaches 79.5% acceptance (1.71-nat width) in 4D and 61.0% (5.63 nats) in 6D. Under Student-$t$ priors ($K = 512$), 4D logistic regression attains 64.1% acceptance (1.36 nats) at $nu = 5$ and 10.1% (7.53 nats) at $nu = 3$, while double-heavy-tailed 4D Student-$t$ regression reaches 3.0% acceptance (6.80 nats). Heavier or higher-dimensional polynomial tails remain budget-limited by $O(R^(-nu))$ outer-shell volume (1.2% at 6D $nu = 5$; 0.01% for 4D Cauchy). As detailed in Appendix D (@tab:asinh-warp), an exact $op("asinh")$ coordinate warp eliminates exterior tail draws completely (0/16,384) by converting Student-$t$ priors into log-concave exponential tails, yet reveals a conservation-of-difficulty trade-off: exponential curvature $sinh''(z) = sinh(z)$ widens pure $z$-CROWN bounds, while keeping tilts in $theta$-space leaves giant shells budget-limited on Cauchy.

#figure(
  include "../results/tables/table_nongaussian_priors.typ",
  caption: [1D-factorized non-Gaussian prior CROWN-OS\* benchmarks (16,384 proposals per run, 114,688 total). $R_c / R_o$ lists core and outer radii, Draws/s reports sampling-stage throughput, and Viol. is 0/0 at the $-10^(-9)$ lower-gap tolerance across all seven runs.],
) <tab:nongaussian>

= Discussion and limitations

CROWN-OS\* trades asymptotic MCMC throughput for finite-time exact i.i.d. draws, zero Markov mode-trapping bias (noting a mode of mass $p$ still has miss probability $(1 - p)^n$ in $n$ independent draws), and deterministic evidence enclosures. Where smooth unimodal MCMC suffices, NUTS @hoffman2014nuts remains substantially faster. Four structural limitations govern where CROWN-OS\* applies:

1. _Dimensional scaling and structure._ Full-$d$ axis-aligned partitioning scales exponentially in the worst case, limiting general dense targets to $d <= 16$ (and concentrated isotropic targets to $d <= 4$ at fixed $K = 512$). Active-subspace decomposition lifts this to $d = 100$ only when residual curvature in $Q_perp$ is small ($1/2 log det(I + lambda_"min" E^top E)$ small or $lambda_"max" norm(E)_2^2 < 1$), and sparse-hub factorization scales to $d = 502$ only under conditional independence given a low-dimensional hub and known block variance.
2. _Bilinear relaxation slack in BNNs._ On 7D BNNs, two-sided $alpha$-CROWN and tilted-mean cuts tighten lower bounds by 3.7× to 14.5×, yet upper envelopes remain loose (0.08% to 1.00% acceptance) due to bilinear $h W_2$ products. Optimizing McCormick facet weights alongside $alpha$ and adding split constraints ($beta$-CROWN @wang2021beta) is a natural next step.
3. _Heavy-tailed priors and global ceilings._ 1D-factorized integration handles Laplace and 4D Student-$t(nu >= 3)$ priors cleanly, but Cauchy and higher-dimensional heavy-tailed priors remain budget-limited by outer-shell volume even under $op("asinh")$ warping. Unbounded coverage also requires an analytical global ceiling $M_"global"$, which is automatic for discrete likelihoods and fixed-scale regressions but requires model-specific derivation for unknown-scale models.
4. _Certification boundary._ Theorem 4 removes heuristic intercept padding from evidence enclosures up to $d = 100$ (and $d = 502$ for sparse-hub models) under IEEE-754 binary64 arithmetic and 4-ULP host transcendental margins. Formal proof-assistant verification of host math-library kernels lies outside our scope, and runtime rejection sampling still executes in double precision (verified empirically with zero violations across 1,374,208 proposals).

= Conclusion

Propagating linear relaxations backward through differentiable computation graphs and absorbing cell-specific tilts into factorized Gaussian priors turns OS\* into an automated finite-time exact sampler and deterministic evidence bounder on unbounded $RR^d$. Combining disjoint exterior tail slabs, anchored local-coordinate integration, affine-fused orthogonal pre-whitening, two-sided $alpha$-CROWN, and variance-weighted splitting yields strong gains over zeroth-order interval bounds up to $d = 16$, while a standalone outward-rounded IEEE-754 binary64 verifier certifies evidence enclosures without heuristic padding in 1.3 to 4.3 s. Three structured pipelines extend exact inference and certified evidence bounding to 100D low-rank GP and GLM posteriors, 4D to 6D Laplace and Student-$t$ priors, and 502D sparse-hub hierarchical factor graphs.

#pagebreak()

#heading(level: 1, numbering: none)[Appendix A: Proofs of Theoretical Results]

*Proof of Proposition 1 (Exact Unbounded Coverage via Disjoint Tail Slabs).* Every $x in RR^d without Omega_0$ has a unique smallest coordinate index $j^* in {1, dots, d}$ such that $x_(j^*) in.not [L_(0,j^*), U_(0,j^*)]$. By definition, $x in S_(j^*)$, and $S_1, dots, S_d$ are pairwise disjoint. Because $exp(i(x))$ factorizes across coordinates, $PP_0(S_j) = (product_(m < j) p_m)(1 - p_j) product_(m > j) 1 = (1 - p_j) product_(m < j) p_m$. Summing the telescoping series gives $sum_(j=1)^d PP_0(S_j) = 1 - product_(j=1)^d p_j$, and integrating $exp(i(x) + M_"global")$ over $Omega_"tail"$ yields $U(Omega_"tail")$. Sampling selects $j^* prop PP_0(S_j)$, draws $x_m$ truncated to $[L_(0,m), U_(0,m)]$ for $m < j^*$, draws $x_(j^*)$ from $(-infinity, L_(0,j^*)) union (U_(0,j^*), infinity)$, and draws $x_m ~ Normal(mu_(0,m), sigma_(0,m)^2)$ for $m > j^*$. #h(1fr) $square$

*Proof of Theorem 1 (Soundness of Sign-Switched Backward CROWN Propagation).* We proceed by backward induction on $t = L, dots, 1$ in reverse topological order, so every node accumulates its full cotangent before elimination. At initialization, $s dot z_L = chevron.l Lambda_(z_L), z_L chevron.r + 0$, so @eq:invariant holds with equality. Assume @eq:invariant holds before equation $t$:
(1) If equation $t$ is affine ($z_t = W z_"in" + b$), $chevron.l Lambda_t, z_t chevron.r = chevron.l W^top Lambda_t, z_"in" chevron.r + chevron.l Lambda_t, b chevron.r$ identically.
(2) If equation $t$ is unary $z_t = phi(z_s)$ (including $op("logaddexp")(u, v) = u + op("softplus")(v - u)$), then since $Lambda_t^+ >= 0$ and $Lambda_t^- <= 0$,
$ chevron.l Lambda_t, phi(z_s) chevron.r = chevron.l Lambda_t^+, phi(z_s) chevron.r + chevron.l Lambda_t^-, phi(z_s) chevron.r <= chevron.l Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), z_s chevron.r + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r. $
(3) If equation $t$ is bilinear $z_t = z_(s_1) dot.o z_(s_2)$, write $delta_i = z_(s_i) - m_i$ with $|delta_i| <= r_i$. Then $z_t = z_(s_1) dot.o m_2 + m_1 dot.o z_(s_2) - m_1 dot.o m_2 + delta_1 dot.o delta_2$ and $chevron.l Lambda_t, delta_1 dot.o delta_2 chevron.r <= chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r$ (identically entrywise for matrix contractions by the triangle inequality).
After $t = 1$, only $z_0 = x$ remains, giving $s dot o(x) <= a_B^top x + c_B$ on $B$, i.e., $o(x) <= a_B^top x + c_B$ for $s = +1$ and $o(x) >= -a_B^top x - c_B$ for $s = -1$. #h(1fr) $square$

*Proof of Theorem 2 (Soundness and Monotonicity of Two-Sided $alpha$-CROWN).* (1) Because $sigma(alpha) in (0, 1)$, every contact point $d^* = l + sigma(alpha)(u - l)$ lies in $[l, u]$. By convexity, any tangent lies pointwise below $phi(v)$ on $[l, u]$; by concavity, any tangent lies pointwise above $phi(v)$. For crossing ReLU on $l < c < u$, any $lambda = sigma(alpha) in (0, 1)$ satisfies $c + lambda(v - c) <= max(v, c)$. For $tanh$, $l >= 0$ is concave, $u <= 0$ is convex, and crossing intervals use the sound crossing bounds in Appendix B. Every relaxation satisfies Theorem 1 for all $alpha in RR^(n_alpha)$, yielding $s dot o(x) <= a_B(alpha)^top x + c_B(alpha)$. (2) Every candidate in the finite selection set is pointwise sound on $B_k$, so the minimum upper mass cannot exceed $log U_k^((0))$ and the maximum lower mass cannot fall below $log L_k^((0))$. #h(1fr) $square$

*Proof of Proposition 2 (Exactness of Static Two-Phase Piecewise-Tilted OS\*).* Since $overline(p)(x) >= ptilde(x)$ on $RR^d$ up to a Gaussian null set, $ptilde(x) / overline(p)(x) in [0, 1]$. For any measurable $A subset RR^d$, $PP(X in A, "accept") = integral_A q(x) (ptilde(x) / overline(p)(x)) dif x = (1 / U_"tot"(cal(P)_K)) integral_A ptilde(x) dif x$. Setting $A = RR^d$ gives $PP("accept") = Z / U_"tot"(cal(P)_K) > 0$ (geometric waiting time $U_"tot"(cal(P)_K) / Z$), and dividing gives $PP(X in A | "accept") = pi(A)$. #h(1fr) $square$

*Proof of Proposition 3 (Monotonic Nonincrease of Upper Mass).* Each of $(a_"cr", c_"cr")$, $(0, c_"ibp")$, $(0, M_"global")$, and the inherited parent bound $(a_k, c_k)$ (since $B_c subset B_k$) is sound on $B_c in {B_L, B_R}$. Hence the minimum-mass selection is sound, and $U_"sel"(B_L) + U_"sel"(B_R) <= U_"parent"(B_L) + U_"parent"(B_R) = U(B_k)$ by additivity of the integral over $B_L union.sq B_R = B_k$, leaving all other boxes and $Omega_"tail"$ unchanged. #h(1fr) $square$

*Proof of Theorem 3 (Deterministic Evidence Enclosures).* By Theorem 1 with $s = -1$ and IBP lower soundness, $L(B_k) <= integral_(B_k) ptilde(x) dif x$. Summing over $k = 1, dots, K$ and noting $integral_(Omega_"tail") ptilde(x) dif x >= 0$ yields $L_"tot" <= integral_(Omega_0) ptilde(x) dif x <= Z$, while pointwise upper soundness on $Omega_0 union.sq Omega_"tail" = RR^d$ gives $Z <= U_"tot"$. #h(1fr) $square$

*Proof of Proposition 4 (Exactness Under Frozen Orthogonal Pre-Whitening).* Under $x = T(z) = mu_0 + sigma_0 dot.o (Q z)$, $|det(diag(sigma_0) Q)| = product_j sigma_(0,j)$ and $norm(z)^2 = norm(Q z)^2 = sum_j ((x_j - mu_(0,j)) / sigma_(0,j))^2$, so $Normal(z; 0, I_d) dif z = Normal(x; mu_0, diag(sigma_0^2)) dif x$. Because $Q$ is frozen before bounds or random draws, the transformed density preserves $Z$ and pushing forward accepted $z$-draws recovers $pi(x)$ exactly. #h(1fr) $square$

*Proof of Theorem 4 (Conditional Outward-Rounded IEEE-754 Evidence Enclosure).* Under (A1)--(A3), every forward interval, backward interval cotangent, collapsed affine plane, and tilted box log-mass is enclosed outward. Because $B_k subset.eq B_("src",k)$ is checked in binary64 under (A4), any certified upper plane on $B_("src",k)$ remains valid on $B_k$, so taking the minimum of certified leaf, ancestor, IBP, and global-ceiling upper log-masses preserves $log U_"cert"(B_k) >= log integral_(B_k) ptilde(x) dif x$. Likewise $log L_"cert"(B_k) <= log integral_(B_k) ptilde(x) dif x$, the exterior slab sum upper-bounds $log U(Omega_"tail")$, and outward-rounded $op("logsumexp")$ yields $log L_"cert" <= log Z <= log U_"cert"$. #h(1fr) $square$

*Proof of Proposition 5 (Exactness of Active-Subspace CROWN-OS\*).* Because $Q = [Q_r, Q_perp] in O(d)$ is orthogonal and frozen, $y = Q_r z + Q_perp w$ preserves $Normal(0, I_d)$ with $|det Q| = 1$. On every interior cell $B_k times RR^(d-r)$ and on $Omega_"tail"^z times RR^(d-r)$, the joint envelope $overline(p)_k(z, w) = Normal(z; 0, I_r) Normal(w; 0, I_(d-r)) exp(overline(o)_k(z, w))$ dominates the joint unnormalized target pointwise, and its $w$-marginal integrates to $U(B_k)$ over $B_k$ with conditional density $q_k(w | z)$. Proposition 2 therefore applies identically on $RR^d$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Algorithmic and Certification Details]

*Crossing $tanh(v)$ relaxation.* On $l < 0 < u$, $tanh$ is convex on $[l, 0]$ and concave on $[0, u]$ with strictly decreasing derivative $op("sech")^2(v)$ on $[0, u]$. For the upper line, if $tanh'(u) >= a_"sec" := (tanh(u) - tanh(l)) / (u - l)$, the secant slope makes $h(v) = tanh(v) - a v$ attain its maximum in ${l, u}$. Otherwise, 20-step bisection produces $t_U in [0, u]$ and sets $a = tanh'(t_U)$; for that slope $a$, $t_U$ is the exact stationary point of $h$ on $[0, u]$ in real arithmetic, so $overline(beta) = max_(v in {l, u, clip(t_U, l, u)}) (tanh(v) - a v)$ is exact regardless of bisection accuracy. Reflection yields the lower line on $[l, 0]$.

*Anchored local-coordinate integration and truncated-normal sampling.* Computing widths before translation ($w = (u - l) / sigma_(0,j)$), anchoring at $y^* = clip(sigma_(0,j) a_(k,j), y_l, y_u)$ with boundary slope $lambda = max(y_l - g, g - y_u, 0)$ ($g = sigma_(0,j) a_(k,j)$), and combining $c_k + a_k^top x^*$ before adding $-1/2 (y^*)^2$ reduces each 1D integral to $J(lambda, w) = integral_0^w exp(-lambda t - 1/2 t^2) dif t$ (or two $lambda = 0$ halves when $g in (y_l, y_u)$). We evaluate $log J(lambda, w)$ via 16-point Gauss-Legendre quadrature when $lambda w + 1/2 w^2 < 0.5$ (integrand in $[e^(-0.5), 1]$) and via $sqrt(pi / 2) [op("erfcx")(lambda / sqrt(2)) - exp(-lambda w - 1/2 w^2) op("erfcx")((lambda + w) / sqrt(2))]$ otherwise (where $exp(-lambda w - 1/2 w^2) <= 0.6065$ prevents cancellation). Exact sampling from $Normal(tilde(mu)_(k,j), sigma_(0,j)^2) |_[l_(k,j), u_(k,j)]$ uses inverse-CDF on wide bulk intervals ($lambda < 1, w > 1$ or straddling $w >= 10^(-3)$), uniform-envelope rejection on narrow/low-tilt intervals ($lambda < 1, w <= 1$ or $lambda w < 10^(-6)$), and Robert's translated-exponential rejection @robert1995simulation (averaging 96.4% acceptance on $[5, infinity)$) on steep tails. Split-moment ratios $r_(l,j), r_(u,j)$ in @eq:box-moments fall back to $(tilde(u) - tilde(l))^2 / 12$ for $tilde(u) - tilde(l) < 10^(-4)$ (affecting only split choice, never soundness).

*Outward-rounded IEEE-754 binary64 verifier mechanics.* Because XLA CPU JIT can incur up to 6.92 ULPs on $tanh$ and 134 ULPs on log-normal CDF, and SciPy's `erfc` can exceed 300 ULPs near $z = 25.4$, the NumPy verifier avoids external error-function kernels completely. Basic operations shift outward by 1 ULP via `np.nextafter`; reductions apply Higham's $gamma_n = n u / (1 - 2 n u)$ bound (plus $n eta_"min"$) and Rump's midpoint-radius matrix multiplication @rump1999intlab; host $exp$, $log$, $log(1+x)$, and scalar C `math.tanh` are widened by 4 ULPs. Backward propagation maintains interval cotangents $[underline(Lambda)_v, overline(Lambda)_v]$, absorbs collapsed slope intervals into the intercept, absorbs derivative remainders $(phi'(d^*) - a)(z - d^*)$ on tangents, and evaluates crossing $tanh$ critical points via $z^* = log(1 + sqrt(1 - a)) - 1/2 log(a)$. Partition validation verifies binary64 containment, pairwise interior disjointness, and recursive guillotine coverage with zero volume tolerance. For $J(lambda, w)$, low decay uses alternating Taylor series (degree 15 lower / 16 upper; truncation $< 7.3 times 10^(-19)$), while the tail regime evaluates $op("erfcx")(z)$ via a positive Kummer series ($K = 36$) on $[0, 2)$ and alternating Laplace continued fractions ($C_60 / C_61$ on $[2, 4)$, $C_24 / C_25$ on $[4, 26)$, $C_12 / C_13$ on $[26, infinity)$). Peak summation uses Dekker-Veltkamp / Knuth double-double arithmetic ($approx 106$-bit precision) with a pure interval fallback whenever $|a_j|, |x_j^*|, |y_j^*| >= 10^140$.

*100D active-subspace IEEE-754 certification and non-log-concave surrogate.* Given float64 $hat(Q)_r in RR^(d times r)$, enclosing $Delta_Q = hat(Q)_r^top hat(Q)_r - I_r$ gives $epsilon_Q >= norm(Delta_Q)_F$. For $epsilon_Q < 0.5$, the exact polar factor $Q_r^* = hat(Q)_r (hat(Q)_r^top hat(Q)_r)^(-1/2)$ is orthonormal with $op("col")(Q_r^*) = op("col")(hat(Q)_r)$ and $norm(Q_r^* - hat(Q)_r)_2 <= delta_Q := epsilon_Q / (1 + sqrt(1 - epsilon_Q))$. For each box tangent $bar(eta)_k$ with $v_k = tilde(X)^top (y_"obs" - sigma(bar(eta)_k))$, enclosing $a_k^* = (Q_r^*)^top v_k$ within $hat(Q)_r^top v_k plus.minus delta_Q norm(v_k)_2$ and applying orthogonal-projection optimality yields $norm(b_k^*)_2^2 = min_(u in op("col")(hat(Q)_r)) norm(v_k - u)_2^2 <= norm(v_k - hat(Q)_r tilde(a)_k)_2^2$ without cancellation. By the same projection property, $E^* (E^*)^top prec.eq hat(E)_"amb" hat(E)_"amb"^top$ for $hat(E)_"amb" = tilde(X) - hat(A)_r hat(Q)_r^top$; enclosing $hat(M) = I_N + 1/4 hat(E)_"amb" hat(E)_"amb"^top$, certifying the polar defect $delta_V$ and eigen-residual $rho_"eig"$ of its float64 eigendecomposition, and applying Weyl's theorem yields $lambda_i(hat(M)) in [hat(lambda)_i - tau, hat(lambda)_i + tau]$ with $tau = rho_M + rho_"eig" + delta_V (norm(M_"mid")_F + max_i |hat(lambda)_i|)$, certifying $1/2 log det(I_(d-r) + 1/4 (E^*)^top E^*) <= 1/2 sum_i log^"hi"(lambda_i^"hi")$. Predictor perturbations satisfy $|phi(eta^*(z)) - phi(hat(eta)(z))| <= norm(eta^*(z) - hat(eta)(z))_1 <= delta_(phi,k)$ (typically $10^(-11)$ to $10^(-10)$), subtracted outward in $RR^r$. The certificate applies to the posterior defined by the input prior factor $L_0$ (not unfactored kernel Cholesky error). For non-log-concave Student-$t$ regression ($lambda_"max" = (nu + 1) / (8 nu tau^2)$, $P_+ = I - lambda_"max" E^top E succ 0$), setting $w_0 = 0$ and bounding $1/2 g_E(z)^top P_+^(-1) g_E(z)$ by a global constant $c_"res,upper"$ via $|phi_i'| <= G_"max"$ yields the traceable $RR^r$ upper surrogate $o_eta(eta_0 + A_r z) + c_"res,upper"$ and lower surrogate $o_eta(eta_0 + A_r z) - 1/2 log det P_-$.

*Posteriordb BLR QR standardization and analytical ceiling.* Let $X = Q R$ be the reduced QR factorization, $hat(beta)_"OLS" = R^(-1) Q^top y$, $r = norm(y - X hat(beta)_"OLS")^2 = 100.6109$, and $A = N - D - 1 = 94$. Under the exact bijection $beta = hat(beta)_"OLS" + e^s R^(-1) u$, $s = log sigma$ (Jacobian $e^(D s) / |det R|$ on top of $e^s$), dividing by the working base $Normal(0, I_5) times Normal(mu_s, 0.40^2)$ at $mu_s = 1/2 log(r / (N - D))$ gives $o(w) = g(s) - norm(beta)^2 / 200 <= g(s)$, where
$ g(s) = c - 1/200 e^(2 s) - A s - 1/2 r e^(-2 s) + 1/2 ((s - mu_s) / 0.40)^2, $
with $c = -D log 10 - 1/2 log(200 pi) - (N / 2) log(2 pi) - log|det R| + 1/2 log(2 pi dot 0.40^2)$. Checking $g'(-5) > 0$, $g'(5) < 0$, and $g''(s) < 0$ outside $[-5, 5]$ certifies that $sup_s g(s)$ lies in $[-5, 5]$; monotone interval bounds over 10,000 subintervals give $M_"global" = -193.8414$ (yielding $approx 16.2\%$ acceptance even under unpartitioned prior rejection).

#heading(level: 1, numbering: none)[Appendix C: Numerical Verification and Regression Audit]

*Regression suite (28 test functions, 35 subtests, all passing).* The suite covers 9 numerical, RNG, primitive-validation, and target-match tests; 8 IEEE-754 stress tests comparing ultra-narrow boxes ($h = 2^(-54), s = 10^(-8) h$) and large-shift tilted masses ($M = 2^34, 10^10$) against 50-digit decimal oracles alongside peak cancellation, captured-constant, wide-box, and crossing-$tanh$ BNN checks; ancestor-box provenance, active-subspace exactness, 100D polar/Weyl certification, and non-Gaussian prior soundness; 7 soundness counterexample regressions (transposed contraction axes, large-anchor peak fallback, extreme-domain crossing $tanh$, $op("erfcx")(25.4)$ vs. 256-bit MPFR, overlapping/gapped partition rejection, dense-GP exterior support at $R_sigma in {11.5, 13.5}$ and tiny residual singular values, 100D mixture-weight consistency, and scale-$10^(-14)$ Cauchy bounds plus small-slope inverse-CDF sampling); and 3 sparse-hub regressions (analytic hierarchical Gaussian, $d = 202$ logistic, and $d = 102$ Student-$t$).

*Standalone 50-decimal-digit `mpmath` (v1.4.1) audit.*
- _Host math-library ULPs:_ Across 2,000 test points/function (NumPy 2.5.5, Linux x86\_64), maximum empirical errors are 0.500 ULP ($exp$), 0.499 ULP ($log$), 0.634 ULP ($log(1+x)$), and 0.500 ULP (scalar $tanh$), well inside the 4-ULP margin.
- _Primitives:_ Across 168 points spanning all four $op("erfcx")$ regimes ($[0, 2)$, $[2, 4)$, $[4, 26)$, $[26, 10^4]$, including $z = 25.4$), interval $op("erfcx")$ records zero violations (max relative width $3.06 times 10^(-12)$); across 85 tilted 1D Gaussian stress boxes ($h = 2^(-40)$, $|a| = 50$), certified log-mass records zero violations (max width $9.09 times 10^(-13)$).
- _Partition-level cross-check:_ On five partitions from @tab:ieee754 (6D BLR, 4D GMM, 4D Student-$t$, 16D LogReg $K = 128$ and $K = 512$ with $Q$), recomputing every leaf integral, ancestor minimum, exterior slab, and $op("logsumexp")$ purely in 50-digit `mpmath` confirms $log L_"cert" <= log L_"mp" <= log U_"mp" <= log U_"cert"$ on every partition, with outward margins $log L_"mp" - log L_"cert" in [8.83 times 10^(-14), 1.31 times 10^(-12)]$ nats and $log U_"cert" - log U_"mp" in [8.58 times 10^(-14), 4.80 times 10^(-13)]$ nats.

#heading(level: 1, numbering: none)[Appendix D: Secondary Ablations and Sensitivity Studies]

*Complete $2 times 2 times 2$ factorial ablation ($Q times "split" times alpha$-CROWN).* @tab:factorial evaluates all eight combinations of $Q in {"No", "Yes"}$, split rule (Gap vs. Var), and $alpha$-CROWN ($alpha in {0, 24}$) on the 4D, 8D, and 16D ($K = 128, 512$) logistic regression targets from @tab:scaling alongside independent 5 × 400,000-draw Prior-IS references ($log Z_"ref" = -16.458 plus.minus 0.004$ at 4D, ESS/n 16.5%; $-17.235 plus.minus 0.003$ at 8D, 20.6%; $-17.185 plus.minus 0.005$ at 16D, 10.4%). All 32 enclosures contain $log Z_"ref"$. At 4D, $Q$ + Var accounts for most gains (68.95% acceptance, 1.57 nats vs. 55.31%, 2.46 nats baseline), while $alpha = 24$ lifts acceptance to 70.65% ($log U_"tot"$ $-0.019$ nats) but widens total width by $+0.082$ nats via $log L_"tot"$. At 8D with $Q$ + Var, all three factors help ($Q$: $+6.31$ pp, Var: $+2.74$ pp, $alpha$: $+3.99$ pp, $-1.478$ nats). At 16D, $alpha$-CROWN is completely inactive ($Delta W_alpha = 0.000$) because inherited parent planes on the top-24 boxes already beat fresh midpoint planes by 1.18 nats median (up to 4.13 nats), so 6-step Adam from $alpha = 0$ retains the inherited planes via Theorem 2.

#figure(
  include "../results/tables/table_factorial_ablation.typ",
  caption: [Complete $2 times 2 times 2$ factorial ablation ($Q times "split" times alpha$-CROWN) on 4D, 8D, and 16D Bayesian logistic regression ($N = 24$, 3 seeds of 4,096 proposals). $Delta W_alpha = W(alpha = 24) - W(alpha = 0)$ isolates $alpha$-CROWN holding $Q$ and split rule fixed. All 32 enclosures contain the independent Prior-IS reference $log Z_"ref"$.],
) <tab:factorial>

*Concentrated, non-prior-dominated logistic regression.* We test $N = 10 d$ with unscaled $X_(i j) ~ Normal(0, 1)$ ($d in {4, 8, 12, 16}$, $Normal(0, I_d)$ prior) using an exact MAP-centered orthogonal shift $theta = mu_"work" + sigma_0 Q z$ ($mu_"work" = sigma_0^2 g$, $g = nabla o(hat(theta))$) and global concavity ceiling $M_"global" = o(hat(theta)) - g^top hat(theta) + 1/2 sigma_0^2 norm(g)_2^2$, compared against Prior-IS and Laplace Student-$t_10$ IS references (5 × 400,000 draws; ESS/n 37.2% to 90.9%, SD $<= 0.001$ nats). In @tab:concentrated, MAP-centered CROWN-OS\* achieves 59.51% acceptance (up from 6.97% without centering) and a 2.25-nat certified enclosure at 4D (Prior-IS ESS/n 1.33%). At 8D to 16D, Prior-IS collapses (ESS/n $0.02\%$ to $0.0004\%$, bias up to $-8.41$ nats), while fixed-$K = 512$ full-$d$ CROWN-OS\* remains certified containing $log Z_"ref"$ but drops to $<= 0.02\%$ acceptance because $log_2 512 = 9$ splits cannot resolve a concentrated ball of radius $approx 0.2$ across $d >= 8$ isotropic axes.

#figure(
  include "../results/tables/table_concentrated_logreg.typ",
  caption: [Concentrated logistic regression ($N = 10 d$, unscaled $X_(i j) ~ Normal(0, 1)$) comparing MAP-centered rotated CROWN-OS\* (outward-rounded IEEE-754 enclosures, $K = 256$ at 4D and $K = 512$ at 8D--16D, 12,288 proposals) against Prior-IS (5 × 400,000 draws) and Laplace Student-$t_10$ IS reference $log Z_"ref"$. All four certified enclosures contain $log Z_"ref"$ with zero violations.],
) <tab:concentrated>

*Pre-whitening rotation $Q$ and $alpha$-CROWN ablation on correlated posteriors.* On AR(1) logistic regression ($N = 32$, $Sigma_(i j) = 0.85^(|i-j|)$, $sigma_0 = 1.2$, $K = 128$, $d in {4, 6, 8}$; @fig:prewhiten, @tab:prewhiten), rotation $Q$ alone gives population acceptance ratios of 1.78 (4D), 1.33 (6D), and 2.80 (8D), lifting observed acceptance from 8.11% to 14.64% (4D), 1.64% to 2.10% (6D), and 0.26% to 0.79% (8D) while widening enclosures at 6D and 8D. Adding the $alpha$-CROWN/variance-split bundle (without lower-bound $alpha$-CROWN) yields mixed acceptance changes and lower short-batch throughput but shrinks width across every dimension (up to 1.89× at 6D and 1.71× at 8D), giving 1.33× to 2.81× more draws and 1.46× to 2.74× tighter widths than axis-aligned CROWN-OS\*.

#figure(
  image("../results/figures/fig3_prewhitening_ablation.svg", width: 96%),
  caption: [Ablation of pre-whitening orthogonal rotation $Q in O(d)$ and the $alpha$-CROWN/variance-split bundle on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$). Rotating into principal posterior curvature accounts for most of the acceptance gain over axis-aligned CROWN-OS\*, while the $alpha$-CROWN bundle tightens the double-precision enclosure width at every dimension.],
) <fig:prewhiten>

#figure(
  include "../results/tables/table_prewhitening.typ",
  caption: [Pre-whitening rotation $Q$ and $alpha$-CROWN ablation on correlated Bayesian logistic regression ($rho = 0.85$, $K = 128$, 3 seeds of 4,096 proposals; $log U_"tot"$ rounded upward, widths from raw endpoints).],
) <tab:prewhiten>

*$op("asinh")$ coordinate warp on heavy-tailed Student-$t$ priors.* Under the exact bijection $theta_j = mu_j + sqrt(nu) s_j sinh(z_j)$, the Student-$t(nu)$ prior becomes globally strictly log-concave with exponential tails:
$ log p_(z,j)(z_j) = log Gamma((nu + 1) / 2) - 1/2 log pi - log Gamma(nu / 2) - nu log cosh(z_j), $
so $R_z = 20$ covers $|theta| <= 2.4 times 10^8$. We compare _pure $op("asinh")$ $z$-CROWN_ (composing concave logistic tangents with sound linear bounds on $sinh(z)$) and _$op("asinh")$-chart + $theta$-CROWN_ (partitioning in $z$-space, bounding likelihood in $theta$-space) in @tab:asinh-warp (16,384 proposals/run, 0 violations, 100% containment of 5 × 400,000-draw Prior-IS $log Z_"ref"$). The warp eliminates exterior tail draws completely (0 vs. 16,243 for unwarped 4D Cauchy and 9,471 for 4D $t_3$) and trims 6D $t_5$ width from 46.84 to 43.59 nats, but exponential curvature $sinh''(z) = sinh(z)$ widens pure $z$-CROWN enclosures (41.43 nats on 4D Cauchy, 67.52 nats on 6D $t_5$), while $theta$-CROWN on giant shells still falls back to $M_"global" = 0$, leaving 4D Cauchy at 0.01% acceptance.

#figure(
  include "../results/tables/table_asinh_warp.typ",
  caption: [Comparison of unwarped $theta$-space vs. $op("asinh")$ coordinate warp ($theta_j = sqrt(nu) s_j sinh(z_j)$) on heavy-tailed logistic regression (16,384 proposals per run, zero violations, all enclosures contain independent Prior-IS $log Z_"ref"$). The $op("asinh")$ warp eliminates exterior tail draws (0 vs. up to 16,243), but shifts tail difficulty into exponential likelihood curvature ($z$-CROWN) or wide-shell tilt blowup ($theta$-CROWN).],
) <tab:asinh-warp>

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
