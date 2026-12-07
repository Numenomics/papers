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

#show table: set text(size: 7.4pt)
#show table: set par(justify: false)
#set table(inset: (x: 3.5pt, y: 2.3pt))
#show figure: set block(spacing: 0.7em)

= Introduction

Standard Bayesian inference relies on asymptotic MCMC such as NUTS @hoffman2014nuts, which scales to high-dimensional smooth posteriors but produces correlated draws, lacks finite-time total-variation guarantees, can trap in isolated modes, and provides no deterministic bounds on the marginal likelihood $Z$. Finite-time exact samplers draw independent samples from $pi(x) = ptilde(x) / Z$ with zero burn-in and zero discretization bias.

General-purpose continuous exact frameworks such as OS\* @dymetman2012osstar and A\* sampling @maddison2014astar refine piecewise upper envelopes over partitioned domains. Earlier exact methods restrict to 1D log-concave or $T$-concave targets @gilks1992ars @hormann1995tdr @hormann2004automatic @martino2011generalization, need problem-specific couplings or drift bounds @propp1996cftp @murdoch1998exact @kendall2004geometric @beskos2005exact @pollock2020scale, or apply zeroth-order interval arithmetic on compact boxes @moore1966interval @moore2009interval @sainudiin2013autovalidating. Zeroth-order bounds suffer from interval dependency @neumaier1990interval @kearfott1996rigorous and flatten local slopes to constants, incurring an $O(exp(d w norm(nabla o)))$ volume penalty on boxes of width $w$.

In neural verification, backward linear bound propagation (CROWN @zhang2018crown, DeepPoly @singh2019abstract, auto_LiRPA @xu2020autolirpa, $alpha,beta$-CROWN @xu2021fast @wang2021beta) computes affine bounds $a_L^top x + c_L <= f(x) <= a_U^top x + c_U$ on any box $B = [l, u]$ in one backward pass, preserving affine correlations and tightening local slack from $O(w)$ to $O(w^2)$ on smooth subgraphs.

We unite these lines in CROWN-OS\*, pairing automated backward linear bound propagation for general differentiable targets ($d <= 16$) with outward-rounded IEEE-754 certification and three structured extensions:
1. _Automated backward CROWN-OS\* with piecewise-tilted Gaussian integration ($d <= 16$)._ We propagate sign-switched linear bounds through affine, nonlinear unary, and bilinear primitives @mccormick1976computability, absorb each cell's tilt $a_k^top x$ into a factorized Gaussian prior in $O(d)$ time @maechler2012accurately @robert1995simulation, and cover $RR^d$ without truncation via disjoint exterior tail slabs.
2. _Affine-fused pre-whitening, two-sided $alpha$-CROWN, and variance-weighted splitting._ Symbolic affine fusion removes $O(sqrt(d))$ forward IBP inflation under orthogonal rotation $Q in O(d)$. Sound $alpha$-CROWN tangent optimization @xu2021fast tightens upper and lower bounds alongside variance-weighted two-point axis selection and clamped tilted-mean cuts.
3. _Outward-rounded IEEE-754 binary64 evidence enclosures._ A standalone NumPy verifier re-certifies fixed partitions and 100D active-subspace decompositions without heuristic padding or FPU state mutation @rump1999intlab.
4. _Structured high-dimensional and non-Gaussian extensions._ Active-subspace decomposition $Q = [Q_r, Q_perp]$ scales to $d = 100$ on low-rank GP and GLM targets; 1D-factorized core-shell integration handles Laplace and Student-$t$ priors in 4D to 6D; and sparse-hub factorization certifies hierarchical factor graphs up to $d = 502$.

= Related work

Univariate exact samplers (ARS @gilks1992ars, TDR @hormann1995tdr @hormann2004automatic, GARS @martino2010generalized @martino2011generalization) build piecewise-exponential envelopes for 1D densities, entering multivariate models only inside Gibbs steps, while CFTP @propp1996cftp @murdoch1998exact @kendall2004geometric and exact diffusions @beskos2005exact @pollock2020scale require model-specific monotonicity or drift bounds. The Moore Rejection Sampler @sainudiin2013autovalidating uses compact-domain interval arithmetic @moore2009interval, and Beutner et al. @beutner2022guaranteed bound probabilistic programs via interval and linear relaxations. Multivariate log-concave tangent envelopes @leydold1998rejection @evans1998random @gorur2011concave are instantiated in $RR^r$ by our 100D log-concave active-subspace envelope. OS\* @dymetman2012osstar, A\* sampling @maddison2014astar, and ADAPART @kuck2019approximating generalize adaptive upper-bound sampling; classical A\* collapses regional linear bounds into scalar ceilings over a coupled Gumbel base, whereas CROWN-OS\* automates backward CROWN propagation and absorbs cell-specific linear tilts analytically into factorized Gaussian bases inside OS\*.

Nested Sampling @skilling2006nested and SunBURST @wolfson2026sunburst estimate $log Z$ stochastically or via Laplace approximations without exact draws or deterministic enclosures. In neural verification (IBP @gowal2018effectiveness, CROWN @zhang2018crown, DeepPoly @singh2019abstract, auto_LiRPA @xu2020autolirpa), floating-point rounding can break real-arithmetic bounds @jia2021exploiting; we therefore separate fast double-precision partition search from outward-rounded IEEE-754 certification under documented ULP bounds @rump1999intlab.

= Mathematical formulation and theory

== Target decomposition and unbounded $RR^d$ coverage

Consider an unnormalized posterior on $RR^d$ with factorized Gaussian prior $exp(i(x)) = Normal(x; mu_0, diag(sigma_0^2))$, differentiable log-likelihood graph $o(x)$, and known global ceiling $M_"global" >= sup_(x in RR^d) o(x)$:
$ ptilde(x) = exp(i(x) + o(x)), quad i(x) = sum_(j=1)^d i_j(x_j), quad Z = integral_(RR^d) ptilde(x) dif x. $ <eq:target>
For discrete Bernoulli/Categorical likelihoods and fixed-scale regressions (dropping additive constants), $M_"global" = 0$; unknown-scale continuous models require a model-specific ceiling (e.g., posteriordb BLR in Appendix B). We split $RR^d = Omega_0 union.sq Omega_"tail"$ with wide core box $Omega_0 = product_(j=1)^d [L_(0,j), U_(0,j)]$ ($mu_0 plus.minus R sigma_0$, $R in [5.5, 8]$), maintain a finite partition $cal(P) = {B_1, dots, B_K}$ of $Omega_0$ with linear upper bounds $o(x) <= a_k^top x + c_k$, and apply $o(x) <= M_"global"$ on $Omega_"tail"$.

#proposition(title: "Exact Unbounded Coverage via Disjoint Tail Slabs")[
  Define the $d$ pairwise-disjoint exterior slabs
  $ S_j := (product_(m=1)^(j-1) [L_(0,m), U_(0,m)]) times (RR without [L_(0,j), U_(0,j)]) times RR^(d-j), quad j = 1, dots, d. $
  Then $Omega_"tail" = union.sq.big_(j=1)^d S_j$. Letting $p_m = integral_(L_(0,m))^(U_(0,m)) exp(i_m(t)) dif t$, each slab has exact base probability $PP_0(S_j) = (1 - p_j) product_(m=1)^(j-1) p_m$, the total exterior envelope mass is
  $ U(Omega_"tail") = exp(M_"global") (1 - product_(j=1)^d p_j), $
  and drawing $X ~ exp(i(x)) |_(Omega_"tail")$ requires $O(d)$ time with zero rejections at the slab level.
]

In double precision, we evaluate $log U(Omega_"tail") = M_"global" + op("logsumexp")_j (log PP_0(S_j))$ to avoid $10^(-16)$ floor inflation on wide cores (proof in Appendix A).

== Sign-switched backward CROWN propagation and $alpha$-CROWN

Let the traced computation graph (a flat JAX `jaxpr`) of $o(x)$ have topologically ordered nodes $z_0 = x, z_1, dots, z_L = o(x)$ on box $B = [l, u]$. Forward IBP first computes certified intervals $z_t in [l^((t)), u^((t))]$ (midpoint $m^((t))$, radius $r^((t))$). For purely affine subgraphs reachable from $x$ before the first nonlinearity (such as $X (mu_0 + sigma_0 dot.o (Q z))$), symbolic affine fusion via `jax.linearize` evaluates $[A_t m_x + b_t - |A_t| r_x, A_t m_x + b_t + |A_t| r_x]$ (padded by $epsilon_"sound"$), eliminating $O(sqrt(d))$ interval-dependency inflation.

Backward linear accumulation then maintains an affine upper bound on $s dot z_L$ for $s in {+1, -1}$:
$ s dot z_L <= sum_v chevron.l Lambda_v, v chevron.r + c, $ <eq:invariant>
initialized at $Lambda_(z_L) = s, c = 0$, eliminating $z_t$ from $t = L$ to $1$:
- _Affine_ ($z_t = W z_"in" + b$): via `jax.vjp` at zero, $Lambda_"in" <- Lambda_"in" + W^top Lambda_t$, $c <- c + chevron.l Lambda_t, b chevron.r$.
- _Nonlinear unary/binary_ ($z_t = phi(z_s)$ with $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ on $[l^((s)), u^((s))]$): split $Lambda_t^+ = max(Lambda_t, 0)$, $Lambda_t^- = min(Lambda_t, 0)$ and set
  $ Lambda_s <- Lambda_s + Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), quad c <- c + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r. $
  Supported primitives enforce domain-valid intervals: $v^2, exp(v), op("softplus")(v), max(v, c), tanh(v)$ on $RR$; $log(v), sqrt(v)$ on $v > 0$; $log(1 + v)$ on $v > -1$; and $op("logaddexp")(u, v) = u + op("softplus")(v - u)$. Unrecognized primitives, non-double casts, or zero divisors are rejected. Convex primitives use secant above and tangent below (concave reversed; crossing $tanh$ uses exact stationary-point intercepts, Appendix B).
- _Bilinear_ ($z_t = z_(s_1) dot.o z_(s_2)$ or contractions @mccormick1976computability): $Lambda_(s_1) <- Lambda_(s_1) + Lambda_t dot.o m_2$, $Lambda_(s_2) <- Lambda_(s_2) + Lambda_t dot.o m_1$, $c <- c - chevron.l Lambda_t, m_1 dot.o m_2 chevron.r + chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r$.

#theorem(title: "Soundness of Sign-Switched Backward CROWN Propagation")[
  Suppose every forward IBP interval satisfies $z_t(x) in [l^((t)), u^((t))]$ for all $x in B$, and every unary relaxation satisfies $underline(alpha) v + underline(beta) <= phi(v) <= overline(alpha) v + overline(beta)$ for all $v in [l^((s)), u^((s))]$. Then at termination, the returned pair $(a_B, c_B) := (Lambda_(z_0), c)$ satisfies $o(x) <= a_B^top x + c_B$ for all $x in B$ when $s = +1$, and $o(x) >= -a_B^top x - c_B$ for all $x in B$ when $s = -1$.
]

To tighten off-center tangents @xu2021fast, an unconstrained vector $alpha in RR^(n_alpha)$ parameterizes each tangent contact $d^* = l + sigma(alpha)(u - l) in [l, u]$ (and crossing-ReLU lower slope $underline(alpha) = sigma(alpha) in [0, 1]$, $underline(beta) = c(1 - underline(alpha))$).

#theorem(title: "Soundness and Monotonicity of Two-Sided alpha-CROWN")[
  Let $(a_B(alpha), c_B(alpha))$ be the affine bound produced by backward CROWN propagation in exact real arithmetic with parameter vector $alpha in RR^(n_alpha)$ and sign $s in {+1, -1}$ on box $B = [l, u]$. Then:
  1. *Soundness:* For every $alpha in RR^(n_alpha)$ and every $x in B$, $o(x) <= a_B(alpha)^top x + c_B(alpha)$ when $s = +1$, and $o(x) >= -a_B(alpha)^top x - c_B(alpha)$ when $s = -1$.
  2. *Monotonic tightening:* Let $(a_k^((0)), c_k^((0)))$ be any existing sound upper bound on $B_k$ with tilted log-mass $log U_k^((0))$, and let $alpha^((0)), dots, alpha^((T)) in RR^(n_alpha)$ be any finite sequence of parameter iterates. Selecting $(a_k^*, c_k^*) = arg min_({(a_k^((0)), c_k^((0)))} union {(a_B(alpha^((t))), c_B(alpha^((t))))_(t=0)^T}) log U(B_k; a, c)$ preserves pointwise soundness and guarantees $log U(B_k; a_k^*, c_k^*) <= log U_k^((0))$. Symmetrically, for $s = -1$, maximizing $log L(B_k; -a, -c)$ over any existing sound lower bound and any finite set of iterates preserves pointwise lower-bound soundness and never decreases $log L(B_k)$.
]

Proofs of Theorems 1 and 2 are in Appendix A. In practice, we run $T = 6$ projected Adam steps (lr $0.8, beta_1 = 0.8, beta_2 = 0.99, alpha in [-6, 6]$) on the top-$M = 24$ boxes at dyadic checkpoints $K in {M, 2M, dots, K_"max"}$ (and symmetrically for $s = -1$ on non-log-concave/BNN targets). Double-precision search uses $epsilon_"sound" = 10^(-12)$; Section 3.4 removes heuristic padding via outward-rounded certification.

== Tilted Gaussian integration, piecewise-tilted OS\*, and splitting

Absorbing $a_k^top x$ into the factorized Gaussian prior shifts coordinate means to $tilde(mu)_(k,j) = mu_(0,j) + sigma_(0,j)^2 a_(k,j)$:
$ log U(B_k) = c_k + sum_(j=1)^d [ a_(k,j) mu_(0,j) + 1/2 sigma_(0,j)^2 a_(k,j)^2 + log(Phi(tilde(u)_(k,j)) - Phi(tilde(l)_(k,j))) ], $ <eq:box-mass>
with $tilde(l)_(k,j) = (l_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$ and $tilde(u)_(k,j) = (u_(k,j) - tilde(mu)_(k,j)) / sigma_(0,j)$. Anchoring at $y^* = clip(sigma_(0,j) a_(k,j), y_l, y_u)$ avoids cancellation @maechler2012accurately, reducing each coordinate to $J(lambda, w) = integral_0^w exp(-lambda t - 1/2 t^2) dif t$ (16-point Gauss-Legendre or $op("erfcx")$); exact draws use local inverse-CDF, uniform rejection, or Robert's exponential rejection @robert1995simulation (Appendix B).

Unlike fixed-base Gumbel A\* @maddison2014astar, static two-phase piecewise-tilted OS\* @dymetman2012osstar freezes partition $cal(P)_K$ and lets child boxes adopt independent tilts without nested envelopes.

#proposition(title: "Exactness of Static Two-Phase Piecewise-Tilted OS*")[
  Let $cal(P)_K = {B_1, dots, B_K}$ be any finite partition of $Omega_0$ (disjoint up to Gaussian null sets) with pointwise sound upper bounds $overline(p)_k (x) >= ptilde(x)$ on $B_k$, paired with the exterior envelope $overline(p)_"tail" (x) = exp(i(x) + M_"global") >= ptilde(x)$ on $Omega_"tail"$. Suppose $0 < Z <= U_"tot" (cal(P)_K) < infinity$, where $U_"tot" (cal(P)_K) = sum_(k=1)^K U(B_k) + U(Omega_"tail")$, and define the global mixture proposal $q(x) = overline(p)(x) / U_"tot" (cal(P)_K)$. Draw $X ~ q$ independently and accept with probability $ptilde(X) / overline(p)(X)$. Then accepted draws are exact i.i.d. samples from $pi(x) = ptilde(x) / Z$ regardless of whether child envelopes sit pointwise below parent envelopes, and rejection sampling terminates almost surely with geometric waiting time of mean $U_"tot" (cal(P)_K) / Z$ (a fixed proposal batch $N$ can still accept zero draws with probability $(1 - Z / U_"tot")^N$).
]

To refine $cal(P)$, we select $k^* = arg max_k log U(B_k)$, compute exact truncated-normal moments of $tilde(q)_(k,j)$,
$ EE_(tilde(q)_k)[x_j] = tilde(mu)_(k,j) + sigma_(0,j)(r_(l,j) - r_(u,j)), quad Var_(tilde(q)_k)(x_j) = sigma_(0,j)^2 [1 + tilde(l)_(k,j) r_(l,j) - tilde(u)_(k,j) r_(u,j) - (r_(l,j) - r_(u,j))^2], $ <eq:box-moments>
probe $hat(x)_k^(plus.minus) = clip(EE_(tilde(q)_k)[x] plus.minus 1/2 s_k, l_k, u_k)$ ($s_(k,j) = sqrt(max(Var_(tilde(q)_k)(x_j), 10^(-12)))$), and bisect along
$ j^* = arg max_(j in {1, dots, d}) [ w_"eff",j dot 1/2 (|a_(k,j) - partial_j o(hat(x)_k^+)| + |a_(k,j) - partial_j o(hat(x)_k^-)|) + 10^(-3) w_"eff",j / sigma_(0,j) ], $ <eq:var-split>
where $w_"eff",j = sqrt(max(Var_(tilde(q)_k)(x_j), 10^(-12)) (u_(k,j) - l_(k,j)))$. Cuts occur at the midpoint (unimodal curvature) or at the _clamped tilted-mean split point_
$ m_(j^*) = clip(EE_(tilde(q)_k)[x_(j^*)], l_(k,j^*) + 0.2 w_(k,j^*), u_(k,j^*) - 0.2 w_(k,j^*)), $ <eq:tilted-cut>
for multimodal and BNN boxes.

#proposition(title: "Monotonic Nonincrease of Upper Mass via Candidate Selection")[
  When splitting $B_k = B_L union.sq B_R$, compute on each child $B_c in {B_L, B_R}$ the fresh CROWN bound $(a_"cr", c_"cr")$, the free forward IBP constant bound $(0, c_"ibp")$, the global ceiling constant $(0, M_"global")$, and the inherited parent bound $(a_k, c_k)$, and select the bound minimizing $log U(B_c)$. Then every child bound is pointwise sound and $U_"tot"(cal(P)_(t+1)) <= U_"tot"(cal(P)_t)$ on every split (with equality whenever the parent envelope is already exact on both children).
]

#theorem(title: "Deterministic Evidence Enclosures in Exact Arithmetic")[
  For any partition $cal(P) = {B_1, dots, B_K}$ of $Omega_0$, run backward CROWN propagation with $s = -1$ on each box $B_k$ to obtain $(a_(k,"neg"), c_(k,"neg"))$ satisfying $o(x) >= (-a_(k,"neg"))^top x - c_(k,"neg")$ on $B_k$, and let $L(B_k)$ be the larger of the resulting tilted lower box mass and the IBP lower box mass. Setting $L_"tot" = sum_(k=1)^K L(B_k)$ gives the exact-arithmetic deterministic enclosure $log L_"tot" <= log Z <= log U_"tot"$.
]

Proofs of Propositions 2 and 3 and Theorem 3 appear in Appendix A. Because lower bounds are recomputed on the final partition without inheritance and $Omega_"tail"$ contributes $0$ to $L_"tot"$ but $U(Omega_"tail") > 0$ to $U_"tot"$, enclosure width need not decrease monotonically on every split.

== Pre-whitening rotation $Q in O(d)$ and IEEE-754 certification

Standardizing $y = (x - mu_0) / sigma_0$ yields rotationally invariant base $Normal(0, I_d)$; eigendecomposing the negative log-posterior Hessian at a damped-Newton mode $hat(y)$ yields a frozen orthogonal $Q in O(d)$.

#proposition(title: "Exactness Under Frozen Orthogonal Pre-Whitening")[
  Let $Q in O(d)$ be any fixed orthogonal matrix ($Q^top Q = I_d$), and define $o_"rot"(z) := o(mu_0 + sigma_0 dot.o (Q z))$. Running CROWN-OS\* on target $exp(-1/2 norm(z)^2 - d/2 log(2 pi) + o_"rot"(z))$ and mapping accepted draws back via $x = mu_0 + sigma_0 dot.o (Q z)$ yields exact i.i.d. samples from $pi(x)$ with identical normalizing constant $Z$.
]

To remove $epsilon_"sound" = 10^(-12)$ from evidence bounds without FPU state mutation, a standalone NumPy verifier re-certifies fixed partitions ${(l_k, u_k)}$ and ancestor provenance $(l_("src",k), u_("src",k))$ in outward-rounded IEEE-754 binary64 using 1-ULP `np.nextafter` shifts, Higham summation, Rump interval matmul @rump1999intlab, 4-ULP host transcendental margins, interval-cotangent CROWN, binary64 guillotine validation, self-contained Taylor/Kummer/Laplace-CF $op("erfcx")$, and double-double peak sums (Appendix B).

#theorem(title: "Conditional Outward-Rounded IEEE-754 Evidence Enclosure")[
  Assume: (A1) IEEE-754 binary64 round-to-nearest-even semantics for $+, -, times, /, sqrt(dot)$; (A2) host $exp, log, log(1 + x)$, and scalar $tanh$ satisfy $<= 4$ ULPs on all finite evaluated inputs; (A3) the Kummer ($K = 36$), Laplace continued-fraction, degree-15/16 Taylor, double-double peak-sum, and $tanh$ critical-point evaluators satisfy their real-arithmetic bracketing bounds; and (A4) the computation graph, global ceiling $M_"global" >= sup_(x in RR^d) o(x)$, and validated guillotine partition $cal(P)$ with ancestor boxes $B_("src",k) supset.eq B_k$ are exact for the target. If the verifier returns finite $[log L_"cert", log U_"cert"]$, then $log L_"cert" <= log Z <= log U_"cert"$ holds in exact real arithmetic without heuristic padding.
]

== Structured extensions: active subspaces, non-Gaussian priors, and sparse hubs

Three structured pipelines extend exact inference past full-$d$ partitioning ($d <= 16$):

1. _Active-subspace decomposition ($d <= 100$)._ Standardize $theta = mu_0 + L_0 y$ ($y = Q_r z + Q_perp w$, $Q = [Q_r, Q_perp] in O(d)$) where $Q_r in RR^(d times r)$ spans the top-$r$ likelihood directions. For $tilde(o)(z, w) = sum_(i=1)^N phi_i(eta_(0,i) + (A_r z)_i + (E w)_i)$ with $E = tilde(X) Q_perp = U_E diag(s_E) V_E^top$:
   - _Log-concave:_ Global concavity at box tangent $bar(eta)_k$ gives $tilde(o)(z, w) <= c_k + a_k^top z + b_k^top w$ @leydold1998rejection @evans1998random @gorur2011concave, integrating $w ~ Normal(0, I_(d-r))$ analytically: $log U(B_k) = log U_z(B_k; a_k, c_k) + 1/2 norm(b_(k,E))_2^2$ with $w | (z in B_k) ~ Normal(V_E b_(k,E), I_(d-r))$. Global $(-lambda_"min")$-smoothness gives lower surrogate $tilde(o)(z, w_"map") - 1/2 norm(w_"map")_2^2 - 1/2 log det(I_(d-r) + lambda_"min" E^top E)$. At $d = 100$, Theorem 4 extends via polar-factor certification of $Q_r^*$, orthogonal projection for $norm(b_k^*)_2^2$, and Loewner/Weyl bounds for $log det$ (Appendix B).
   - _Non-log-concave smooth:_ For $phi_i'' in [-lambda_"min", lambda_"max"]$ with $P_+ = I - lambda_"max" E^top E succ 0$, Taylor's theorem gives conditional proposal $w | z ~ Normal(m_+(z), P_+^(-1))$ and traceable $RR^r$ surrogates (Appendix B).

#proposition(title: "Exactness of Active-Subspace Orthogonal-Complement CROWN-OS*")[
  Under either construction above, let $cal(P)_K$ partition $Omega_0^z subset RR^r$ with exterior slabs $Omega_"tail"^z times RR^(d-r)$ and conditional Gaussian proposals $w | (z, k)$. Drawing $(z, w)$ from the mixture on $RR^r times RR^(d-r)$, accepting with exact full-$d$ ratio $exp(tilde(o)(z, w) - overline(o)_k(z, w)) in [0, 1]$, and pushing forward via $theta = mu_0 + L_0 (Q_r z + Q_perp w)$ produces exact i.i.d. draws from $pi(theta)$ with identical normalizing constant $Z$.
]

Because the lower surrogate pays $1/2 log det(I_(d-r) + lambda_"min" E^top E)$ and the upper envelope retains a Jensen gap in $w$, widths do not vanish with $K$ unless $E = 0$. Setting $R_sigma$ so $log PP_0(Omega_"tail"^z) <= psi(z_"map") - 14$ keeps exterior mass negligible at large $N$.

2. _Core-shell 1D-factorized non-Gaussian priors._ Keeping CROWN on $o(theta)$ and integrating $p_(0,j)(t) exp(a_j t)$ in 1D handles Laplace priors exactly (2-segment split at $mu_j$) and Student-$t(nu)$ priors via exact piecewise-exponential bounds over $M = 28$ to $48$ $op("sinh")$-spaced breakpoints split at $mu_j$ and $mu_j plus.minus s_j sqrt(nu)$, using a compact core plus $2d$ outer slabs to prevent tilt overflow.

3. _Decoupled global-hub + local-block sparse factorization ($d <= 502$)._ For $ptilde(theta, x_1, dots, x_M) = p_0(theta) product_(m=1)^M p_0(x_m) exp(o_m(theta, x_m))$ with 2D hub $theta$ and $M$ conditionally independent 1D blocks of known variance, picking a shared slope $a_("shared",k,m)$ on each global cell $B_k$ and absorbing $delta_(k,m,j) = max_(theta in B_k)(a_(k,m,j) - a_("shared",k,m))^top theta$ into each local intercept decouples all $M$ blocks:
   $ log U(B_k) = log integral_(B_k) p_0(theta) exp(A_k^top theta) dif theta + sum_(m=1)^M log ( sum_(j=1)^(K_"loc") Z_(k,m,j) + Z_(k,m,"tail") ), quad A_k = sum_(m=1)^M a_("shared",k,m). $
   Each cell takes the tighter of this bound and $log PP_0(B_k) + M_"tot"$, followed by chunked IEEE-754 certification and hierarchical rejection sampling.

#algorithm(title: "alpha-CROWN-Accelerated Piecewise-Tilted OS*")[
  1. *Preprocess & trace:* Given $o$, prior $(mu_0, sigma_0)$, ceiling $M_"global"$, budget $K$, radius $R$, and optional damped-Newton rotation $Q in O(d)$, trace $o$ (or $o_"rot"$) once into parameterized forward IBP + backward $alpha$-CROWN $(l, u, alpha, s) |-> (a, c, c_"ibp")$.
  2. *Initialize:* Set $Omega_0 = [mu_"work" - R sigma_"work", mu_"work" + R sigma_"work"]$, compute $log U(Omega_"tail")$ via log-slabs, and bound $B_1 = Omega_0$ by $arg min {"CROWN", "IBP", "ceiling"}$.
  3. *Refine:* For $t = 1, dots, K - 1$, split $k^* = arg max_k log U(B_k)$ along @eq:var-split at midpoint or @eq:tilted-cut, keeping $arg min {"CROWN", "IBP", "ceiling", "parent"}$ by anchored @eq:box-mass. At dyadic $K_"cur" in {M, 2M, dots, K}$, run $T$ projected Adam steps on $alpha$ for the top-$M$ boxes, retaining the tighter bound (Theorem 2).
  4. *Lower bound & sample:* Run $s = -1$ across all $K$ boxes (plus $T$-step lower $alpha$-CROWN on top-$M$ non-log-concave/BNN boxes) to obtain $[log L_"tot", log U_"tot"]$. Draw $N$ box indices from $op("softmax")(log U(B_1), dots, log U(B_K), log U(Omega_"tail"))$, draw tilted truncated normals (or exterior slabs), verify domination $o(x) <= overline(o)(x) + 10^(-9)$ and interior lower planes, accept if $log u <= o(x) - overline(o)(x)$, and map back $x = mu_0 + sigma_0 dot.o (Q z)$ if rotated.
]

= Experimental evaluation

All runs execute in double-precision JAX (v0.12.1) on CPU. Across all suites, 1,374,208 proposals plus 30,000 IEEE-754 pointwise checks record zero soundness violations (max core upper gap $-2.10 times 10^(-6)$, min interior lower gap $+4.78 times 10^(-3)$ over 890,880 core proposals). Every method receives $(0, M_"global")$. Displayed enclosures round outward; widths use raw endpoints. Draws/s in Section 4.1 divides by preprocessing + build + sampling time (Section 4.2 includes lower-bound time; Sections 4.4 and 4.5 report sampling-stage throughput). We compare _$alpha$-CROWN-OS\*_ (dyadic 6-step $alpha$-CROWN on top-$M = 24$, variance-weighted splitting, affine-fused $Q$ on unimodal logistic regression, clamped tilted-mean cuts + lower $alpha$-CROWN on multimodal/BNN targets), _CROWN-OS\*_ (midpoint tangents, gradient-gap splitting), _Unrefined CROWN-OS\*_ ($K = 1$), and _IBP-OS\*_.

== Dimensional scaling, non-log-concave benchmarks, and refinement ($d <= 16$)

*Bayesian logistic regression (2D to 16D).* With $N = 24$, $1 / sqrt(d)$-scaled Gaussian design, $Normal(0, I_d)$ prior, $M_"global" = 0, R = 6, K = 128$ (plus $K = 512$ at 16D; 3 seeds of 4,096 proposals), $log Z approx -16.64$ stays prior-dominated (giving 5.09% acceptance even at $K = 1$, 16D). In @fig:scaling and @tab:scaling, IBP-OS\* collapses to 0.00% past 2D (width 409.52 to 447.93 nats at 16D). $alpha$-CROWN-OS\* boosts acceptance 2.1× to 2.9× from 6D to 16D, reaching 12.83% at 16D ($K = 512$, width 59.89 nats vs. 6.05% and 97.59 nats for axis-aligned CROWN-OS\*). Past 8D, 21 to 115-nat enclosures serve as looseness diagnostics rather than model-selection bounds.

#figure(
  image("../results/figures/fig1_scaling_logreg.svg", width: 80%),
  caption: [Dimensional scaling on Bayesian logistic regression ($N = 24$, $d in {2, dots, 16}$, $K = 128$). Left: acceptance rate (%). Right: double-precision enclosure width (nats). $alpha$-CROWN-OS\* reaches 12.03% in 16D at $K = 128$ (12.83% at $K = 512$), whereas IBP-OS\* collapses to 0.00% above 2D.],
) <fig:scaling>

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 1.0pt),
    table.header([*Dim*], [*$alpha$-CR Acc (%)*], [*$alpha$-CR Width*], [*$alpha$-CR [log L, log U]*], [*CR Acc (%)*], [*CR Width*], [*IBP Width*]),
    table.hline(stroke: 0.6pt),
    [2D], [85.73], [0.23], [[-17.42, -17.17]], [86.34], [0.21], [13.96],
    [4D], [70.65], [1.66], [[-17.76, -16.10]], [55.31], [2.46], [47.46],
    [6D], [33.15], [7.81], [[-23.25, -15.43]], [13.83], [11.17], [139.43],
    [8D], [24.46], [21.08], [[-36.90, -15.81]], [11.42], [24.12], [274.32],
    [10D], [11.23], [49.00], [[-65.14, -16.13]], [8.84], [63.41], [330.89],
    [12D], [9.68], [55.09], [[-68.86, -13.76]], [3.30], [74.49], [424.81],
    [16D], [12.03], [77.42], [[-92.44, -15.02]], [5.56], [114.74], [447.93],
    [16D ($K$=512)], [12.83], [59.89], [[-75.03, -15.13]], [6.05], [97.59], [409.52],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Dimensional scaling on 2D to 16D Bayesian logistic regression ($N = 24$, 3 seeds of 4,096 proposals; $K = 128$ plus $K = 512$ at 16D). Compares $alpha$-CROWN-OS\* ($alpha$-CR; bundles $Q$, variance splitting, and $alpha$-CROWN, inactive at 16D $K = 512$), axis-aligned CROWN-OS\* (CR), and IBP-OS\* (0.04% acceptance at 2D, 0.00% for $d >= 4$; Unrefined $K = 1$ CROWN ranges from 4.04% to 10.19% acceptance, 65.59 to 204.80-nat width). Zero violations.],
) <tab:scaling>

*Component attribution and concentrated regimes (Appendix D).* Three ablations isolate mechanisms: (1) the $2 times 2 times 2$ factorial ablation ($Q times "split" times alpha$-CROWN; @tab:factorial) shows all three help at 8D, whereas at 16D $alpha$-CROWN is inactive ($Delta W_alpha = 0.000$) because inherited parent planes beat fresh leaf midpoints by 1.18 nats median, leaving all 16D gains to $Q$ ($+4.85$ pp, $-29.52$ nats) and variance splitting ($+1.93$ pp, $-8.18$ nats); (2) on concentrated logistic regression ($N = 10 d$, unscaled $X$; @tab:concentrated), MAP-centered rotated CROWN-OS\* attains 59.51% acceptance and a 2.25-nat certified enclosure at 4D (Prior-IS ESS/n 1.33%), while at 8D to 16D Prior-IS collapses (bias up to $-8.41$ nats) and fixed-$K = 512$ full-$d$ CROWN-OS\* stays certified but drops to $<= 0.02\%$ acceptance; (3) on correlated AR(1) logistic regression ($rho = 0.85$), $Q$ drives 1.33× to 2.80× acceptance gains and the $alpha$/variance-split bundle trims widths up to 1.89× further.

*Non-log-concave and nonlinear benchmarks.* Without rotation $Q$, @tab:nonlogconcave evaluates a 4D 2-Mode GMM (exact $log Z = -3.2527$), 4D Student-$t$ regression ($N = 20, nu = 3$, 3 outliers), and 7D single-hidden-layer $tanh$/ReLU BNNs (2 hidden units, $N = 12$). On 4D GMM ($K = 128$), every enclosure brackets $-3.2527$ and two-sided $alpha$-CROWN + tilted-mean cuts shrink width 7.3× (33.4 to 4.6 nats) at 26.77% acceptance. On 4D Student-$t$, acceptance rises 6.7× at $K = 128$ (0.12% to 0.82%) and reaches 8.74% (4.8 nats) at $K = 512$. On 7D BNNs ($K = 256$), widths drop 14.5× ($tanh$: 479.1 to 33.1 nats) and 3.7× (ReLU: 494.6 to 133.2 nats) via $log L_"tot"$, while bilinear $h W_2$ slack keeps acceptance at 1.00% ($tanh$) and 0.08% (ReLU).

#figure(
  include "../results/tables/table_model_zoo.typ",
  caption: [Non-log-concave and nonlinear benchmarks ($K = 128$ on 4D GMM; $K = 128, 512$ on 4D Student-$t$; $K = 256$ on 7D BNNs; 3 seeds of 4,096 proposals; two-sided $alpha$-CROWN $M = 24, T = 6$ and clamped tilted-mean cuts on GMM/BNNs). Zero violations; all GMM intervals bracket exact $log Z = -3.2527$.],
) <tab:nonlogconcave>

*Enclosure refinement across $K$.* Without rotation $Q$ (@fig:conv, 1 seed of 2,048 proposals), $alpha$-CROWN-OS\* beats CROWN-OS\* and IBP-OS\* on all three 4D targets at $K = 512$: 0.98 vs. 1.30 nats (78.27% acceptance) on logistic regression, 4.79 vs. 5.03 nats (8.40%) on Student-$t$, and 2.18 vs. 10.88 nats (40.19%) on 2-Mode GMM.

#figure(
  image("../results/figures/fig2_enclosure_convergence.svg", width: 80%),
  caption: [Double-precision enclosure width (nats, $log_10$ scale) vs. $K in {1, 4, 16, 64, 128, 256, 512}$ (1 seed of 2,048 proposals). $alpha$-CROWN-OS\* outperforms standard CROWN-OS\* and IBP-OS\* at $K = 512$ on every target.],
) <fig:conv>

== Reference comparison against BlackJAX NUTS, Adaptive SMC, and posteriordb

We compare $alpha$-CROWN-OS\* against BlackJAX window-adapted NUTS @hoffman2014nuts (4 chains, 300 to 400 warmup, 400 to 500 draws/chain) and BlackJAX adaptive tempered SMC (512 particles, $Normal(0, 2.5^2 I_d)$ base, 5 RWM steps/temperature) on five benchmarks plus 6D posteriordb BLR (`sblrc`, $N = 100, D = 5$, unnormalized half-normal on $sigma > 0$), where exact QR standardization yields $o(w) = g(s) - norm(beta)^2 / 200$ and $M_"global" = -193.8414$ (Appendix B). We run NUTS and SMC on both raw and QR targets, scoring ESS and $hat(R)$ on constrained $(beta, sigma)$.

#figure(
  include "../results/tables/table_sota_posteriordb.typ",
  caption: [Single-seed comparison of $alpha$-CROWN-OS\* (4,096 proposals; $K = 128$ on 4D/12D LogReg and 4D GMM, $K = 256$ on 4D Student-$t$ and 7D $tanh$ BNN, $K = 64$ on posteriordb BLR; total wall time) vs. BlackJAX NUTS (min chain ESS) and Adaptive SMC (wESS/512). Zero violations.],
) <tab:sota>

In @tab:sota, NUTS delivers higher ESS in less time on smooth 12D logistic regression (2,616 min ESS in 3.0 s vs. 353 i.i.d. draws in 9.3 s), 4D Student-$t$, and 7D $tanh$ BNN, without exactness or evidence bounds. Isotropic SMC's stochastic $log hat(Z)$ deviates by 0.20 nats on 2-Mode GMM and 1.36 nats at 12D. On 2-Mode GMM, $alpha$-CROWN-OS\* draws 1,040 exact i.i.d. samples with mode-1 fraction 0.41 (true 0.404; NUTS 0.46, SMC 0.35). On 6D posteriordb BLR, $alpha$-CROWN-OS\* reaches 98.6% acceptance at $K = 64$ (4,039 i.i.d. draws in 16.0 s), enclosing $log Z in [-195.6925, -195.6455]$ (raw width 0.0469 nats; $+log 2$ under normalized half-normal) with max mean error $0.021 sigma$ and 1.7% relative SD error. On raw coordinates, NUTS gets 259 min ESS ($0.083 sigma$) and isotropic SMC fails ($211.9 sigma$, $log hat(Z) = -453.00$) from the $10^4$ scale mismatch; on the shared QR target, NUTS (QR) reaches 2,526 min ESS in 3.0 s ($0.041 sigma$), while SMC (QR) improves to $0.245 sigma$ but still overestimates $log hat(Z) = -195.18$ by 0.47 nats above our upper endpoint.

== Outward-rounded IEEE-754 enclosures (4D to 100D)

The standalone IEEE-754 binary64 verifier passes a 28-test / 35-subtest regression suite and a 50-digit `mpmath` audit of host ULPs, $op("erfcx")$, tilted integrals, and five full partitions with zero violations (Appendix C). Across six 4D to 16D benchmarks (@tab:ieee754, 30,000 pointwise checks), removing $10^(-12)$ padding shifts widths by $Delta W in [-5.91 times 10^(-10), -1.08 times 10^(-10)]$ nats in 1.3 to 4.3 s (5.6% to 30.8% of build time; 75× to 140× slower than warm compiled JAX at 7 to 15 ms). At $d = 100$ (@tab:ieee754-100d), polar defects stay within $delta_Q <= 3.2 times 10^(-14)$, Weyl margins within $tau <= 3.8 times 10^(-12)$, and width shifts within $[-2.11 times 10^(-10), -3.20 times 10^(-11)]$ nats. Dense 100D RBF-GP ($N = d = 100, K = 256$) certifies $log Z in [-71.240, -68.771]$ (2.47 nats) in 3.2 s (10.4% of setup + build) at 81.2% double-precision acceptance; the other four 100D runs certify in 0.7 to 1.7 s (3.6% to 5.9%), all with zero violations.

#figure(
  include "../results/tables/table_ieee754.typ",
  caption: [Outward-rounded IEEE-754 binary64 certification (no padding, ancestor provenance; variance split, midpoint cuts, $alpha$-CROWN off) vs. cold JAX pass across six 4D to 16D targets. $Delta W = W_"cert" - W_"fp64" < 0$ from removing $10^(-12)$ padding; Viol. checks 5,000 random points/benchmark (30,000 total).],
) <tab:ieee754>

#figure(
  include "../results/tables/table_ieee754_100d.typ",
  caption: [Outward-rounded IEEE-754 evidence certification at $d = 100$ (8,192 full-100D proposals/benchmark, 40,960 total) via polar-factor ($delta_Q <= 3.2 times 10^(-14)$) and Loewner/Weyl ($tau <= 3.8 times 10^(-12)$) bounds. Viol. is 0/0 on every run.],
) <tab:ieee754-100d>

== Scaling to $d = 100$, $d = 502$, and non-Gaussian priors

*Active-subspace decomposition ($d = 16$ to $100$).* Across 33 configurations (270,336 full-$d$ proposals, 0/0 violations at $-10^(-9)$ lower-gap tolerance) spanning logistic regression ($N = 24, K = 128$, $1 / sqrt(d)$ scaling), latent RBF-GP classification ($Sigma_0 = K$, lengthscale $0.35$, $r = 4, K = 256$, $N = 24$ and $N = d$), and non-log-concave Student-$t$ regression ($N = 12, nu = 4, r = 4, K = 256$), @fig:active-subspace and @tab:ieee754-100d summarize the scaling. On 16D logistic regression, active-subspace CROWN-OS\* ($r = 4$) triples acceptance over full-16D partitioning (11.6% to 35.0%) and shrinks width 32.4× (77.40 to 2.39 nats). At $d = 100$, $r = 4$ keeps enclosures within 2.89 to 2.99 nats on prior-dominated logistic regression (17.4% to 54.4% acceptance; six $r = 8$ runs on 32D to 100D AR(1)/isotropic designs yield 24.06 to 51.04 nats). On 100D dense RBF-GP ($N = d = 100$), four eigen-directions carry 99.58% of prior variance ($norm(E)_F^2 = 0.421$); with adaptive $R_sigma = 13.5$, acceptance reaches 81.2% (2.47-nat certified width, 6,771 sampling draws/s; 93.0% and 1.26 nats at $N = 24$). On 100D non-log-concave Student-$t$ regression, the quadratic-$w$ surrogate reaches 10.4% acceptance (5.53-nat double-precision width) in the low-rank regime and 4.4% (6.89 nats) in factor-plus-noise.

#figure(
  image("../results/figures/fig4_active_subspace_highd.svg", width: 80%),
  caption: [Active-subspace orthogonal-complement CROWN-OS\* across $d in {32, 64, 100}$ ($r = 4$). Left: double-precision acceptance (%). Right: enclosure width (outward-rounded binary64 for the five $d = 100$ classification runs in @tab:ieee754-100d, double precision otherwise). All six $r = 4$ regimes stay below 6.9 nats at $d = 100$.],
) <fig:active-subspace>

*Sparse-hub factorization ($d = 52$ to $502$).* On hierarchical logistic and Student-$t$ ($nu = 4$, 5% outliers) regression with 2D hub ($d_g = 2$) and $M in {50, 100, 200, 500}$ conditionally independent 1D blocks of known scale $sigma_m = 0.5$ ($n_m = 4$, 4,096 proposals/run; @tab:sparse-hub), hierarchical logistic acceptance declines gently from 50.7% at $d = 52$ (1.51-nat certified width) to 18.4% at $d = 502$ ($N = 2000$, $[-1351.90, -1348.37]$, 3.52 nats; 10.6 s build / 232.4 s IEEE-754 cert / 3.6 s sampling). Hierarchical Student-$t$ certifies $log Z$ across all $d$, moving from 8.1% (5.33 nats) at $d = 52$ to 0.12% (5 draws, 13.39 nats) at $d = 502$, with zero violations. This scaling relies specifically on conditional independence given a low-dimensional hub and known block variance.

#figure(
  include "../results/tables/table_sparse_hub.typ",
  caption: [Sparse-hub CROWN-OS\* benchmarks ($d = 52$ to $502$, $d_g = 2, d_"loc" = 1, n_m = 4$, 4,096 proposals/run, 32,768 total). Bld / Cert (s) reports build and chunked IEEE-754 certification times; Viol. is 0/0.],
) <tab:sparse-hub>

*Non-Gaussian priors (Laplace and Student-$t$).* @tab:nongaussian evaluates 1D-factorized non-Gaussian CROWN-OS\* across seven 4D and 6D benchmarks (16,384 proposals/run, 0/0 violations). Exact 2-segment Laplace integration gives 79.5% acceptance (1.71 nats) in 4D and 61.0% (5.63 nats) in 6D Bayesian Lasso logistic regression. Under Student-$t$ priors ($K = 512$), 4D logistic regression reaches 64.1% (1.36 nats) at $nu = 5$ and 10.1% (7.53 nats) at $nu = 3$, and double-heavy-tailed 4D Student-$t$ regression gets 3.0% (6.80 nats), while $O(R^(-nu))$ outer-shell volume limits 6D $nu = 5$ (1.2%) and 4D Cauchy (0.01%). As summarized in Appendix D, an exact $op("asinh")$ warp eliminates exterior tail draws (0/16,384) by turning Student-$t$ priors log-concave, but shifts difficulty into exponential curvature $sinh''(z) = sinh(z)$ (widening pure $z$-CROWN bounds) or wide-shell tilt fallback on Cauchy.

#figure(
  include "../results/tables/table_nongaussian_priors.typ",
  caption: [1D-factorized non-Gaussian prior CROWN-OS\* (16,384 proposals/run, 114,688 total). $R_c / R_o$ lists core/outer radii; Draws/s is sampling-stage throughput; Viol. is 0/0 at $-10^(-9)$ tolerance.],
) <tab:nongaussian>

= Discussion and conclusion

CROWN-OS\* trades asymptotic MCMC speed (where NUTS @hoffman2014nuts remains faster on smooth unimodal posteriors) for finite-time exact i.i.d. draws, zero Markov mode-trapping bias (a mode of mass $p$ still has miss probability $(1 - p)^n$ in $n$ draws), and deterministic evidence enclosures. Four structural limitations remain:
1. _Dimensional scaling._ Worst-case axis-aligned partitioning limits general dense targets to $d <= 16$ (and concentrated isotropic targets to $d <= 4$ at $K = 512$). Active-subspace scaling to $d = 100$ requires small residual curvature in $Q_perp$, and sparse-hub scaling to $d = 502$ requires conditional independence given a low-dimensional hub and known block variance.
2. _Bilinear BNN slack._ Two-sided $alpha$-CROWN and tilted-mean cuts tighten 7D BNN lower bounds 3.7× to 14.5×, but bilinear $h W_2$ products leave upper envelopes loose (0.08% to 1.00% acceptance); optimizing McCormick weights and adding split constraints ($beta$-CROWN @wang2021beta) is natural future work.
3. _Heavy-tailed priors and global ceilings._ Cauchy and higher-dimensional heavy-tailed priors remain outer-shell budget-limited even under $op("asinh")$ warping, and unknown-scale continuous likelihoods require model-specific ceilings $M_"global"$.
4. _Certification boundary._ Theorem 4 certifies evidence enclosures without heuristic padding up to $d = 100$ (and $d = 502$ for sparse-hub) under IEEE-754 binary64 and 4-ULP host transcendental margins; formal verification of host kernels is out of scope, and rejection sampling runs in double precision (0 violations across 1,374,208 proposals).

In conclusion, backward linear bound propagation with analytically tilted Gaussian integration turns OS\* into an automated exact sampler and deterministic evidence bounder on unbounded $RR^d$, certifying enclosures in 1.3 to 4.3 s for general targets ($d <= 16$) and extending via structured factorizations to 100D low-rank GP/GLM posteriors, 4D to 6D non-Gaussian priors, and 502D hierarchical factor graphs.

#heading(level: 1, numbering: none)[Appendix A: Proofs of Theoretical Results]

*Proposition 1.* Partitioning $RR^d without Omega_0$ by the smallest coordinate index $j^*$ with $x_(j^*) in.not [L_(0,j^*), U_(0,j^*)]$ produces pairwise-disjoint slabs $S_1, dots, S_d$. Factorized $exp(i(x))$ gives $PP_0(S_j) = (1 - p_j) product_(m < j) p_m$, telescoping to $sum_(j=1)^d PP_0(S_j) = 1 - product_(j=1)^d p_j$ and $U(Omega_"tail") = exp(M_"global")(1 - product_j p_j)$. Sampling draws $j^* prop PP_0(S_j)$, truncated coordinates on $[L_(0,m), U_(0,m)]$ ($m < j^*$), half-line exit $x_(j^*) in.not [L_(0,j^*), U_(0,j^*)]$, and unconstrained draws for $m > j^*$. #h(1fr) $square$

*Theorem 1.* Backward induction on $t = L, dots, 1$ in reverse topological order preserves @eq:invariant: initialization holds with equality ($s dot z_L = chevron.l Lambda_(z_L), z_L chevron.r$). For affine $z_t = W z_"in" + b$, $chevron.l Lambda_t, z_t chevron.r = chevron.l W^top Lambda_t, z_"in" chevron.r + chevron.l Lambda_t, b chevron.r$. For unary $z_t = phi(z_s)$, $Lambda_t^+ >= 0$ and $Lambda_t^- <= 0$ give $chevron.l Lambda_t, phi(z_s) chevron.r <= chevron.l Lambda_t^+ dot.o overline(alpha) + Lambda_t^- dot.o underline(alpha), z_s chevron.r + chevron.l Lambda_t^+, overline(beta) chevron.r + chevron.l Lambda_t^-, underline(beta) chevron.r$. For bilinear $z_t = z_(s_1) dot.o z_(s_2)$ with $delta_i = z_(s_i) - m_i$ ($|delta_i| <= r_i$), $z_t = z_(s_1) dot.o m_2 + m_1 dot.o z_(s_2) - m_1 dot.o m_2 + delta_1 dot.o delta_2$ and $chevron.l Lambda_t, delta_1 dot.o delta_2 chevron.r <= chevron.l |Lambda_t|, r_1 dot.o r_2 chevron.r$. At $t = 0$, $s dot o(x) <= a_B^top x + c_B$. #h(1fr) $square$

*Theorem 2.* (1) Since $sigma(alpha) in (0, 1)$, every contact $d^* in [l, u]$ gives a valid convex lower / concave upper tangent, every crossing-ReLU slope $lambda = sigma(alpha) in (0, 1)$ satisfies $c + lambda(v - c) <= max(v, c)$, and crossing $tanh$ uses sound bounds (Appendix B); Theorem 1 therefore holds for all $alpha$. (2) Selecting min upper / max lower mass over sound candidates preserves soundness and monotonicity. #h(1fr) $square$

*Proposition 2.* Since $overline(p)(x) >= ptilde(x)$ a.e., $ptilde(x) / overline(p)(x) in [0, 1]$ and $PP(X in A, "accept") = U_"tot"(cal(P)_K)^(-1) integral_A ptilde(x) dif x$. Setting $A = RR^d$ gives $PP("accept") = Z / U_"tot"(cal(P)_K) > 0$ (geometric waiting time $U_"tot" / Z$) and $PP(X in A | "accept") = pi(A)$. #h(1fr) $square$

*Proposition 3 & Theorem 3.* All four child candidates (CROWN, IBP, ceiling, parent) are sound on $B_c subset B_k$, so $U_"sel"(B_L) + U_"sel"(B_R) <= U_"parent"(B_L) + U_"parent"(B_R) = U(B_k)$ by integral additivity. For Theorem 3, $s = -1$ and IBP give $L(B_k) <= integral_(B_k) ptilde(x) dif x$; summing over $cal(P)$ with $integral_(Omega_"tail") ptilde >= 0$ yields $L_"tot" <= Z <= U_"tot"$. #h(1fr) $square$

*Proposition 4 & Theorem 4.* Under $x = mu_0 + sigma_0 dot.o (Q z)$ with frozen $Q in O(d)$, $|det(diag(sigma_0) Q)| = product_j sigma_(0,j)$ and $norm(z)^2 = norm(Q z)^2$, preserving $Normal(0, I_d) dif z = Normal(mu_0, diag(sigma_0^2)) dif x$ and $Z$. For Theorem 4, (A1)--(A3) enclose all forward intervals, backward interval cotangents, collapsed planes, and box masses outward; under (A4), verified $B_k subset.eq B_("src",k)$ preserves ancestor soundness, so taking min upper / max lower certified masses and outward $op("logsumexp")$ yields $log L_"cert" <= log Z <= log U_"cert"$. #h(1fr) $square$

*Proposition 5.* Frozen $Q = [Q_r, Q_perp] in O(d)$ preserves $Normal(0, I_d)$ with $|det Q| = 1$. On each $B_k times RR^(d-r)$ and $Omega_"tail"^z times RR^(d-r)$, $overline(p)_k(z, w) >= ptilde(z, w)$ pointwise and integrates over $w$ to $U(B_k)$ with conditional $q_k(w | z)$, so Proposition 2 applies on $RR^d$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Algorithmic and Certification Details]

*Crossing $tanh(v)$.* On $l < 0 < u$, if $tanh'(u) >= a_"sec" := (tanh(u) - tanh(l)) / (u - l)$, the secant maximizes $h(v) = tanh(v) - a v$ at ${l, u}$. Otherwise, 20-step bisection gives $t_U in [0, u]$ and $a = tanh'(t_U)$, making $t_U$ the exact stationary point of $h$ on $[0, u]$ so $overline(beta) = max_(v in {l, u, clip(t_U, l, u)}) (tanh(v) - a v)$ is exact; reflection gives the lower line.

*Anchored integration and sampling.* Computing $w = (u - l) / sigma_(0,j)$ before translation, anchoring at $y^* = clip(sigma_(0,j) a_(k,j), y_l, y_u)$ with $lambda = max(y_l - g, g - y_u, 0)$ ($g = sigma_(0,j) a_(k,j)$), and summing $c_k + a_k^top x^*$ before $-1/2 (y^*)^2$ reduces each coordinate to $J(lambda, w) = integral_0^w exp(-lambda t - 1/2 t^2) dif t$. We use 16-point Gauss-Legendre for $lambda w + 1/2 w^2 < 0.5$ and $sqrt(pi / 2) [op("erfcx")(lambda / sqrt(2)) - exp(-lambda w - 1/2 w^2) op("erfcx")((lambda + w) / sqrt(2))]$ otherwise. Sampling uses inverse-CDF (wide bulk), uniform rejection (narrow/low-tilt), or Robert's translated-exponential rejection @robert1995simulation (steep tails, 96.4% acceptance on $[5, infinity)$); split moments @eq:box-moments fall back to $(tilde(u) - tilde(l))^2 / 12$ for $tilde(u) - tilde(l) < 10^(-4)$.

*Outward-rounded IEEE-754 verifier.* To avoid XLA JIT ($<= 6.92$ ULP on $tanh$, $134$ ULP on log-normal CDF) and SciPy `erfc` ($> 300$ ULP near $z = 25.4$), the NumPy verifier uses 1-ULP `np.nextafter` shifts, Higham $gamma_n = n u / (1 - 2 n u)$ + $n eta_"min"$ reductions, Rump interval matmul @rump1999intlab, and 4-ULP host $exp, log, log(1+x)$, scalar `math.tanh` margins. Backward interval cotangents absorb collapsed slope intervals and tangent derivative remainders into the intercept, and crossing $tanh$ uses $z^* = log(1 + sqrt(1 - a)) - 1/2 log(a)$. Partition validation checks binary64 containment, disjointness, and guillotine coverage with zero tolerance. $J(lambda, w)$ uses alternating degree-15/16 Taylor series ($< 7.3 times 10^(-19)$ truncation) or self-contained $op("erfcx")$ (Kummer $K = 36$ on $[0, 2)$, Laplace CFs $C_60 / C_61, C_24 / C_25, C_12 / C_13$ on $[2, 4), [4, 26), [26, infinity)$). Peak sums use Dekker-Veltkamp/Knuth double-double ($approx 106$-bit) with interval fallback above $10^140$.

*100D active-subspace certification and non-log-concave surrogate.* Enclosing $Delta_Q = hat(Q)_r^top hat(Q)_r - I_r$ ($epsilon_Q >= norm(Delta_Q)_F < 0.5$) certifies the polar factor $Q_r^* = hat(Q)_r (hat(Q)_r^top hat(Q)_r)^(-1/2)$ with $norm(Q_r^* - hat(Q)_r)_2 <= delta_Q := epsilon_Q / (1 + sqrt(1 - epsilon_Q))$. Orthogonal projection bounds $norm(b_k^*)_2^2 <= norm(v_k - hat(Q)_r tilde(a)_k)_2^2$ and $E^* (E^*)^top prec.eq hat(E)_"amb" hat(E)_"amb"^top$ ($hat(E)_"amb" = tilde(X) - hat(A)_r hat(Q)_r^top$). Certifying polar defect $delta_V$ and residual $rho_"eig"$ of $hat(M) = I_N + 1/4 hat(E)_"amb" hat(E)_"amb"^top$ gives Weyl margin $tau = rho_M + rho_"eig" + delta_V (norm(M_"mid")_F + max_i |hat(lambda)_i|)$ and $1/2 log det(I + 1/4 (E^*)^top E^*) <= 1/2 sum_i log^"hi"(hat(lambda)_i + tau)$; predictor perturbations ($10^(-11)$ to $10^(-10)$) subtract outward in $RR^r$. For Student-$t$ ($lambda_"max" = (nu + 1) / (8 nu tau^2)$, $P_+ = I - lambda_"max" E^top E succ 0$), setting $w_0 = 0$ and bounding $1/2 g_E(z)^top P_+^(-1) g_E(z) <= c_"res,upper"$ via $|phi_i'| <= G_"max"$ yields traceable $RR^r$ surrogates $o_eta(eta_0 + A_r z) + c_"res,upper"$ and $o_eta(eta_0 + A_r z) - 1/2 log det P_-$.

*Posteriordb BLR QR ceiling.* With reduced $X = Q R$, $hat(beta)_"OLS" = R^(-1) Q^top y$, $r = norm(y - X hat(beta)_"OLS")^2 = 100.6109$, $A = N - D - 1 = 94$, the exact bijection $beta = hat(beta)_"OLS" + e^s R^(-1) u, s = log sigma$ against $Normal(0, I_5) times Normal(mu_s, 0.40^2)$ ($mu_s = 1/2 log(r / (N - D))$) yields $o(w) = g(s) - norm(beta)^2 / 200 <= g(s)$, where $g(s) = c - 1/200 e^(2 s) - A s - 1/2 r e^(-2 s) + 1/2 ((s - mu_s) / 0.40)^2$ ($c = -D log 10 - 1/2 log(200 pi) - (N / 2) log(2 pi) - log|det R| + 1/2 log(2 pi dot 0.40^2)$). Checking $g'(-5) > 0, g'(5) < 0$, and $g''(s) < 0$ outside $[-5, 5]$ plus 10,000-subinterval monotone bounds certifies $M_"global" = -193.8414$ ($approx 16.2\%$ unpartitioned prior acceptance).

#heading(level: 1, numbering: none)[Appendix C: Verification Suite and 50-Digit `mpmath` Audit]

A 28-test / 35-subtest regression suite passes completely, covering 9 numerical/RNG/primitive-validation tests, 8 IEEE-754 stress tests against 50-digit oracles (ultra-narrow $h = 2^(-54)$ boxes, $10^10$-shift masses, peak cancellation, crossing-$tanh$ BNNs, ancestor provenance, 100D polar/Weyl, non-Gaussian priors), 7 soundness counterexample regressions (transposed contractions, $op("erfcx")(25.4)$ vs. 256-bit MPFR, overlapping/gapped partition rejection, dense-GP $R_sigma in {11.5, 13.5}$, scale-$10^(-14)$ Cauchy), and 3 sparse-hub regressions (analytic Gaussian, $d = 202$ logistic, $d = 102$ Student-$t$). In a standalone 50-digit `mpmath` (v1.4.1) audit: (i) across 2,000 points/function (NumPy 2.5.5, Linux x86\_64), max host errors are 0.500 ($exp$), 0.499 ($log$), 0.634 ($log(1+x)$), and 0.500 ULP (scalar $tanh$), well within 4 ULPs; (ii) interval $op("erfcx")$ (168 points across all four regimes, including $25.4$) and 85 tilted 1D stress boxes ($h = 2^(-40), |a| = 50$) record zero violations (max widths $3.06 times 10^(-12)$ relative and $9.09 times 10^(-13)$ nats); (iii) recomputing five full partitions from @tab:ieee754 (6D BLR, 4D GMM, 4D Student-$t$, 16D LogReg $K = 128, 512$ with $Q$) in 50-digit `mpmath` confirms $log L_"cert" <= log L_"mp" <= log U_"mp" <= log U_"cert"$ on every partition, with outward margins $[8.83 times 10^(-14), 1.31 times 10^(-12)]$ (lower) and $[8.58 times 10^(-14), 4.80 times 10^(-13)]$ nats (upper).

#heading(level: 1, numbering: none)[Appendix D: Secondary Ablations and Sensitivity Studies]

*Factorial ablation ($Q times "split" times alpha$-CROWN).* @tab:factorial tests all eight combinations on 4D, 8D, and 16D ($K = 128, 512$) logistic regression alongside 5 × 400,000-draw Prior-IS references ($log Z_"ref" = -16.458 plus.minus 0.004$ at 4D, ESS/n 16.5%; $-17.235 plus.minus 0.003$ at 8D, 20.6%; $-17.185 plus.minus 0.005$ at 16D, 10.4%); all 32 enclosures contain $log Z_"ref"$. At 4D, $Q$ + Var drives most gains (68.95%, 1.57 nats vs. 55.31%, 2.46 nats), while $alpha = 24$ lifts acceptance to 70.65% ($log U_"tot"$ $-0.019$ nats) but widens total width $+0.082$ nats via $log L_"tot"$. At 8D, all three help ($Q$: $+6.31$ pp, Var: $+2.74$ pp, $alpha$: $+3.99$ pp, $-1.478$ nats). At 16D, $alpha$-CROWN is inactive ($Delta W_alpha = 0.000$) because inherited parent planes beat fresh midpoints by 1.18 nats median (up to 4.13 nats), so 6-step Adam retains inherited planes via Theorem 2.

#figure(
  table(
    columns: 8,
    align: (left, center, center, center, right, right, right, right),
    stroke: none,
    table.hline(stroke: 1.0pt),
    table.header([*Target*], [*$Q$*], [*Split*], [*$alpha$*], [*Acc (%)*], [*$log U_"tot"$*], [*Width*], [*$Delta W_alpha$*]),
    table.hline(stroke: 0.5pt),
    [8D ($K$=128)], [No], [Gap], [0 / 24], [11.42 / 13.13], [-15.06 / -15.21], [24.12 / 37.90], [+13.788],
    [], [No], [Var], [0 / 24], [8.27 / 13.47], [-14.76 / -15.21], [25.18 / 29.03], [+3.849],
    [], [Yes], [Gap], [0 / 24], [17.73 / 21.91], [-15.50 / -15.70], [27.16 / 26.54], [-0.622],
    [], [Yes], [Var], [0 / 24], [20.47 / 24.46], [-15.62 / -15.81], [22.56 / 21.08], [-1.478],
    table.hline(stroke: 0.3pt),
    [16D ($K$=512)], [No], [Gap], [0, 24], [6.05], [-14.37], [97.59], [0.000],
    [], [No], [Var], [0, 24], [6.25], [-14.44], [101.40], [0.000],
    [], [Yes], [Gap], [0, 24], [10.90], [-14.94], [68.07], [0.000],
    [], [Yes], [Var], [0, 24], [12.83], [-15.13], [59.89], [0.000],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Factorial ablation ($Q times "split" times alpha$-CROWN) on 8D ($K = 128$, showing $alpha = 0 / 24$) and 16D ($K = 512$, where $alpha = 0$ and $alpha = 24$ are identical, $Delta W_alpha = 0.000$; 16D $K = 128$ likewise has $Delta W_alpha = 0.000$ across 5.56% to 12.03% acceptance, 114.74 to 77.42 nats). All 32 enclosures (including 4D, summarized in text) contain Prior-IS $log Z_"ref"$.],
) <tab:factorial>

*Concentrated logistic regression ($N = 10 d$, unscaled $X$).* Using exact MAP-centered orthogonal shift $theta = mu_"work" + sigma_0 Q z$ ($mu_"work" = sigma_0^2 g$, $g = nabla o(hat(theta))$) and concavity ceiling $M_"global" = o(hat(theta)) - g^top hat(theta) + 1/2 sigma_0^2 norm(g)_2^2$, @tab:concentrated compares certified CROWN-OS\* against Prior-IS and Laplace $t_10$-IS references (5 × 400,000 draws; ESS/n 37.2% to 90.9%, SD $<= 0.001$ nats). At 4D, MAP-centered CROWN-OS\* reaches 59.51% acceptance (vs. 6.97% uncentered) and a 2.25-nat certified width (Prior-IS ESS/n 1.33%). At 8D to 16D, Prior-IS collapses (ESS/n $0.02\%$ to $0.0004\%$, bias up to $-8.41$ nats), while fixed-$K = 512$ full-$d$ CROWN-OS\* stays certified containing $log Z_"ref"$ but drops to $<= 0.02\%$ acceptance since $log_2 512 = 9$ splits cannot resolve a radius-$0.2$ ball across $d >= 8$ isotropic axes.

#figure(
  include "../results/tables/table_concentrated_logreg.typ",
  caption: [Concentrated logistic regression ($N = 10 d$, unscaled $X_(i j) ~ Normal(0, 1)$): MAP-centered rotated CROWN-OS\* (IEEE-754 certified, $K = 256$ at 4D, $K = 512$ at 8D to 16D, 12,288 proposals) vs. Prior-IS and Laplace $t_10$-IS reference $log Z_"ref"$. All four enclosures contain $log Z_"ref"$, 0 violations.],
) <tab:concentrated>

*Correlated AR(1) pre-whitening and $op("asinh")$ coordinate warp.* On AR(1) logistic regression ($N = 32, rho = 0.85, sigma_0 = 1.2, K = 128$, 3 seeds of 4,096 proposals), rotation $Q$ alone gives population acceptance ratios of 1.78 (4D: 8.11% to 14.64%), 1.33 (6D: 1.64% to 2.10%), and 2.80 (8D: 0.26% to 0.79%); adding the $alpha$-CROWN/variance-split bundle shrinks widths further (up to 1.89× at 6D and 1.71× at 8D), giving 1.33× to 2.81× more draws and 1.46× to 2.74× tighter widths than axis-aligned CROWN-OS\*. Under the exact $op("asinh")$ warp $theta_j = mu_j + sqrt(nu) s_j sinh(z_j)$ (log-concave prior $log p_(z,j)(z_j) = log Gamma((nu + 1) / 2) - 1/2 log pi - log Gamma(nu / 2) - nu log cosh(z_j)$, $R_z = 20$ covering $|theta| <= 2.4 times 10^8$, 16,384 proposals/run, 0 violations, 100% Prior-IS containment), exterior tail draws drop to 0 (vs. 16,243 unwarped 4D Cauchy and 9,471 unwarped 4D $t_3$) and 6D $t_5$ width trims from 46.84 to 43.59 nats, but exponential curvature $sinh''(z) = sinh(z)$ widens pure $z$-CROWN bounds (41.43 nats on 4D Cauchy, 67.52 nats on 6D $t_5$) while $theta$-CROWN on wide shells still falls back to $M_"global" = 0$ (0.01% acceptance on 4D Cauchy).

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
