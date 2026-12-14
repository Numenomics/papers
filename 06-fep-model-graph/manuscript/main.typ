#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show bibliography: set text(size: 9pt)
#show bibliography: set par(leading: 0.55em)

#show: paper.with(
  title: "Estimating and Checking Bayes Factors on a Graph",
  subtitle: "Shared posterior draws, cycle residuals, and imperfect reference models",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  abstract: [
    We derive a sufficient condition for comparisons with a reference model to reveal a shared error in pairwise log Bayes factors.
    A sampler that misses a mode can bias every comparison involving one model by an arbitrarily large amount while all cycles still close.
    We reuse posterior draws across pairwise bridges, account for their covariance by generalized least squares, and bound the residual in terms of the reference error and the connectivity of the graph.
    In a separate experiment with five models and learned density ratios, adding a reference raised the area under the receiver operating characteristic curve from 0.500 to 0.895 for a five-nat shift, although the calibrated rule flagged only 21% of shifted cases.
    Pairwise bridges reduced error in simulations with shared latent variables, but independent Warp-III estimates had lower error and required fewer density evaluations in all three applications.
  ],
  keywords: ("Bayes factors", "bridge sampling", "cycle consistency", "Monte Carlo error", "generalized least squares"),
  bib-path: "/06-fep-model-graph/manuscript/references.bib",
)

#show heading.where(level: 2): it => { v(6pt, weak: true); it; v(3pt, weak: true) }
#show heading.where(level: 3): it => { v(5pt, weak: true); it; v(3pt, weak: true) }
#show table: set text(size: 8pt)
#show table: set par(justify: false)

= Introduction

Suppose we compare three regression models. We can estimate the log Bayes factor for the third model against the first directly, or we can add the log Bayes factors along the path through the second model. If the results disagree by more than we expect from Monte Carlo error, we have evidence of a computational problem. We can make this check without knowing any of the marginal likelihoods. What can we infer if the results agree?

The answer depends on how we estimate the ratios. If we subtract estimates of log marginal likelihoods, the two paths agree by construction. A large error in the estimate for the second model cancels from the sum. A separate bridge for each pair gives two estimates of the same contrast that can disagree. Even then, any error that amounts to changing one log marginal likelihood cancels from every cycle. This distinction matters when all bridges incident to a model use the same posterior draws.

Bridge sampling estimates ratios of normalizing constants from draws at both endpoints @meng1996simulating. Warp-III improves overlap by transforming and symmetrizing the distributions @meng2002warp. For models with different parameters, we can augment each parameter space with normalized densities for the missing coordinates @carlin1995bayesian @chen1997estimating. These constructions let us compare two models directly. In particular, a common factor in the two densities cancels before we estimate their ratio.

Free energy perturbation (FEP) networks use the same identity to compare molecular states. Bennett's acceptance ratio estimates a difference on one edge @bennett1976efficient. Xu studies how to allocate measurements of pairwise differences @xu2019optimal, and coupled Bayesian multistate Bennett acceptance ratio estimation imposes cycle constraints across edges @ding2024cbayesmbar. In statistical ranking, the projection onto differences of vertex values separates a common ranking from cyclic disagreement @jiang2011statistical. We use this decomposition to ask which errors in Bayesian model comparison survive the projection onto cycle residuals.

We characterize invisible errors and ties between edge scores, then bound the residual when each model has a comparison with an external reference. We examine this case by changing learned ratios at fixed inputs.

= Methods

== Pairwise comparisons and cycle residuals

Let $y$ denote the observations and $M_m$ one of $M >= 2$ models with proper priors. On unconstrained coordinates, include any transformation Jacobian in the density
$
  ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m), quad
  Z_m = integral ptilde_m(theta_m) dif theta_m, quad z_m = log Z_m.
$
We assume $0 < Z_m < infinity$. The posterior density is $ptilde_m/Z_m$. For an edge oriented from $i$ to $j$, the log Bayes factor is $Delta_(i j) = z_j - z_i$. We collect these differences on a connected graph with edge set $E$ and incidence matrix $B$. Each row has $-1$ at the source and $+1$ at the destination. Thus $Delta = B z$. A common additive constant in $z$ affects neither the contrasts nor the posterior model probabilities, which are proportional to $exp(z_m) P(M_m)$.

Write $d = hat(Delta)$ for the edge estimates and $norm(v)_Omega^2 = v^top Omega v$ for a fixed positive definite precision matrix $Omega$. Generalized least squares (GLS) minimizes $norm(d - B x)_Omega^2$. With $+$ denoting the Moore–Penrose inverse, define
$
  L_Omega = B^top Omega B, quad A_Omega = L_Omega^+ B^top Omega, quad
  P_Omega = B A_Omega.
$ <eq:fit>
The centered estimate is $hat(z) = A_Omega d$. Its fitted differences are $P_Omega d$, and its residual $r = (I-P_Omega)d$ satisfies $B^top Omega r = 0$. We write $overline(v) = v - bold(1) (bold(1)^top v)/M$ for a centered vertex vector. Since $A_Omega B z = overline(z)$, orthogonality gives
$
  norm(d-B z)_Omega^2 = norm(P_Omega d-B z)_Omega^2 + norm(r)_Omega^2.
$ <eq:pythagoras>
This identity holds for each realization. It compares fitted and raw differences on the observed edges in the same norm. It gives no ordering of errors for unobserved pairs or for a different estimator.

A cycle has a signed edge vector $c$ with entries $+1$ for traversal along the edge, $-1$ for traversal against it, and zero otherwise. The sum $c^top d$ around the cycle is its _holonomy_. Since $B^top c=0$, this sum equals $c^top r$. A tree has no such checks. Each edge added to a spanning tree supplies one independent cycle, for a total of $q = |E|-M+1$. Here independence means linear independence of the cycle vectors. Their estimated sums can be correlated.

== What a cycle can miss

#theorem(title: "Coherent errors")[
  For any vertex vector $b$, the minimum of $norm(B b-B x)_Omega^2$ is zero. For arbitrary edge data $d$, adding a perturbation $h$ leaves the residual vector unchanged if and only if
  $
    h in ker(I-P_Omega) = op("im")(B).
  $ <eq:kernel>
  In particular, let $b = -log(1-p) bold(e)_m$ for a missed mass fraction $0<p<1$ at vertex $m$, where $bold(e)_m$ is a coordinate vector. For any $n != m$, $epsilon > 0$, and finite $K$, we can choose $1-p < epsilon$ such that $|b_m-b_n| > K$ and the residual of $B b$ is zero.
]

#proof[
  Taking $x=b$ attains zero loss. The projection fixes every element of $op("im")(B)$, and $h=P_Omega h$ implies $h=B A_Omega h$. Choose $0<1-p<min(1,epsilon,exp(-K))$.
]

The log ratio of total mass to retained mass at $m$ is $-log(1-p)$. If each incident bridge measures the same deficit, the induced error has that magnitude on every incident edge, with signs determined by orientation. Switching from a correction to a deficit reverses all signs and leaves the conclusion unchanged. The fitted contrasts change by $b_j-b_i$, even if the original residual was zero. In practice, different bridges can respond differently to the same incomplete sample. Only the part of their response outside $op("im")(B)$ can change the residual at fixed weights.

== How accurate must a reference be?

Add a reference model $M_0$ and estimate $z_m-z_0$ for each candidate $m$. Orient these edges from the reference to the candidates and fix the reference potential at zero. Suppose the error on the candidate edges is $B b$ and the errors on the new edges form a vector $e$. We give each candidate edge unit weight and each reference edge weight $w>0$. This special choice makes the role of graph connectivity explicit. The squared residual of the joint error is
$
  H_w^2(b,e) = min_(x in RR^M) F(x), quad
  F(x) = norm(B(b-x))_2^2 + w norm(e-x)_2^2.
$ <eq:anchor-loss>

#theorem(title: "Imperfect reference comparisons")[
  Let $L=B^top B$, $D=L+w I$, and $g=b-e$. The unique minimizer solves $D x_* = L b + w e$ and equals $x_* = b-w D^(-1) g$. Its loss is
  $
    H_w^2(b,e) = w g^top L (L+w I)^(-1) g.
  $ <eq:exact>
  Let $lambda_2(L)$ be the smallest eigenvalue of $L$ on $bold(1)^perp$ and write $a_+ = max(0,a)$. For every $x$,
  $
    F(x) >= H_w^2(b,e) >=
    (w lambda_2(L))/(lambda_2(L)+w) (norm(overline(b))_2 - norm(overline(e))_2)_+^2 .
  $ <eq:floor>
]

#proof[
  The matrix $D$ is positive definite. Substituting $x_*$ into the normal equations and completing the square gives $F(x) = w g^top L D^(-1) g + (x-x_*)^top D (x-x_*)$. The constant vector contributes zero to the first term. On the other eigenspaces the eigenvalues of $w L D^(-1)$ are $(w lambda)/(lambda+w)$, an increasing function of $lambda$. The smallest is therefore $a_w = (w lambda_2(L))/(lambda_2(L)+w)$. Apply $norm(overline(g))_2 >= (norm(overline(b))_2 - norm(overline(e))_2)_+$.
]

We call the reference and its incident edges an _anchor_. A common offset in the anchor estimates leaves the check unchanged. In fact, @eq:exact vanishes exactly when $overline(e)=overline(b)$. If calibration gives an upper bound $eta$ on $norm(overline(e))_2$, a sufficient condition for the residual norm to exceed $t>=0$ is
$
  eta < norm(overline(b))_2 - t / sqrt(a_w).
$ <eq:tolerance>
Increasing $w$ can raise $a_w$ only as far as $lambda_2(L)$. A weak connection between two groups of models therefore limits the guarantee even with precise reference comparisons.

For example, if the perturbation on the complete five-model graph is $b=5 bold(e)_1$ and $w=1$, then $a_w=5/6$. For a residual norm above 3 nats, it suffices that $norm(overline(e))_2 < sqrt(20)-3 sqrt(6/5)$, which allows a centered error of 1.18 nats.

The bound concerns the residual of the perturbation. If a baseline fit already has residual $r_0$ in the augmented graph, let $R$ be the residual vector of the perturbation and use the augmented weighted norm throughout. The observed score is $norm(r_0+R)$, and its change can have either sign. If $norm(r_0)<=s$, replacing $t$ by $t+s$ in @eq:tolerance suffices to exceed the observed threshold $t$. An empirical quantile of clean scores alone gives no deterministic bound on $e$.

On the complete graph with five candidates, $L=5 I-bold(1) bold(1)^top$. For $w=1$, $b=alpha bold(e)_1$ and unchanged reference comparisons ($e=0$), @eq:exact gives $H_1^2 = (5/6) norm(overline(b))_2^2 = 2 alpha^2/3$. We use this example to distinguish the size of the perturbation from the change in the observed score.

== Locating an inconsistent edge

Define the profile precision $M_Omega = Omega(I-P_Omega)$ and $u=M_Omega d=Omega r$. The matrix $M_Omega$ is symmetric and positive semidefinite because $M_Omega = (I-P_Omega)^top Omega(I-P_Omega)$. To assess edge $k$, allow an unknown shift $delta$ on that edge. Minimizing over the vertex potentials first gives the loss
$
  Q - 2 delta u_k + delta^2 (M_Omega)_(k k), quad Q = r^top Omega r.
$
If $(M_Omega)_(k k)>0$, the estimated shift is $u_k/(M_Omega)_(k k)$ and the reduction in loss is
$
  T_k^2 = u_k^2/(M_Omega)_(k k).
$ <eq:profile>
Minimizing over $delta$ first eliminates the $k$th coordinate by a Schur complement. With $Sigma=Omega^(-1)$, the remaining precision is $(Sigma_(-k,-k))^(-1)$. Thus $T_k^2$ measures the decrease in loss on deleting the edge, including when edge estimates are correlated.

The diagonal entry is zero exactly when $bold(e)_k in op("im")(B)$. If deleting $k$ disconnects the graph, a potential constant on each of the two components yields this unit difference. Otherwise a path between the endpoints avoiding $k$ forces any potential constant along that path to agree at its endpoints. A graph that stays connected after any one deletion therefore permits a score for every edge. Two edges can still tie for every possible data vector.

#proposition(title: "Ties across a two-edge cut")[
  Suppose a fixed $sigma in \{-1,1\}$ satisfies $c_i = sigma c_j$ for every $c$ with $B^top c=0$. If $(M_Omega)_(i i)>0$, then $(M_Omega)_(j j)=(M_Omega)_(i i)>0$. For any residual $r$ satisfying $B^top Omega r=0$,
  $
    ((Omega r)_i)^2/(M_Omega)_(i i) = ((Omega r)_j)^2/(M_Omega)_(j j).
  $
  For arbitrary data $d$, the same equality holds with $M_Omega d$ in place of $Omega r$.
]

#proof[
  Each column of $M_Omega$ belongs to $ker(B^top)$. Hence its rows $i$ and $j$ agree up to the sign $sigma$. Symmetry gives the same relation for the columns, so the diagonals agree because $sigma^2=1$. Apply the assumed relation to $Omega r$ or to $M_Omega d$.
]

When only edges $i$ and $j$ connect two sets of vertices, summing $B^top c=0$ over one set gives the required sign relation. We identify such ties by comparing columns of the matrix of fundamental cycles up to sign. No change of precision can separate these scores. An additional comparison across the cut can supply information that the original graph lacks.

Under $d tilde.op Normal(B z,Sigma)$ with known positive definite $Sigma$ and $Omega=Sigma^(-1)$, whitening reduces $Q$ to the squared length of a standard normal projected onto a space of dimension $q$. Thus $Q tilde.op chi_q^2$. Also $M_Omega Sigma M_Omega=M_Omega$, so $T_k$ has the distribution of the absolute value of a standard normal for a prespecified eligible edge. Neither result gives an exact reference distribution for the largest score after estimating the covariance and searching over edges.

== Estimating ratios across parameter spaces

For a pair of models, write $s$ for common parameters and $a$ and $b'$ for parameters specific to $i$ and $j$, respectively. We fit conditional densities on pilot draws and keep them fixed. The two unnormalized densities on the product space are
$
  tilde(P)_i(s,a,b') = ptilde_i(s,a) q_j(b'|s), quad
  tilde(P)_j(s,a,b') = ptilde_j(s,b') q_i(a|s).
$ <eq:lift>
For measurable conditional densities that integrate to one for almost every $s$, Tonelli's theorem gives $integral tilde(P)_i = integral ptilde_i(s,a) (integral q_j(b'|s) dif b') dif s dif a = Z_i$. Interchanging the endpoints gives $Z_j$. Approximation error in the conditional densities affects overlap and variance. It leaves the target ratio unchanged. To sample the first augmented posterior, we append a draw from $q_j(dot|s)$ to a draw from model $i$.

For a private vector $a$ and sample covariance blocks $S$ from $n$ pilot draws, we fit a conditional Student-$t$ distribution with five degrees of freedom. Write $mu_s$ and $mu_a$ for pilot means. The location and scale matrix are
$
  A &= S_(a s) (S_(s s)+10^(-3) I)^(-1), quad mu(a|s)=mu_a+A(s-mu_s), \
  S_(a|s) &= 3/5 (1.15)^2/(n-1) sum_(t=1)^n v_t v_t^top + 10^(-4) I, quad
  v_t=a_t-mu(a|s_t).
$
For a bimodal private block we also fit a two-component mixture with constant mixing weights. We initialize the components using quantiles along the first principal component and fit them by 25 iterations of expectation maximization with a minimum weight parameter of $0.05$. Each component integrates to one for every $s$.

We score each pair by the Bhattacharyya distance between Gaussian fits to the common parameters plus $0.35$ per private coordinate across both models. We set the distance to $5$ if the pair shares no coordinates. Starting from a minimum spanning tree, we add the edge that maximizes the number of newly covered tree edges divided by its cost plus $0.25$ times the tree path length. Once each tree edge belongs to a cycle, we add the least costly remaining edges until we have at least $ceil(gamma M)$ cycles. We set $gamma=0.6$ in the regression simulations, $0.85$ for the single-edge perturbations and applications, and $0.9$ for the sampler experiments. The main simulation uses 25 edges for 16 models.

We choose the estimator for each edge on the pilot sample. If both endpoints have the same coordinates, we first try direct importance sampling (A). For $l=log tilde(P)_j-log tilde(P)_i$, we estimate $Delta_(i j)$ by the log mean of $exp(l)$ under the first augmented posterior. Both directions must have an effective sample size of at least one quarter of the sample size and a Pareto tail estimate $khat <= 0.5$ @vehtari2024psis. We also require the absolute sum of the directed estimates to be at most three times the square root of the sum of their variance estimates. These empirical checks cannot establish finite variance or rule out an unseen mode.

When a check fails or the parameter spaces differ, we use the Bennett acceptance ratio (BAR) bridge (B). Let $s_i=N_i/(N_i+N_j)$ and $s_j=1-s_i$ for endpoint sample sizes $N_i,N_j$. Define
$
  f_i(l,h) = (s_i exp(h-l)+s_j)^(-1), quad
  f_j(l,h) = (s_i+s_j exp(l-h))^(-1).
$
We solve $log overline(f)_i(h) - log overline(f)_j(h)=0$ for $h$, where each mean uses its own endpoint. We allow 200 fixed-point iterations, followed if needed by a bracketed root search, with residual tolerance $10^(-10)$. We estimate overlap by the average of the two means at the root. When we allow Warp-III, we try it if overlap falls below $0.50$ or the solver fails. We retain a converged transformed bridge if the original failed or if overlap increases and the product of estimated variance and evaluation count decreases.

If BAR fails or overlap falls below $0.05$, we use bidirectional sequential Monte Carlo (SMC, C) along the path $tilde(P)_i^(1-beta) tilde(P)_j^beta$, $0<=beta<=1$ @zhou2016toward. We allocate half the budget to each direction. For each direction we take the log of the mean of four replicate ratio estimates. Let $d_f,d_r$ be the resulting forward and reverse log ratios and $v_f,v_r$ their estimated variances. We use
$
  d_e = (d_f-d_r)/2, quad hat(v)_e=(v_f+v_r)/4, quad
  z_e^"bi"=abs(d_f+d_r)/sqrt(v_f+v_r).
$ <eq:bi>
This variance calculation omits any covariance between directions. We use the larger of the delta-method variance and the sample variance of replicate log ratios divided by four for each direction. The adaptive version selects temperatures by bisection on the pilot effective sample size and freezes the temperatures and proposal scales for both directions.

== Covariance from shared draws

At vertex $m$, draw $t$ contributes to several bridges. We put their centered influence estimates in the same column of $Psi_m$, with zeros for edges that do not use that draw. For direct importance sampling, the source entry is $N_i tilde(w)_t-1$, with $tilde(w)_t$ the normalized importance weight. The destination entry is zero. For BAR the entries at the estimated root are
$
  hat(psi)_(e,i,t) = (f_(i,t)-overline(f)_i)/overline(f)_i, quad
  hat(psi)_(e,j,t) = -(f_(j,t)-overline(f)_j)/overline(f)_j.
$
At the true log ratio, $(tilde(P)_i/Z_i) f_i=(tilde(P)_j/Z_j) f_j$ pointwise. Since $s_i f_j+s_j f_i=1$, differentiating the population log mean difference gives $-1$ there. Linearizing the root therefore gives the signed contributions above. We align rows by the original posterior draw, including when we simulate different private coordinates for different edges.

For the covariance calculation we assume a first-order expansion with centered population influences $psi_(m,t)$,
$
  d-B z = sum_(m=1)^M 1/N_m sum_(t=1)^(N_m) psi_(m,t) + o_p(N^(-1/2)).
$
The cross-products of entries in one column estimate how a single draw affects several ratios.

For independent draws within and across vertices we estimate the covariance by
$
  S_N = sum_(m=1)^M (Psi_m Psi_m^top)/(N_m(N_m-1)).
$ <eq:if>
With independent Markov chains at a vertex, we estimate the long-run covariance with Bartlett weights to account for heteroskedasticity and autocorrelation (HAC). Write $psi_(c,t)$ for a column in chain $c$ of length $n_c$ at that vertex and $G_c(h) = sum_(t=h+1)^(n_c) psi_(c,t) psi_(c,t-h)^top$. We replace the numerator for that vertex in @eq:if by
$
  sum_c [ G_c(0) + sum_(h=1)^(b_c) (1-h/(b_c+1)) (G_c(h)+G_c(h)^top) ].
$
We never form lag products across chain boundaries. We use the autoregressive plug-in bandwidth for the Bartlett kernel @andrews1991hac, clipped between $max(1,floor(n_c^(1/3)))$ and $max(1,floor(n_c/3))$ for chains of length at least two.

#block(breakable: false)[
#theorem(title: "Covariance consistency under vanishing regularization")[
  Condition on a fixed connected pilot graph with only A and B edges. Suppose $N_m/N -> rho_m in (0,infinity)$, $sqrt(N)(d-B z) ->^d Normal(0,V)$ with $V succ 0$, and $N S_N ->^p V$. Let $D_N$ equal $S_N$ up to nonnegative diagonal corrections of order $o_p(N^(-1))$. For $0<=alpha_N<=1$ with $alpha_N ->^p 0$ and $0 < lambda_N = o(N^(-1))$, set
  $
    hat(Sigma)_N = (1-alpha_N) D_N + alpha_N diag(D_N) + lambda_N I,
  $ <eq:regularize>
  where $diag$ retains only the diagonal. Then $N hat(Sigma)_N ->^p V$. With $hat(Omega)=hat(Sigma)_N^(-1)$ and $hat(z)=A_(hat(Omega)) d$,
  $
    sqrt(N)(hat(z)-overline(z)) ->^d Normal(0,(B^top V^(-1) B)^+).
  $
]
]

#proof[
  Multiplication by $N$ leaves $N D_N ->^p V$. The change due to shrinkage is $o_p(1)$ on this scale because $N D_N=O_p(1)$, and $N lambda_N -> 0$. Rescaling precision by a positive constant leaves $A_Omega$ unchanged. On the centered subspace the Laplacian is invertible, so continuity gives $A_(hat(Omega)) ->^p A_(V^(-1))$. Apply Slutsky's theorem to $A_(hat(Omega)) sqrt(N)(d-B z)$ and use $A_(V^(-1)) V A_(V^(-1))^top = (B^top V^(-1) B)^+$.
]

For independent draws, a sufficient condition for the covariance premise is convergence of $Psi_m Psi_m^top/(N_m-1)$ to the covariance $V_m$ of the vertex influence vector, with $V=sum_m V_m/rho_m$. This follows from finite second moments and mean-square consistency of the plug-in influences under the usual independent sampling law. With dependent draws the corresponding premise requires consistent estimation of the long-run covariances. We do not derive it for the data-dependent bandwidth. Taking a maximum with a separate diagonal variance estimate preserves the premise if both scaled estimates converge to the same limit. For autocorrelated draws this need not hold for a lag-zero estimate.

*Numerical safeguards in the experiments.* The implementation raises each diagonal to at least the reported edge variance, with a fixed floor of $10^(-6)$. It includes SMC variances only on the diagonal. We denote the resulting matrix by $D_"work"$ and use @eq:regularize with $alpha_N=min(0.08,N_"eff"^(-1/2))$ and jitter $10^(-8)/N_"eff"$, where $N_"eff"$ is the smallest contributing draw count. The sandwich covariance for the centered fit is $A_(hat(Omega)) D_"work" A_(hat(Omega))^top$.

These finite-sample settings fall outside the theorem. The scaled diagonal is at least $N times 10^(-6)$, and the scaled jitter need not vanish even if we remove the floor. To apply the theorem one can omit fixed floors and use, for example, a ridge of $N^(-2)$ with a consistent input covariance. We retain the original safeguards in all reported experiments.


== Planning and estimation

On the pilot draws we compute $h_c=abs(c^top d)/sqrt(c^top hat(Sigma)_N c)$ for each fundamental cycle. If any $h_c$ or $z_k^"bi"$ exceeds 3, we reconsider the highest-ranked edge, refit on the pilot draws, and recompute the scores. We allow up to three rounds. We rank edges by $T_k$ when no directional check is available. Otherwise, for $S=T_k^2+(z_k^"bi")^2$, we use $Phi^(-1)(1-exp(-S/2)/2)$, where $Phi$ is the standard normal distribution function. We use this score only to rank edges. The cutoff of 3 has no adjustment for the number of cycles.

We then fix the graph, augmented densities, estimators, and tuning parameters. We use independent random numbers and fresh draws to estimate the ratios once under this plan. We retain Laplacian eigenvalues above $max(10^(-12),10^(-11) lambda_max(L_(hat(Omega))))$ and check for rank $M-1$. The implementation subtracts the first estimate from all log marginal likelihoods for display. We compute contrast variances from the centered covariance.

Consistency of the point estimates needs less than covariance consistency. Conditional on the fixed plan, suppose each edge estimate converges in probability to its target and the condition number of $hat(Omega)$ is bounded in probability. Rescale $hat(Omega)$ to have largest eigenvalue one. Its smallest eigenvalue then stays bounded away from zero with arbitrarily high probability. On this event the inverse on $bold(1)^perp$ in @eq:fit is bounded for a fixed connected graph. Consequently $hat(z)-overline(z)=A_(hat(Omega))(d-B z) ->^p 0$. The pilot split alone cannot ensure that a sampler visits every mode.

== Experimental design

We calculate the root mean squared error (RMSE) of the estimated log Bayes factors across all $binom(M,2)$ pairs within each run, including pairs without an edge. We report the mean and sample standard deviation (SD) of these RMSEs in nats. With equal model probabilities a priori, we also compute the total variation distance (TVD) $sum_m abs(hat(p)_m-p_m)/2$ between estimated and reference posterior model probabilities. The pairs within a run share models and draws. Our replicates vary the computation on fixed data.

=== Simulations with known marginal likelihoods

We generated 120 observations from a Gaussian regression with residual SD $0.85$. The 16 models vary the predictors, interaction and quadratic terms, and coefficient priors. Each model includes a ten-dimensional block $u$ of five independent Rosenbrock pairs $X tilde.op Normal(1,1)$, $Y | X tilde.op Normal(X^2,1/6)$, where the second normal parameter is the variance. In this experiment $u$ is independent of the coefficients $beta$ and observations $y$. Its density cancels on each edge. To measure how much this cancellation explains, we also remove $u$ analytically before fitting an independent Gaussian bridge.

For each of 20 seeds we supplied exact independent and identically distributed (i.i.d.) posterior draws, $max(192,N/2)$ per model for planning and $N in \{256,512,1024\}$ for estimation. We matched the budgets of the independent Gaussian and Warp-III bridges to the graph by adjusting the number of proposal draws. We also fit a spanning tree and compared diagonal and full covariance weighting on the same cyclic graph. We count log density evaluations for planning and estimation, excluding the cost of generating exact draws. The independent fixed-schedule SMC comparison used 24 temperatures, four moves per temperature, and at least 64 particles. The separate BlackJAX adaptive SMC comparison used 512 particles, a target effective sample fraction of $0.75$, eight random walk Metropolis steps per temperature, and five seeds.

In the six-model control we changed the conditional mean of $X$ to $1+0.35 mu_beta$, where $mu_beta$ is the mean of a model's coefficients. In the eight-model control we used three such pairs with coefficient $0.25$ in place of $0.35$, together with $v | beta tilde.op Normal(0.25 mu_beta,0.75^2)$ and nine independent effects conditional on $v$, each distributed as $Normal(0,exp(v))$. Both controls used 12 seeds and 512 estimation draws. The shared block now depends on $beta$, so its density need not cancel pointwise. It still integrates to one for every $beta$. We drew $beta$ exactly from its regression posterior and then drew the block conditionally. All three simulations therefore isolate the cost of ratio estimation given exact draws. They do not measure the cost of exploring a funnel by Markov chain Monte Carlo.

For interval calibration we fixed one six-model graph with four independent cycles and repeated estimation 80 times. We checked nominal 95% normal intervals for all 15 contrasts per run and compared $Q$ with the 95th percentile of $chi_4^2$. We used either 512 independent draws or four independent chains of 128 draws. In the latter case we generated stationary Gaussian autoregressions with lag-one coefficient $0.70$ and transformed them to have the exact posterior marginals.

=== Errors on edges and at vertices

We used a second 16-model graph with 29 edges and 14 fundamental cycles. Across 12 sets of draws ($N=512$), we added a randomly signed error of magnitude $0$, $0.5$, $1$, $2$, or $4$ nats to one randomly selected comparison per condition. A cycle score above 3 triggered a directional importance sampling check of the three highest-ranked edges, including any ties at the boundary (tolerance $10^(-8)$). In this experiment we added the same signed error to the forward audit estimate and left the reverse estimate unchanged. In separate blinded controls we perturbed the underlying draws before estimation.

To test failures of the samplers themselves, we used four unimodal and four bimodal Gaussian targets in four dimensions. Along the first coordinate, component means were $+3.2$ and $-3.2$ with SD $0.45$. The positive component had weight $0.20$, $0.25$, $0.30$, or $0.35$ in the mixtures. We used exact pilot draws, 15 edges, eight cycles, and BAR on all edges in the clean condition. Each condition had 24 trials with 512 estimation draws per vertex.

In one condition we replaced a single BAR estimate with forward SMC from a unimodal to a bimodal target, using 16 temperatures and three random walk moves per temperature. In another we replaced the exact draws at one bimodal vertex with four BlackJAX No-U-Turn sampler (NUTS) chains initialized in the positive mode, each with 200 warmup and 128 retained draws. We used the chain identifiers for HAC estimation and ranked vertices by the mean $T_k$ over their incident edges. Each bimodal vertex was the target in six trials.

=== Reference comparisons with learned ratios

We used the five-model amortized comparison benchmark of @scholzAmortized. Here each edge is a binary classifier trained to estimate a log predictive density ratio. The five candidates generate series of length 40 on $[-1,1]$. They comprise linear, quadratic, and sinusoidal Gaussian regressions, a linear regression with Student-$t_(2.5)$ errors, and a stationary Gaussian autoregression of order one. We trained on 5,000 simulations per model and added 5,000 draws from a broad reference, half with Student-$t_3$ noise and a random intercept and half with random sinusoidal curves and Gaussian noise.

We trained ten candidate classifiers jointly by minimizing binary cross-entropy on the two relevant classes per edge, with a penalty of $0.025$ times the squared cycle residual norm. The five reference classifiers used the same candidate simulations in separate fits without the penalty. For each of five training seeds we computed the residual norm with and without the reference, with unit weights in both graphs. We set a separate 95th-percentile cutoff for each score on 1,500 held-out simulations. On 200 further series (40 per model) we added $B(alpha bold(e)_1)$ to the candidate logits for $alpha in \{1,2,3,5\}$. We held the inputs and reference logits fixed. The same simulated data enter all five fits, so the SD across seeds measures training variability.

We compare the scores on the original and shifted versions of these series by the area under the receiver operating characteristic curve (AUROC) and the fraction exceeding the calibration cutoff. The intervention has $e=0$ for the change in the reference logits. The original logits may already contain errors. This design tests sensitivity to a known perturbation of learned ratios. It does not estimate the accuracy of a reference bridge for a trapped Markov chain.

=== Applications

We use the `sblrc-blr` data from PosteriorDB @magnusson2025posteriordb. With 100 observations, we cross predictor sets $\{1,2\}$, $\{1,2,3\}$, $\{1,2,3,4\}$, and $\{1,2,3,5\}$ with Gaussian or Student-$t_4$ errors and independent zero-mean normal coefficient priors of SD 2 or 10. The residual SD has a half-normal prior with scale 10. We then include all five predictors to extend the lattice from 16 to 20 models. For Gaussian likelihoods we integrate the coefficients analytically and use quadrature for the residual scale. For Student likelihoods we use importance sampling with a $t_7$ proposal centered at the mode and eight scrambled Sobol sequences of $2^(15)$ points each.

We also compare eight models for 486 runtime observations from the Linespots study @scholzLinespots. We cross four nested regressions with lognormal and shifted lognormal likelihoods. The regressions start with algorithm and prediction horizon, then add their interaction and groups of repository covariates. We use zero-mean normal priors with SD 5 for the intercept and 2.5 for slopes, and a half-normal prior with scale 2.5 for the residual SD. The shift is $min(y) u$ with $u tilde.op op("Beta")(1,3)$. Since this prior depends on the data, the comparisons involving a shift concern empirical Bayes normalizing constants. We integrate the coefficients analytically and use one- or two-dimensional quadrature.

For each application we ran 12 BlackJAX NUTS chains per model, with 300 warmup draws for PosteriorDB and 400 for Linespots, followed by 256 retained draws. Each of three replicates used two chains for planning and two others for estimation. For each model, the independent bridges used 512 proposal draws in addition to the 512 estimation draws. We counted the shared NUTS runs separately from the bridge evaluations. The adaptive SMC edges used a target effective sample fraction of $0.85$ and 16 random walk Metropolis moves or, on the 20-model graph, $0.92$ and six preconditioned Hamiltonian Monte Carlo moves of four leapfrog steps each. We fixed these schedules after the pilot and used no further refinement rounds in the adaptive SMC runs.


= Results

== Independent Warp-III had the lowest pairwise error in all three applications

On the 16-model PosteriorDB lattice, independent Warp-III had a mean RMSE of $0.00932$ nats compared with $0.03408$ for the most accurate graph configuration. On the eight Linespots models the corresponding errors were $0.01225$ and $0.09599$. On the extended 20-model lattice they were $0.01444$ and $0.10546$. We selected each graph configuration by its mean error over the same three replicates. Independent Warp-III used fewer density evaluations in each application (@tab:applications) and had smaller error in all nine paired comparisons (@fig:paired).

#figure(
  {
    let blue = rgb("#0072b2")
    let red = rgb("#c74d00")
    let series = (
      ("PosteriorDB (16)", "sota_posteriordb", "fep_2c_warp3_adapt"),
      ("Linespots (8)", "linespots_8model", "fep_w3_ess_c"),
      ("PosteriorDB (20)", "sblrc_20model_chasm", "fep_ess_hmc_tier_c"),
    )
    set text(size: 8.5pt)
    let xpos(x) = 106pt + x * 2150pt
    block(width: 452pt, height: 185pt, {
      place(top + left, dx: 107pt, dy: 1pt, circle(radius: 2.7pt, fill: blue))
      place(top + left, dx: 118pt)[Independent Warp-III]
      place(top + left, dx: 247pt, dy: 1pt, square(size: 5.4pt, fill: red))
      place(top + left, dx: 258pt)[Graph with lowest mean RMSE]
      for tick in range(7) {
        let x = xpos(tick * 0.025)
        place(top + left, dx: x, dy: 15pt, line(length: 136pt, angle: 90deg, stroke: 0.45pt + luma(210)))
        place(top + left, dx: x - 15pt, dy: 155pt, box(width: 30pt, align(center, str(tick / 40))))
      }
      for (i, (name, file, key)) in series.enumerate() {
        let rows = csv("../results/" + file + ".csv", row-type: dictionary)
        let y = 36pt + i * 47pt
        place(top + left, dy: y - 4pt)[#name]
        for j in range(3) {
          let get(k) = float(rows.find(r => r.method_key == k and r.rep == str(j)).rmse)
          let a = xpos(get("indep_warp3"))
          let b = xpos(get(key))
          let h = y + (j - 1) * 11pt
          place(top + left, dx: 88pt, dy: h - 3.5pt, text(size: 7.5pt, fill: luma(85), str(j + 1)))
          place(top + left, dx: a, dy: h, line(length: b - a, stroke: 0.9pt + luma(130)))
          place(top + left, dx: a - 2.5pt, dy: h - 2.5pt, circle(radius: 2.5pt, fill: blue))
          place(top + left, dx: b - 2.5pt, dy: h - 2.5pt, square(size: 5pt, fill: red))
        }
      }
      place(top + left, dx: 196pt, dy: 171pt)[Pairwise RMSE (nats)]
    })
  },
  caption: [Errors on the same posterior draws in each replicate. Each horizontal segment connects independent Warp-III and the graph configuration with the lowest mean error in that application. The number in parentheses is the number of models.],
) <fig:paired>

On the smaller lattice, the graph with two Warp-III substitutions per replicate reduced mean RMSE from $0.07059$ to $0.03408$. An independent Gaussian bridge had slightly higher RMSE than independent Warp-III, but used half as many calls and gave a smaller TVD. The largest estimated numerical standard error of a reference log marginal likelihood was $1.07 times 10^(-4)$.

On the extended lattice, adding the fifth predictor increased the Gaussian log marginal likelihood by $478.51$ nats relative to the first four predictors at prior SD 10. Only two of 36 edges connected the two groups of models. With a linear temperature schedule, the largest absolute pairwise error reached $356.96$ nats. Adaptive Hamiltonian moves reduced this maximum to $0.2604$. The largest standardized cycle score then ranged from $1.75$ to $2.52$ across replicates, while the largest forward–reverse discrepancy ranged from $10.21$ to $13.24$. The two checks measure different failures. A common error across the cut changes all between-group contrasts and cancels in every cycle.

On Linespots, the graph had 14 edges and seven independent cycles. Adaptive Metropolis moves reduced mean RMSE from $26.75009$ to $0.09599$ relative to Warp-III with linear SMC. The largest reported relative quadrature error was $1.16 times 10^(-7)$. In both this example and the extended lattice, small TVD coexisted with large errors in some pairwise comparisons. TVD gives little weight to errors among models with low posterior probabilities.

#figure(
  table(
    columns: 6, align: (left, right, right, right, right, right),
    stroke: none, inset: (x: 4pt, y: 2.8pt),
    table.hline(stroke: 0.8pt),
    table.header([*Estimator*], [*RMSE ± SD*], [*TVD*], [$Q/q$], [*Calls*], [*Seconds*]),
    table.hline(stroke: 0.4pt),

    table.cell(colspan: 6)[_PosteriorDB, 16 models, 120 pairs_],
    [Graph, HAC], [0.07059 ± 0.04866], [0.00075], [0.70], [124,928], [5.25],
    [Graph, adaptive Warp-III], [0.03408 ± 0.04055], [0.00037], [0.66], [137,216], [4.45],
    [Graph, lag zero], [0.06691 ± 0.04461], [0.00072], [0.79], [124,928], [5.25],
    [Graph, diagonal weights], [0.07560 ± 0.04180], [0.00080], [0.82], [124,928], [5.25],
    [Spanning tree], [0.11627 ± 0.08559], [0.00126], [–], [56,661], [2.01],
    [Independent Gaussian], [0.01109 ± 0.00052], [0.00005], [–], [16,384], [0.96],
    [Independent Warp-III], [0.00932 ± 0.00173], [0.00007], [–], [32,768], [0.99],
    [BlackJAX SMC], [0.61294 ± 0.08517], [0.00983], [–], [2,573,824], [7.75],
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 6)[_Linespots, 8 models, 28 pairs_],
    [Graph, linear SMC], [48.10503 ± 28.93384], [0.00009], [12.08], [1,387,520], [611.33],
    [Graph, Warp-III and linear SMC], [26.75009 ± 6.33740], [0.00002], [26.78], [1,074,176], [227.15],
    [Graph, adaptive Metropolis], [0.09599 ± 0.05515], [0.00002], [1.59], [4,298,752], [135.36],
    [Independent Warp-III], [0.01225 ± 0.00233], [0.00003], [–], [16,384], [6.62],
    [BlackJAX SMC], [2.92840 ± 0.78574], [0.00158], [–], [1,340,416], [111.44],
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 6)[_PosteriorDB, 20 models, 190 pairs_],
    [Graph, linear SMC], [188.01627 ± 17.33711], [0.00020], [3.88], [978,261], [46.07],
    [Graph, adaptive Metropolis], [0.74028 ± 0.62237], [0.00020], [1.14], [6,163,456], [35.28],
    [Graph, adaptive Hamiltonian], [0.10546 ± 0.05224], [0.00020], [1.03], [15,896,917], [43.32],
    [Independent Warp-III], [0.01444 ± 0.00486], [0.00023], [–], [40,960], [2.59],
    table.hline(stroke: 0.4pt),
  ),
  caption: [Errors against numerical integration and computational cost over three replicates. RMSE is in nats. Calls and seconds are replicate means, including first calls and excluding shared posterior sampling. Graph costs include planning. BlackJAX SMC uses logical target calls. The lag-zero and diagonal fits reuse the same edge calculations as the HAC fit.],
) <tab:applications>

The NUTS runs had no recorded divergences. Maximum $hat(R)$ was $1.0027$ on the 16-model lattice, $1.0053$ on Linespots, and $1.0143$ on the extended lattice. Average posterior sampling times including warmup were $14.58$, $109.60$, and $27.77$ seconds per replicate, respectively. On the smaller lattice, warmup and sampling averaged 150,719 and 91,707 integration steps. The stored summaries do not provide folded rank-normalized split-$hat(R)$, bulk and tail effective sample sizes, or separate compilation times.

== What the shared block contributes

In the decoupled simulation, the graph had lower RMSE than either independent bridge fitted to the full parameter vector. At $N=1024$ the mean errors were $0.0238$ for the graph, $0.1580$ for the Gaussian bridge, and $0.1531$ for Warp-III. Once we removed the independent block analytically, the Gaussian bridge had the smallest error, $0.0039$ nats (@tab:bench). The advantage over the two full-dimensional bridges therefore depends on how we handle a factor whose integral we already know.

#figure(
  include "../results/tables/tab1_benchmark.typ",
  caption: [Decoupled simulation with 120 pairs. FEP denotes the graph of pairwise bridges. Gen. and Diag. use full and diagonal covariance weights. Time for Diag. covers only the additional solve. The first budget includes compilation in the graph time. Each row summarizes 20 seeds except the final BlackJAX row, which uses five.],
) <tab:bench>

Across 60 graph fits we used direct importance sampling on 224 edges and BAR on 1,276. None required SMC. Adding ten edges to a spanning tree reduced RMSE at each fixed draw count, but also increased the number of evaluations. The tree with 1,024 draws had a lower RMSE than the graph with 512 draws ($0.0341$ versus $0.0403$) at 86,426 versus 73,421 evaluations. Only the latter fit supplied cycle checks.

Full covariance weighting had lower RMSE than diagonal weighting in 9 of 20 runs at each budget. At $N=1024$ the mean paired difference in RMSE (full minus diagonal) was $0.00047$ nats with standard error $0.00038$. At $N=256$ the full fit had smaller TVD in 17 of 20 runs. The independent fixed-schedule SMC estimates had large errors at all three budgets. Adaptive BlackJAX SMC reached the final temperature in all five runs at $N=512$ and had mean RMSE $1.7903$ nats at about 2.13 million evaluations.

In the coupled simulations the graph retained an advantage over both full-dimensional bridges at matched evaluation counts (@tab:coupled). The mean TVD on the eight-model graph was $0.0025 plus.minus 0.0012$ and the mean $Q/q$ was $0.899$. For the six-model comparison, adaptive BlackJAX SMC had mean RMSE $0.9337$ over five seeds at 771,584 evaluations. Since both conditional blocks integrate to one, these results leave open how much a graph saves when the latent variables also enter the likelihood.

#figure(
  table(
    columns: 5, align: (left, left, right, right, right), stroke: none,
    table.hline(stroke: 0.8pt),
    table.header([*Shared block*], [*Estimator*], [*Calls*], [*RMSE ± SD*], [*TVD*]),
    table.hline(stroke: 0.4pt),
    [Rosenbrock], [Graph], [27,648], [0.0460 ± 0.0196], [0.0019],
    [6 models], [Gaussian], [27,648], [0.2045 ± 0.0539], [0.0224],
    [], [Warp-III], [27,648], [0.1736 ± 0.0565], [0.0205],
    table.hline(stroke: 0.4pt),
    [Funnel and Rosenbrock], [Graph], [44,501], [0.0446 ± 0.0233], [0.0025],
    [8 models], [Gaussian], [44,501], [0.1354 ± 0.0490], [0.0171],
    [], [Warp-III], [44,501], [0.1391 ± 0.0388], [0.0204],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Coupled simulations with 512 exact posterior draws per model for estimation. Calls, pairwise RMSE in nats, and TVD are means over 12 seeds. Gaussian and Warp-III estimate the marginal likelihood of each model separately.],
) <tab:coupled>

== Interval coverage with short chains

With independent draws, the sandwich intervals covered 95.4% of contrasts. The fit using fixed shrinkage of $0.08$ and the Laplacian pseudoinverse covered 94.8%. With four 128-draw AR(1) chains, lag-zero covariance gave 72.3% coverage. Bartlett HAC increased coverage to 87.5%, still below the nominal 95% (@tab:coverage). The global test rejected in 11 of 80 HAC runs at a nominal 5% level. The intervals and test therefore remained miscalibrated even with stationary chains and correct marginal distributions.

#figure(
  table(
    columns: 4, align: (left, right, right, right), stroke: none,
    table.hline(stroke: 0.8pt),
    table.header([*Draws and covariance*], [*Coverage*], [$Q/q$ *± SD*], [*Rejections*]),
    table.hline(stroke: 0.4pt),
    [Independent, fixed shrinkage], [94.8%], [0.821 ± 0.645], [3/80],
    [Independent, sandwich], [95.4%], [0.854 ± 0.659], [3/80],
    [AR(1), lag zero], [72.3%], [4.118 ± 2.895], [53/80],
    [AR(1), Bartlett HAC], [87.5%], [1.436 ± 0.982], [11/80],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Calibration conditional on one pilot plan. Coverage averages the fraction of 15 contrasts covered in each of 80 runs. Rejections count runs with $Q$ above the nominal 95th percentile for four degrees of freedom.],
) <tab:coverage>


== Detecting an error and locating its source

The 29 edges formed 21 groups with distinct cycle signatures. Twelve edges belonged to four groups of tied scores. For injected errors of at least one nat, both diagonal and full GLS ranked the affected edge first in all 36 trials if ties counted, and uniquely first in 23 of 36 (@tab:fault). The directional check resolved all 36 cases and placed the affected edge uniquely first in 47 of 48 nonzero injections overall. It used a mean of 3.33 edges and 6,827 additional evaluations per alarm, compared with 59,392 for checking every edge. The forward audit repeated the injected error by design. A failure that affects both directions consistently need not yield this result.

#figure(
  table(
    columns: 5, align: (right, right, right, right, right), stroke: none,
    table.hline(stroke: 0.8pt),
    table.header([*Error (nats)*], [*Median max* $h_c$], [*Alarms*], [*Unique first*], [*After audit*]),
    table.hline(stroke: 0.4pt),
    [0], [1.93], [0/12], [–], [–],
    [0.5], [11.45], [12/12], [7/12], [11/12],
    [1], [16.74], [12/12], [7/12], [12/12],
    [2], [36.65], [12/12], [10/12], [12/12],
    [4], [156.53], [12/12], [6/12], [12/12],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Single-edge perturbations on 12 sets of draws reused across magnitudes. The last two columns count trials in which only the altered edge ranked first before and after the directional check. Diagonal and full GLS gave the same counts before the check.],
) <tab:fault>

In the separate blinded controls, the rule flagged 2 of 24 clean runs. Shifting the intercept draws by $1.25$ on one edge triggered 10 alarms in 12 runs and gave eight unique first ranks. A slope shift of $0.65$ at one vertex triggered 12 alarms in 12 runs. Changing the draws at a vertex need not give the same log ratio error on all of its edges.

On the eight-model mixture graph, the clean BAR fit gave no alarms in 24 trials. The median maximum cycle score was $1.56$. Checking direct importance sampling in both directions during planning reduced clean alarms from 6 of 24 to 0 of 24. When we used forward SMC on one edge, none of 12,288 final particles reached the negative mode. The mean absolute log ratio error on that edge was $1.112$ nats. The cycle rule flagged all 24 trials, and the affected edge ranked uniquely first in all 24, both before and after a BAR check.

The NUTS chains also missed the negative mode in every trial, with no divergences. The maximum split-$hat(R)$ exceeded $1.01$ in 19 of 24 trials and the unsplit value exceeded it in one. A cycle score exceeded 3 in all 24 trials, and at least one of the three highest-ranked edges touched the affected vertex in every trial. The vertex itself ranked first in 17 of 18 trials away from the hub. *Localization failed in all six trials at the degree-five hub.* Averaging scores over incident edges gave 17 correct first ranks in 24 trials overall. These alarms show that the fitted bridges disagreed in this configuration. Theorem 1 explains why even a large missed mass need not produce such disagreement.

== What the reference detected

Without the reference, the AUROC rounded to $0.500$ at each shift magnitude (@tab:anchor). For each seed we recorded the largest absolute change in residual norm over the 200 series. The largest of the four seed averages was $1.47 times 10^(-15)$ and the maximum over all seeds and shifts was $1.78 times 10^(-15)$. Even so, the fraction of correct model classifications fell from 62.8% without a shift to 39.2% at five nats.

#figure(
  table(
    columns: 6, align: (right, right, right, right, right, right), stroke: none,
    table.hline(stroke: 0.8pt),
    table.header([$alpha$], [$H_1(b,0)$], [*Mean score*], [*AUROC, original*], [*AUROC, anchored*], [*Flagged*]),
    table.hline(stroke: 0.4pt),
    [1], [0.816], [2.701], [0.500], [0.535 ± 0.014], [5.1% ± 1.8%],
    [2], [1.633], [3.064], [0.500], [0.630 ± 0.022], [5.6% ± 1.5%],
    [3], [2.449], [3.587], [0.500], [0.740 ± 0.023], [7.0% ± 2.2%],
    [5], [4.082], [4.881], [0.500], [0.895 ± 0.016], [21.0% ± 6.1%],
    table.hline(stroke: 0.8pt),
  ),
  caption: [Shifts of the first model's log potential on the complete five-model graph. The second column gives the norm of the projected perturbation in nats. The third gives the observed anchored norm after the shift, averaged over 200 series and five fits. The last column gives the percentage of shifted series above the anchored cutoff. Variation is one SD across training seeds.],
) <tab:anchor>

With the reference, mean AUROC increased from $0.535$ at one nat to $0.895$ at five nats. At five nats the residual norm of the perturbation alone was $4.082$. The observed mean anchored score rose from $2.574$ to $4.881$, a change of $2.308$ using the unrounded means. The cutoff flagged $21.0%$ of shifted series and $4.7%$ of clean series. Thus the score often ranked a shifted series above a clean one while leaving both below the cutoff. With the reference, classification accuracy at five nats was 42.7%.

= Discussion

For the three applications, we would estimate marginal likelihoods independently with Warp-III if the objective were accurate pairwise log Bayes factors. Even the most accurate graph configurations required more calls. In the simulations, comparisons on a common parameter space were useful when every model included the same curved block. If we could remove that block analytically, an independent bridge had the lowest error. Both coupled controls also permit analytic integration, so their results support reuse of shared structure when fitting the full model. They do not establish an advantage for latent variable models in general.

A reason to estimate additional comparisons is that they can reveal disagreement without reference marginal likelihoods. One can choose which additional comparisons to make by asking which errors the current graph would miss. For example, a third comparison across a two-edge cut can separate the two existing scores. Adding comparisons within either group cannot do so. If a sampler may have missed a mode, even a complete candidate graph leaves a coherent error undetected.

For that failure, the relevant property of a reference is how much its errors vary across candidates. @eq:floor gives a lower bound when we can limit that variation. If the reference comparisons use the same incomplete draws as the candidate bridges, they may reproduce the same error. Our classifier experiment held the reference logits fixed and did not vary their errors jointly with the candidate shifts. Estimating a useful bound on reference error for a given sampling scheme remains an open problem.

We would calibrate the decision rule separately from the graph fit. A cutoff chosen for one cycle does not control false alarms over many cycles. The 128-draw chains gave substantial undercoverage even after autocorrelation adjustment, and we omitted cross-covariances for SMC edges. In the learned-ratio experiment an AUROC of $0.895$ coexisted with a detection rate of 21% at the chosen cutoff. A decision to rerun an expensive comparison depends on the latter probability and on the cost of a false alarm.

#heading(level: 1, numbering: none)[Appendix A. GLS contrasts and scope of the formal proofs]

For mean-zero edge error with known covariance $Sigma succ 0$, let $Omega=Sigma^(-1)$ and $a^top bold(1)=0$. An unbiased linear estimator $c^top d$ of $a^top z$ must satisfy $B^top c=a$. Set $c_*=Omega B L_Omega^+ a$. Then $B^top c_*=a$ and $(c-c_*)^top Sigma c_*=0$. Hence
$
  c^top Sigma c = a^top L_Omega^+ a + (c-c_*)^top Sigma (c-c_*).
$
This proves the minimum variance property and uniqueness for each contrast. It also gives the Gaussian information bound on the centered subspace. This guarantee assumes known covariance. We estimate the weights in the experiments.

We formalized the finite-dimensional algebra in Lean 4.36.0 in the `CascadeVNext` namespace of the accompanying `pudding` repository. In `StateGraphGls.lean`, `gls_laplacian_eq_normal` identifies the diagonal-weight Laplacian equations with the normal equations. With fixed vertex values, `gls_residual_orthogonal` and `gls_pythagoras` give orthogonality and the loss decomposition. The two directions of the optimality argument are `gls_normal_equations_optimal` and `gls_minimizer_normal`. With positive diagonal variances and an invertible reduced normal matrix, `gls_gauss_markov` proves the left inverse and covariance identities and the positive semidefinite covariance difference. The results `gls_zero_residual_iff` and `gls_conservative_zero_holonomy` characterize exact fits under the fixed values and prove zero circulation on closed walks. The explicit triangle in `gls_triangle_witness` has minimum loss $1/3$.

In `CycleGraphHolonomy.lean`, `weighted_gls_pythagorean` gives the loss decomposition for a positive definite precision at a normal solution. The results `coherent_shift_zero_cycle_residual`, `single_vertex_modedrop_invisible`, and `single_vertex_modedrop_unbounded` establish the zero minima and the unbounded contrast example in Theorem 1. The projection kernel formulation follows from @eq:fit. The result `imperfect_anchor_exact_residual` proves the unique solution and minimum in @eq:exact. The proof of `imperfect_anchor_fiedler_lower_bound` assumes $B bold(1)=0$ and a positive lower bound for the Rayleigh quotient on centered vectors. It proves @eq:floor for every trial potential under those hypotheses.

The same file proves existence of a weighted fit and symmetry of the profile matrix. The result `two_edge_cut_equal_cycle_projection` assumes the signed cycle relation and $B^top Omega r=0$. The result `two_edge_cut_equal_profile_scores` applies to unrestricted edge data after multiplication by the profile matrix. Both assume one positive profile diagonal. The Lean axiom reports for the audited theorems list only `propext`, `Classical.choice`, and `Quot.sound`. The proofs do not cover the distributional claims, the consistency of HAC estimation, the asymptotic results in Theorem 3, or the numerical implementation.

#heading(level: 1, numbering: none)[Appendix B. Additional comparisons]

*Direction of tempering.* At 50,176 evaluations per run across 12 seeds, the edge with a change of prior and true log ratio $-52.59$ nats had RMSE $5.571$ under forward SMC and $0.774$ under equal weighting of the two directions. Mean errors were $-5.379$ and $0.408$ nats. Inverse variance weighting gave RMSE $3.232$. All 12 directional scores exceeded 3 (median $9.13$). On the comparison with greater overlap, forward SMC gave RMSE $0.0347$, equal weighting $0.0388$, and inverse variance weighting $0.0437$. No directional score exceeded 3 (median $0.44$).

*Mixture fits.* We added a two-dimensional private block with two symmetric modes, conditional on two regression slopes, with component SD $0.28$ and true log ratio $2.35$. With 512 draws and eight seeds per separation, the single-component and two-component BAR errors were $0.0708$ and $0.0218$ at separation parameter $1.2$, $0.0918$ and $0.0203$ at $2$, and $0.0742$ and $0.0167$ at $3$. When only one mode appeared in the pilot at $3$, the corresponding RMSEs were $0.0604$ and $0.0734$. Mean overlap was $0.625$ and $0.609$, respectively. Neither fit triggered the $0.05$ overlap rule in any of the eight runs.

*Adding models.* Starting with 12 models, we connected each of four new models to its three nearest neighbors by the pilot distance. We kept the old comparisons and their aligned influences, which require storage proportional to $|E|N$ at equal draw counts. With 512 draws and three seeds, the four updates required 32,768 additional evaluations, compared with 265,216 for four rebuilds. The final graphs had 31 and 25 edges and mean RMSEs of $0.0197 plus.minus 0.0087$ and $0.0334 plus.minus 0.0194$. A fresh fit on the 31-edge graph required 59,392 evaluations and had RMSE $0.0232 plus.minus 0.0083$.

#heading(level: 1, numbering: none)[Appendix C. Computational details]

The bridge experiments use double-precision JAX. In `run_bench.py`, the regression data seed is 2026. With seed indices $s$ starting at zero, the main simulation uses key $1000 N+37s+7$, the six-model control uses $33000+41s$, and the edge and sampler experiments use keys 9001 and 20260402. The 80-run coverage comparison and the eight-model control in `run_tier2_fixes.py` use key 55123 and keys $61000+53s$, respectively. The 80-run results come from `tier2_fixes_summary.json`. The earlier 40-run study in `bench_summary.json` gave 89.5% HAC coverage. The studies reuse draws, so we did not pool them. The NUTS keys in `run_sota_posteriordb.py` are 202617 and 202620 for the two PosteriorDB lattices and 202699 for Linespots. The archived bridge summaries do not record the package versions for these runs.

For the learned ratios we used `bench_layer4_flagship.py` and `layer4_flagship_results.json` from @scholzAmortized. The recorded JAX version is 0.12.1. We generated data with seed 5050 and used training keys based on $5000+100s$ for $s=0,dots,4$. Each classifier takes 40 transformed observations and six summary statistics as input and has two hidden layers of 44 and 20 units with SiLU activations. We used 2,500 AdamW steps with batches of 256, weight decay $10^(-4)$, and a cosine learning rate schedule from $0.0025$ to 5% of that value. Each reference batch has 128 candidate and 128 reference simulations.

#heading(level: 1, numbering: none)[AI assistance disclosure]

The author used Gemini 4 Neon and Gemini 4 Hydrogen for research, implementation, and drafting, and Codex for manuscript revision and consistency checks.
