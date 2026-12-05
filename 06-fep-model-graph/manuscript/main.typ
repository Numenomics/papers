#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference",
  subtitle: "Dimension-Lifted Edge Bridges, Generalized Influence-Function GLS, and Bidirectional Holonomy Diagnostics",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  keywords: (
    "Bayesian model selection",
    "Bayes factors",
    "bridge sampling",
    "cycle closure",
    "generalized least squares",
    "influence functions",
    "bidirectional SMC",
    "leave-one-edge-out diagnostics",
  ),
  bib-path: "/06-fep-model-graph/manuscript/references.bib",
)

#show table: set text(size: 8.2pt)
#show table: set par(justify: false)

= Introduction

Bayesian model discovery often compares families of competing probabilistic programs @box1976science @blei2014build @gelman2020bayesian. Automated discovery systems propose dozens of candidate models in parallel that vary across covariates, interaction terms, prior shrinkage scales, and structural assumptions @gandhi2025boxinggym @murphy2026model @yuh2026bayesian. Comparing $M$ candidate models ${M_1, dots, M_M}$ with unnormalized posteriors $ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m)$ on parameter spaces $Theta_m tilde.equiv RR^(d_m)$ requires accurate estimates of all $binom(M, 2)$ pairwise log-Bayes factors $Delta_(i j) = log(Z_j / Z_i)$, where $Z_m = integral_(Theta_m) ptilde_m(theta_m) dif theta_m$, and posterior model probabilities $P(M_m | y) prop Z_m P(M_m)$.

Standard Bayesian workflows estimate each $log Z_m$ independently using bridge sampling against a Gaussian proposal @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered Sequential Monte Carlo (SMC) @zhou2016toward. Independent estimation has two structural weaknesses. First, when competing models share high-dimensional non-Gaussian nuisance structure (such as hierarchical random effects or curved latent geometries), independent estimators pay the normalizing-constant variance of that shared block $M$ separate times. Second, independent runs offer no cross-model consistency check: if a sampler drops a posterior mode or suffers proposal mismatch on model $M_m$, the resulting bias in $log Zhat_m$ goes undetected.

Computational chemistry solved an analogous multi-state evidence problem using relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar. In ligand-binding FEP, molecules form vertices of a sparse perturbation graph, alchemical bridges estimate pairwise free-energy differences $Delta Delta G_(i j)$, and closed cycles enforce thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). Chemistry FEP operates on fixed-dimensional molecular Hamiltonians in a shared coordinate space. Lifting this architecture to general Bayesian model selection requires solving five problems:

1. *Varying-dimension and non-nested parameter spaces.* Distinct probabilistic programs have different parameter sets and dimensions ($d_i != d_j$). Any pairwise bridge must reconcile heterogeneous vertex parameter spaces without hand-crafted Reversible Jump bijections @green1995reversible.
2. *Adaptive local difficulty across edges.* Some model pairs differ by a mild prior change where one-way importance sampling suffices, whereas others introduce correlated covariates or shifted priors that require Meng-Wong bridge sampling or model-tempering SMC.
3. *Shared-node off-diagonal edge covariance.* Recycling endpoint posterior draws from model $M_i$ across all edges incident to vertex $i$ induces strong off-diagonal covariance $Cov(hat(Delta)_(i j), hat(Delta)_(i k)) != 0$ (reaching $|rho| approx 0.80$ to $0.86$ in practice). Standard diagonal-precision Laplacian reconciliation $W_E = diag(1 / hat(v)_e)$ ignores this correlation, losing statistical efficiency and miscalibrating cycle-closure $chi^2$ statistics.
4. *Fault localization under triangle symmetry.* When a single edge drops a mode, every cycle containing that edge displays non-zero holonomy. Even exact leave-one-edge-out (LOEO) residuals can tie when the corrupted edge sits inside a 3-cycle with a closely matched variance neighbor.
5. *Post-selection bias from adaptive refinement.* Inspecting cycle residuals and selectively re-running discrepant edges during final estimation conditions the output on observed Monte Carlo noise @taylor2015statistical.

We resolve all five problems in *Sheaf Model Selection* (FEP-style cycle-closure perturbation graphs). Given $M$ candidate models and pilot draws, we partition each edge's parameters into shared and private blocks and lift both endpoints onto a common product space using frozen conditional Multivariate Student-$t$ pseudo-priors (or, for multimodal private blocks, a normalized $C$-component conditional Mixture of Multivariate Student-$t$s, `ConditionalMixStudentT`). Fubini's theorem guarantees exact marginal likelihood ratios for arbitrary pseudo-prior error. We build a sparse 2-edge-connected perturbation graph ($|E| in [1.5 M, 2 M]$) using shared-coordinate Bhattacharyya distances and support $O(1)$ incremental online model attachment ($M -> M + 1$ hot-reload), which appends only $k in {2, 3}$ new edges and $k - 1 >= 1$ diagnostic cycles without re-evaluating cached edges.

Each edge routes across a 3-tier estimator hierarchy whose hardest tier runs bidirectional (50/50 split) forward ($i -> j$) and reverse ($j -> i$) replicated SMC bridges with an orthogonal forward-reverse discrepancy alarm $z_e^"bi"$. Across all edges, we compute exact per-sample empirical influence functions $psi_(e, m, n)$ to form the full positive-definite edge covariance matrix $hat(Sigma)_Delta$, solve the Generalized DiffNet GLS normal equations $(B^top hat(Sigma)_Delta^(-1) B)^+ B^top hat(Sigma)_Delta^(-1) hat(Delta)$ attaining the asymptotic Cramér-Rao bound, derive the generalized Sherman-Morrison LOEO blame score $t_e^"blame" = (|(Omega r)_e|) / sqrt((M_Omega)_(e e))$, and enforce a strict two-phase planning-execution random-key split ($kappa_"plan" perp kappa_"exec"$) that prevents adaptive-bias leakage.

On a 16-model hierarchical regression family with a shared 10-dimensional non-Gaussian Rosenbrock latent block and exact analytical log-evidences, Generalized GLS cuts pairwise log-Bayes factor RMSE by 6.4x at $N = 1024$ (and posterior model probability TVD by 11x to 58x across draw budgets) relative to matched-budget independent bridge sampling, improves analytical $chi^2 / "df"$ calibration from $0.77$ to $1.11$ at $N = 512$, and lowers RMSE by 32% to 50% relative to a spanning-tree ablation. On a hard prior-shifted edge ($Delta = -52.59$ nats), splitting Tier C SMC 50/50 bidirectionally at identical compute cuts RMSE by 45% ($6.37 -> 3.51$ nats) while emitting a median $8.52 sigma$ discrepancy alarm (100% recall, 0% null false-alarm rate).

Under synthetic silent mode-drop corruptions on a 29-edge graph, Generalized GLS LOEO raises Top-1 blame localization on corruptions $>= 1$ nat from 72.2% (Diagonal-GLS) to 80.6%. Adding the orthogonal bidirectional discrepancy audit $z_e^"bi"$ breaks triangle symmetries to reach 100.0% Top-1 localization (36/36 on $>= 1$ nat; 97.9% across all corruptions including $0.5$ nats) at a 0.0% null false-positive rate. On a bimodal private-parameter edge ablation ($12 sigma$ to $30 sigma$ mode separation), replacing a unimodal Student-$t$ pseudo-prior with a 2-component `ConditionalMixStudentT` raises BAR overlap by 1.95x to 3.66x (keeping $I_(i j) > 0.91$) and cuts log-BF RMSE by 3.25x to 4.53x. Growing a cached 12-model graph sequentially to 16 models via incremental online attachment ($k = 3$ neighbors per model) cuts cumulative log-density evaluations by 8.93x ($242,347 -> 27,136$) relative to full graph rebuilds while achieving lower final RMSE ($0.0189$ vs. $0.0372$ nats; 11.8x better than matched-budget independent bridge sampling).

= Related Work and Novelty Boundaries

== Marginal Likelihood and Pairwise Model Bridges

Meng and Wong @meng1996simulating introduced asymptotically optimal bridge sampling for estimating normalizing-constant ratios, and Gelman and Meng @gelman1998simulating unified importance, bridge, and path sampling along continuous families of intermediate densities. Gronau, Singmann, and Wagenmakers @gronau2020bridgesampling popularized single-model bridge sampling against a fitted Gaussian proposal (`bridgesampling`). For multi-model inference across differing dimensions, Green @green1995reversible introduced Reversible Jump MCMC (RJMCMC), and Karagiannis and Andrieu @karagiannis2013annealed improved acceptance rates with annealed importance sampling bridges (`aisRJ`). Carlin and Chib @carlin1995bayesian avoided Jacobian derivations by embedding all $M$ models in a global product space with pseudo-priors, Godsill @godsill2001relationship unified RJMCMC and product-space sampling in composite parameter spaces, and Barker and Link @barker2013bayesian showed that conditional pseudo-priors let single-model MCMC draws be recycled into trans-dimensional moves.

Sequential Monte Carlo methods estimate marginal likelihoods by annealing from prior to posterior @zhou2016toward or by tempering directly from an approximating model to a target model @mlikota2022sequential. Single-model diagnostics such as Pareto-smoothed importance sampling (PSIS-LOO) @vehtari2017practical and power-scaling sensitivity @kallioinen2024detecting assess predictive fit and prior influence, but neither computes global Bayes factors across a model family nor checks multi-model cycle consistency.

Our method builds on Godsill's composite space @godsill2001relationship and Barker-Link pseudo-priors @barker2013bayesian, lifting models locally along graph edges instead of globally in $product_(m=1)^M Theta_m$. Local lifting keeps edge dimension small while enabling global synchronization across all $M$ models.

== Chemistry FEP Networks, Hodge Theory, and Cellular Sheaves

In computational chemistry, Bennett @bennett1976efficient introduced the Bennett Acceptance Ratio (BAR), and Shirts and Chodera @shirts2008statistically generalized it to MBAR across multiple equilibrium states, with overlap diagnostics standardized in @klimovich2015guidelines and ensemble biasing in @pitera2012use. Wang et al. @wang2013modeling @wang2015accurate deployed automated relative binding free-energy (RBFE) perturbation graphs with cycle-closure reconciliation, Xu @xu2019optimal introduced DiffNet for A- and D-optimal variance allocation across pairwise difference networks @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal demonstrated that weighted least squares over cyclic graphs outperforms spanning trees, and Ding and Drohan @ding2024bayesmbar @ding2024cbayesmbar formulated Bayesian MBAR on cyclic graphs.

Algebraically, cycle-closure reconciliation is an instance of combinatorial Hodge decomposition @jiang2011statistical and weighted graph Laplacian electrical networks @spielman2011graph. When vertices carry distinct parameter spaces $Theta_m$ connected by projection maps onto shared coordinates, the model graph forms a discrete cellular sheaf @hansen2019toward.

*Boundary with fixed-Hamiltonian FEP/DiffNet.* We credit @bennett1976efficient @shirts2008statistically @wang2015accurate @xu2019optimal for weighted Laplacian reconciliation. Unlike chemistry FEP, where all vertices share a fixed-dimensional molecular configuration space and edges come from independent alchemical trajectories, Bayesian model graphs have heterogeneous, non-nested parameter stalks $Theta_m tilde.equiv RR^(d_m)$, reuse vertex draws across incident edges (inducing strong off-diagonal covariance), and suffer asymmetric pseudo-prior or mode-drop collapse. Our contribution is lifting cycle-closure networks to trans-dimensional probabilistic programs via conditional Student-$t$ bridges, Generalized DiffNet GLS with empirical influence-function covariance $hat(Sigma)_Delta^(-1)$, bidirectional Tier C SMC discrepancy alarms, exact generalized Sherman-Morrison LOEO blame localization @cook1977detection @belsley1980regression, and two-phase selective-inference protection @taylor2015statistical.

= Mathematical Formulation and Theoretical Guarantees

Let ${M_1, dots, M_M}$ be a family of candidate Bayesian models with unnormalized log-densities $ell_m(theta_m) = log ptilde_m(theta_m)$ on $Theta_m tilde.equiv RR^(d_m)$ and marginal likelihoods $Z_m = integral_(Theta_m) exp(ell_m(theta_m)) dif theta_m$.

== Conditional Student-$t$ Dimension-Lifting Edge Bridges

Consider any directed edge $e = (i -> j)$ between models $M_i$ and $M_j$ with named parameter tuples. Partition the union of parameter names into three disjoint blocks: shared parameters $theta_S in RR^(d_S)$ present in both models, $M_i$-private parameters $theta_(i without j) in RR^(d_(i without j))$, and $M_j$-private parameters $theta_(j without i) in RR^(d_(j without i))$. Define the lifted edge space $Theta_(i j) = RR^(d_S) times RR^(d_(i without j)) times RR^(d_(j without i))$.

Attach frozen, strictly normalized conditional densities $q_(j without i)(theta_(j without i) | theta_S)$ and $q_(i without j)(theta_(i without j) | theta_S)$ to define the lifted unnormalized densities on $Theta_(i j)$:
$
  tilde(P)_i^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_i(theta_S, theta_(i without j)) dot q_(j without i)(theta_(j without i) | theta_S), \
  tilde(P)_j^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_j(theta_S, theta_(j without i)) dot q_(i without j)(theta_(i without j) | theta_S).
$ <eq:lifted-pair>

#theorem(title: "Exact Evidence Invariance of Conditional Dimension-Lifting Bridges")[
  Suppose $q_(j without i)(dot | theta_S)$ and $q_(i without j)(dot | theta_S)$ are proper probability densities for every $theta_S in RR^(d_S)$, meaning $integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) = 1$ and $integral_(RR^(d_(i without j))) q_(i without j)(theta_(i without j) | theta_S) dif theta_(i without j) = 1$, and that $0 < Z_i, Z_j < infinity$. Then the lifted normalizing constants equal the original marginal likelihoods identically:
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j) = Z_i, quad
    integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j.
  $
  Consequently, the lifted log-evidence ratio $log((integral tilde(P)_j^((i j))) / (integral tilde(P)_i^((i j)))) = log(Z_j / Z_i) = Delta_(i j)$ is invariant to any approximation error in $q_(j without i)$ and $q_(i without j)$.
]

#proof[
  Since $ptilde_i(theta_S, theta_(i without j)) >= 0$ and $q_(j without i)(theta_(j without i) | theta_S) >= 0$ are measurable non-negative functions on the product space $Theta_i times RR^(d_(j without i))$, Tonelli's / Fubini's theorem permits iterated integration:
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j)
    = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) ( integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) ) dif theta_S dif theta_(i without j)
    = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) dif theta_S dif theta_(i without j)
    = Z_i.
  $
  The identical calculation integrating out $theta_(i without j)$ yields $integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j$. Taking the log-ratio gives $Delta_(i j)$ independently of $q_(j without i)$ and $q_(i without j)$.
]

Although any proper conditional density preserves exactness, Monte Carlo bridge variance is minimized when $q_(j without i)(theta_(j without i) | theta_S)$ approximates the true conditional posterior $p_j(theta_(j without i) | theta_S, y)$ while maintaining heavier tails to prevent importance-weight explosions. From Phase 1 pilot posterior draws of model $M_j$, we fit a ridge-regularized conditional Multivariate Student-$t_nu$ distribution ($nu = 5$):
$
  mu_(P | S)(theta_S) &= hat(mu)_P + hat(A)(theta_S - hat(mu)_S), quad
  hat(A) = hat(Sigma)_(P S)(hat(Sigma)_(S S) + lambda I)^(-1), \
  hat(Sigma)_(P | S) &= (nu - 2) / nu c_"inf"^2 (hat(Sigma)_(P P) - hat(A) hat(Sigma)_(S P)) + epsilon I,
$ <eq:cond-student-t>
with ridge $lambda = 10^(-3)$, scale inflation $c_"inf" = 1.15$, and jitter $epsilon = 10^(-4)$. Sampling from the lifted endpoint $P_i^((i j))$ requires no additional MCMC: we take existing posterior draws $(theta_S, theta_(i without j)) tilde p_i$ and append $theta_(j without i) tilde q_(j without i)(dot | theta_S)$ in closed form. Because the shared block $theta_S$ appears in both $ptilde_i$ and $ptilde_j$, its normalizing constant cancels directly in the log-density ratio $log tilde(P)_j^((i j)) - log tilde(P)_i^((i j))$.

*Multimodal Conditional Pseudo-Priors (`ConditionalMixStudentT`).* When a private parameter block $theta_P | theta_S$ is multimodal (for example, a sign-unidentified factor loading or symmetric interaction), a unimodal conditional Student-$t$ centers its mass in the low-density valley between modes, collapsing bridge overlap. We generalize @eq:cond-student-t to a strictly normalized $C$-component ($C = 2$) conditional Mixture of Multivariate Student-$t_nu$ densities:
$
  q_"mix"(theta_P | theta_S) = sum_(c=1)^C pi_c \, t_nu (theta_P | mu_(P, c) + A_c (theta_S - mu_(S, c)), Sigma_(P | S, c)),
  quad pi_c > 0, quad sum_(c=1)^C pi_c = 1.
$ <eq:cond-mix-t>
Parameters ${(pi_c, mu_(S, c), mu_(P, c), A_c, Sigma_(P | S, c))}_(c=1)^C$ are fitted deterministically from Phase 1 pilot draws via 1st-principal-component quantile initialization on global conditional residuals followed by Student-$t$ EM updates (with final scale inflation $c_"inf"^2$ for tail dominance). Pointwise evaluation is exact in closed form via $log q_"mix"(theta_P | theta_S) = logsumexp_c (log pi_c + log t_nu (theta_P | mu_(P | S, c)(theta_S), Sigma_(P | S, c)))$, and exact sampling draws a categorical component index $c tilde op("Cat")(pi)$ followed by a closed-form draw from component $c$. By linearity of integration and Theorem 1,
$
  integral_(RR^(d_P)) q_"mix"(theta_P | theta_S) dif theta_P
  = sum_(c=1)^C pi_c integral_(RR^(d_P)) t_nu (theta_P | mu_(P | S, c)(theta_S), Sigma_(P | S, c)) dif theta_P
  = sum_(c=1)^C pi_c dot 1 = 1
$
identically for every $theta_S in RR^(d_S)$, so `ConditionalMixStudentT` preserves exact marginal likelihood ratios while covering separated conditional modes tightly.

== Sparse 2-Edge-Connected Topology and Bidirectional 3-Tier Router

Evaluating all $binom(M, 2)$ edges costs $O(M^2)$, whereas a minimum spanning tree ($M - 1$ edges) contains zero cycles and cannot detect silent failures. Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score every candidate pair $(i, j)$ using pilot moments $(hat(mu)_m, hat(Sigma)_m)$ on shared coordinates $theta_S$ plus a dimension-lift penalty:
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)),
$ <eq:edge-cost>
with $gamma = 0.35$ (and $D_B = 5.0$ when $d_S = 0$ for completely non-nested pairs). We construct the Kruskal minimum spanning tree $T$ ($M - 1$ edges) and greedily add low-cost non-tree chords $(u, v) in.not T$ that cover uncovered tree edges until every edge in $T$ participates in at least one cycle, guaranteeing 2-edge-connectivity. A small budget of additional low-cost chords (total $|E| in [1.5 M, 2 M]$) places edges inside overlapping cycles to strengthen fault localization. Each non-tree chord $e_"ch" = (u, v)$ defines a unique fundamental cycle $C$ through $T$ with signed indicator vector $c_C in {-1, 0, +1}^(|E|)$.

Along each directed edge $e = (i -> j)$, a 3-tier router selects the cheapest accurate estimator during Phase 1:
- *Tier A (Direct IS / PSIS).* Used when $d_(j without i) = 0$, pilot $ESS / N >= 0.25$, and PSIS Pareto shape $khat < 0.5$ @vehtari2017practical. Evaluates $hat(Delta)_e = logsumexp_n (ell_j^((i j))(theta_n) - ell_i^((i j))(theta_n)) - log N$ with self-normalized weights $tilde(w)_(e, n)$ and empirical influence function $psi_(e, i, n) = N_i tilde(w)_(e, n) - 1$.
- *Tier B (Meng-Wong BAR Bridge).* Default for lifted edges or whenever Tier A fails its overlap or $khat$ check. Solves the log-space Meng-Wong fixed point @meng1996simulating @bennett1976efficient and records the asymptotic BAR variance, overlap factor $I_(i j) in [0, 1]$, and exact per-sample influence functions $psi_(e, i, n), psi_(e, j, n)$.
- *Tier C (Bidirectional Replicated Model-Tempering SMC).* Triggered when $I_(i j) < 0.05$ or by Phase 1 holonomy escalation. We split the particle budget 50/50 between independent forward ($i -> j$) and reverse ($j -> i$) replicated geometric SMC bridges ($R = 4$ replicates per direction, matching total log-density evaluations identically). Let $(hat(Delta)_(i -> j), hat(v)_(i -> j))$ and $(hat(Delta)_(j -> i), hat(v)_(j -> i))$ denote the forward and reverse estimates (where $hat(Delta)_(j -> i)$ estimates $-Delta_(i j)$). We pool them via exact inverse-variance weighting and emit a per-edge forward-reverse discrepancy $z$-score:
$
  hat(Delta)_e = (w_"fwd" hat(Delta)_(i -> j) - w_"rev" hat(Delta)_(j -> i)) / (w_"fwd" + w_"rev"), quad
  hat(v)_e = 1 / (w_"fwd" + w_"rev"), quad
  z_e^"bi" = (|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)|) / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)),
$ <eq:bi-smc>
where $w_"fwd" = 1 / hat(v)_(i -> j)$ and $w_"rev" = 1 / hat(v)_(j -> i)$. Because forward and reverse particle pools are independent,
$
  Cov(hat(Delta)_e, hat(Delta)_(i -> j) + hat(Delta)_(j -> i))
  = (w_"fwd" hat(v)_(i -> j) - w_"rev" hat(v)_(j -> i)) / (w_"fwd" + w_"rev") = 0.
$
Thus $z_e^"bi"$ is statistically orthogonal to the pooled edge estimate $hat(Delta)_e$ (and hence to the graph-level cycle-closure residual $t_e^"blame"$). Under exactness, $z_e^"bi" tilde |Normal(0, 1)|$, while any one-way mode drop or annealing lag spikes $z_e^"bi"$ on edge $e$ alone, breaking triangle symmetries.

== Generalized DiffNet GLS with Empirical Influence-Function Covariance

When posterior draws from vertex $m$ are reused across all edges incident to $m$, incident edge estimates are statistically correlated. For each Tier A or Tier B edge $e = (i -> j)$, the estimator admits the first-order asymptotically linear expansion
$
  hat(Delta)_e - Delta_e = 1 / N_i sum_(n=1)^(N_i) psi_(e, i, n) + 1 / N_j sum_(n=1)^(N_j) psi_(e, j, n) + o_p(N^(-1/2)).
$ <eq:if-expansion>
For Tier A Direct IS, the delta method gives $psi_(e, i, n) = N_i tilde(w)_(e, n) - 1$ and $psi_(e, j, n) equiv 0$, whose sample variance $N_i^(-2) sum_n psi_(e, i, n)^2 = 1 / ESS_e - 1 / N_i$ matches the importance-sampling variance identically. For Tier B Meng-Wong BAR solving $g(r) = N_i^(-1) sum_n f_1(l_(1, n); r) - N_j^(-1) sum_n f_2(l_(2, n); r) = 0$ with $f_1(l; r) = (s_1 e^(r - l) + s_2)^(-1)$ and $f_2(l; r) = (s_1 + s_2 e^(l - r))^(-1)$, differentiating yields $-g'(r) = EE_1[f_1(1 - s_2 f_1)] + EE_2[f_2(1 - s_1 f_2)] = EE_1[f_1] = mu_f$ at exactness, giving the exact M-estimation influence functions:
$
  psi_(e, i, n) = +(f_1(l_(1, n); hat(r)) - bar(f)_1) / bar(f)_1, quad
  psi_(e, j, n) = -(f_2(l_(2, n); hat(r)) - bar(f)_2) / bar(f)_2.
$ <eq:bar-if>

Because draws from distinct models $m != m'$ are independent, stacking the centered influence vectors incident to each vertex $m$ into $Psi_m in RR^(|E| times N_m)$ yields the exact positive semi-definite empirical edge covariance matrix:
$
  hat(Sigma)_(Delta, "IF") = sum_(m=1)^M 1 / (N_m (N_m - 1)) Psi_m Psi_m^top + diag(v_"extra"), \
  hat(Sigma)_Delta = (1 - alpha) hat(Sigma)_(Delta, "IF") + alpha diag(hat(Sigma)_(Delta, "IF")) + epsilon I,
$ <eq:edge-cov>
where $v_"extra"$ contributes replicate variance on Tier C SMC edges and correlation-preserving ridge shrinkage ($alpha = 0.08$, $epsilon = 10^(-8)$) guarantees strict positive definiteness ($hat(Sigma)_Delta succ 0$) for inversion $Omega = hat(Sigma)_Delta^(-1)$.

Let $B in RR^(|E| times M)$ be the directed edge-vertex incidence matrix with $B_(e, j) = +1$ and $B_(e, i) = -1$ for $e = (i -> j)$. Form the *Generalized Graph Laplacian* $L_Omega = B^top Omega B$ and its spectral Moore-Penrose pseudoinverse $L_Omega^+$ (discarding the zero eigenvalue of $op("span")(bold(1))$ using a relative cutoff $tau_"eig" = max(10^(-10), 10^(-9) lambda_max(L_Omega))$ for numerical stability).

#theorem(title: "Generalized DiffNet GLS Optimality and Asymptotic Cramér-Rao Efficiency")[
  Let $G = (V, E)$ be a connected perturbation graph and suppose $hat(Delta) = B z_"true" + epsilon$ with $EE[epsilon] = 0$ and positive-definite shared-node covariance $Cov(epsilon) = Sigma_Delta succ 0$. Let $Omega = Sigma_Delta^(-1)$ and $L_Omega = B^top Omega B$. Then:
  1. The Generalized DiffNet GLS estimator $hat(z)_"rel"^"GLS" = L_Omega^+ B^top Omega hat(Delta)$ is the unique minimum-variance linear unbiased estimator (BLUE) of every contrast $a^top z_"true"$ ($a^top bold(1) = 0$), attaining the asymptotic Cramér-Rao lower bound $Cov(a^top hat(z)_"rel"^"GLS") = a^top (B^top Sigma_Delta^(-1) B)^+ a$ under the asymptotically normal edge model $hat(Delta) tilde.op Normal(B z_"true", Sigma_Delta)$.
  2. For any diagonal precision matrix $W_E = diag(1 / v_e)$, the Diagonal-GLS estimator $hat(z)_"rel"^"diag" = L_(W_E)^+ B^top W_E hat(Delta)$ satisfies $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$ in the Loewner order on $bold(1)^perp$, with strict inequality whenever $Sigma_Delta W_E B$ is not contained in $op("im")(B)$.
  3. Because $hat(Sigma)_Delta ->^p Sigma_Delta$ by the Law of Large Numbers on the empirical influence functions @eq:if-expansion through @eq:edge-cov, the feasible Generalized GLS estimator achieves the same asymptotic Cramér-Rao covariance $(B^top Sigma_Delta^(-1) B)^+$ as oracle GLS.
]

#proof[
  For any linear unbiased contrast estimator $c^top hat(Delta)$ of $a^top z_"true"$ ($a^top bold(1) = 0$), unbiasedness requires $B^top c = a$. Minimizing $Var(c^top hat(Delta)) = c^top Sigma_Delta c$ subject to $B^top c = a$ via Lagrange multipliers yields $Sigma_Delta c = B lambda$, hence $c = Omega B lambda$ and $B^top Omega B lambda = L_Omega lambda = a$. Since $G$ is connected and $Omega succ 0$, $op("ker")(L_Omega) = op("span")(bold(1))$ and $a perp bold(1)$, giving the unique orthogonal solution $lambda = L_Omega^+ a$ and $c_* = Omega B L_Omega^+ a$. Its variance is $c_*^top Sigma_Delta c_* = a^top L_Omega^+ B^top Omega Sigma_Delta Omega B L_Omega^+ a = a^top L_Omega^+ a$. Under $hat(Delta) tilde Normal(B z_"true", Sigma_Delta)$, the Fisher information for $z_"true"$ on $bold(1)^perp$ is $cal(I)(z) = B^top Sigma_Delta^(-1) B = L_Omega$, so $L_Omega^+$ is the exact Cramér-Rao lower bound.

  For Part 2, let $c_"diag" = W_E B L_(W_E)^+ a$; since $B^top c_"diag" = a$, Gauss-Markov optimality implies $c_*^top Sigma_Delta c_* <= c_"diag"^top Sigma_Delta c_"diag"$ for every $a perp bold(1)$, with equality for all $a$ iff $c_"diag" = c_*$, i.e., iff $Sigma_Delta W_E B L_(W_E)^+ = B L_Omega^+$, which holds iff $op("im")(Sigma_Delta W_E B) subset.eq op("im")(B)$.

  For Part 3, with $alpha = o(1)$ shrinkage as $N -> infinity$, $hat(Sigma)_Delta ->^p Sigma_Delta succ 0$ and the continuous mapping theorem gives $hat(Omega) = hat(Sigma)_Delta^(-1) ->^p Omega$ and $L_(hat(Omega))^+ ->^p L_Omega^+$, so $sqrt(N)(hat(z)_"rel"^"GLS" - z_"true") ->^d Normal(0, N L_Omega^+)$ by Slutsky's theorem.
]

Under full covariance $hat(Sigma)_Delta$, the pure-edge residuals $r = hat(Delta) - B hat(z)_"rel"^"GLS"$ yield the calibrated global chi-squared statistic $Q_"cycle" = r^top Omega r tilde chi^2_(|E| - M + 1)$ and correlated fundamental-cycle holonomy $h_C = (|c_C^top hat(Delta)|) / sqrt(c_C^top hat(Sigma)_Delta c_C)$.

== Exact Generalized Sherman-Morrison Leave-One-Edge-Out Blame Localization

Define the symmetric positive semi-definite residual precision matrix $M_Omega := Omega - Omega B L_Omega^+ B^top Omega$ and precision-weighted residual vector $u := M_Omega hat(Delta) = Omega r$.

#theorem(title: "Exact Generalized Sherman-Morrison Leave-One-Edge-Out Blame Distribution")[
  Let $G = (V, E)$ be a connected graph with edge covariance $Sigma_Delta succ 0$ and $Omega = Sigma_Delta^(-1)$. Consider the single-edge silent mode-drop model $hat(Delta) = B z_"true" + delta e_k + epsilon$ with $epsilon tilde Normal(0, Sigma_Delta)$. Then:
  1. $(M_Omega)_(k k) > 0$ holds if and only if $G without {k}$ remains connected; hence $(M_Omega)_(k k) > 0$ for every $k in E$ if and only if $G$ is 2-edge-connected.
  2. Whenever $(M_Omega)_(k k) > 0$, the exact generalized leave-one-edge-out (profile-GLS) shift estimator for edge $k$ is
  $
    hat(delta)_k = ((Omega r)_k) / ((M_Omega)_(k k)),
  $
  and deleting edge $k$ reduces the global cycle-closure statistic by exactly $Q_"cycle" - Q_"cycle"^((-k)) = ((Omega r)_k)^2 / (M_Omega)_(k k)$.
  3. Under $H_0: delta = 0$, $Var(hat(delta)_k) = 1 / (M_Omega)_(k k)$, so the studentized generalized blame score
  $
    t_k^"blame" := (|hat(delta)_k|) / sqrt(Var(hat(delta)_k)) = (|(Omega r)_k|) / sqrt((M_Omega)_(k k))
  $
  follows a folded standard normal distribution $|Normal(0, 1)|$, and reduces identically to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = diag(1 / hat(v)_e)$.
]

#proof[
  Since $M_Omega B = Omega B - Omega B L_Omega^+ L_Omega = 0$ and $M_Omega Sigma_Delta M_Omega = M_Omega$, we have $M_Omega succ.eq 0$. Thus $(M_Omega)_(k k) = e_k^top M_Omega e_k = 0$ iff $M_Omega e_k = 0$, which is equivalent to $Omega^(1/2) e_k in op("im")(Omega^(1/2) B)$, i.e., $e_k in op("im")(B)$. Because $B z = e_k$ requires $z$ to be constant on each connected component of $G without {k}$ while jumping by $1$ across $k$, $e_k in op("im")(B)$ holds iff $k$ is a cut-edge (bridge). Thus $(M_Omega)_(k k) > 0$ for all $k$ iff $G$ is 2-edge-connected.

  Profiling out $z$ in $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ yields the quadratic objective $(hat(Delta) - delta e_k)^top M_Omega (hat(Delta) - delta e_k) = Q_"cycle" - 2 delta u_k + delta^2 (M_Omega)_(k k)$. Minimizing over $delta$ gives $hat(delta)_k = u_k / (M_Omega)_(k k)$ and $Q_"cycle"^((-k)) = Q_"cycle" - u_k^2 / (M_Omega)_(k k)$ @cook1977detection @belsley1980regression.

  Under $H_0$, $u = M_Omega epsilon$ satisfies $EE[u] = 0$ and $Cov(u) = M_Omega Sigma_Delta M_Omega = M_Omega$, so $Var(u_k) = (M_Omega)_(k k)$ and $t_k^"blame" = (|u_k|) / sqrt((M_Omega)_(k k)) tilde |Normal(0, 1)|$. When $Omega = W_E = diag(1 / hat(v)_e)$, $u_k = r_k / hat(v)_k$ and $(M_Omega)_(k k) = (1 - H_(k k)) / hat(v)_k$, recovering $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ identically.
]

When an edge $k$ also possesses an orthogonal bidirectional discrepancy score $z_k^"bi"$ (either from Tier C execution or from a targeted bidirectional audit triggered on top LOEO suspects when $max_C h_C > tau_"hol"$), independence under $H_0$ implies $S_k = (t_k^"blame")^2 + (z_k^"bi")^2 tilde chi^2_2$ with survival probability $p_k = exp(-S_k / 2)$. Mapping $p_k$ back to the common $|Normal(0, 1)|$ scale via $z_k^"comb" = Phi^(-1)(1 - p_k / 2)$ places audited and unaudited edges on the exact same calibrated null distribution while immediately breaking triangle ties.

== Two-Phase Holonomy Refinement

Inspecting $h_C$ and $t_e^"blame"$ and re-running only flagged edges within the final estimate introduces selective-inference bias @taylor2015statistical. We enforce a strict two-phase random-key contract (Algorithm 1):

#algorithm(title: "Two-Phase Generalized Cycle-Closure Perturbation Graph")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase 1 pilot draws (key $kappa_"plan"$), Phase 2 execution draws (independent key $kappa_"exec" perp kappa_"plan"$), holonomy threshold $tau_"hol" = 3.0$, max refinement rounds $K_"ref" = 3$.
  1. *Phase 1 (Planning, $kappa_"plan"$ only):* Compute shared-coordinate Bhattacharyya costs @eq:edge-cost and build 2-edge-connected graph $G = (V, E)$ with fundamental cycles ${C_1, dots, C_b}$.
  2. For each edge $e = (i -> j)$, fit conditional Student-$t_5$ pseudo-priors @eq:cond-student-t from pilot draws and assign initial tier (Tier A if $d_(j without i) = 0$, $ESS / N >= 0.25$, $khat < 0.5$; Tier B if $I_(i j) >= 0.05$; else Bidirectional Tier C SMC).
  3. Assemble $hat(Sigma)_Delta$ via @eq:edge-cov and solve Generalized GLS on pilot estimates. While $max_C h_C > tau_"hol"$ or $max_e z_e^"bi" > tau_"hol"$ (up to $K_"ref"$ rounds), select $e^* = op("arg max")_e z_e^"comb"$, upgrade its tier (Tier A $->$ Tier B $->$ Bidirectional Tier C $-> 2 times$ SMC steps), re-estimate $e^*$ using $kappa_"plan"$, and re-solve. Freeze plan $Pi = (G, {q_e}, {"tier"_e})$.
  4. *Phase 2 (Execution, $kappa_"exec"$ only):* Execute every edge in the frozen plan $Pi$ exactly once using fresh Phase 2 posterior draws and independent subkeys, assemble $hat(Sigma)_Delta$, solve $L_Omega^+ B^top Omega hat(Delta)$, and return $hat(z)_"rel"^"GLS"$, $Cov(hat(z)_"rel"^"GLS") = L_Omega^+$, and cycle/bidirectional diagnostics.
]

#theorem(title: "Zero Adaptive-Bias Leakage of Two-Phase Holonomy Refinement")[
  Let $Pi = cal(A)(kappa_"plan")$ be any graph topology, conditional pseudo-prior family, and edge-tier assignment produced by Phase 1. Suppose each edge estimator in Phase 2 is unbiased (or asymptotically consistent as $N -> infinity$) for $Delta_e$ given any fixed valid plan $Pi$, and that $kappa_"exec"$ is statistically independent of $kappa_"plan"$. Then the Phase 2 Generalized GLS estimator $hat(z)_"rel"^((2))$ satisfies $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$ (and $EE[hat(z)_"rel"^((2)) | Pi] = P_(bold(1)^perp) z_"true"$ for fixed weights), with zero selective-inference bias from Phase 1 holonomy refinement.
]

#proof[
  Because $Pi$ is a measurable function of $kappa_"plan"$ alone and $kappa_"exec" perp kappa_"plan"$, conditioning on $Pi$ leaves the distribution of the Phase 2 draws and edge subkeys unchanged. By Theorem 1, every lifted edge pair in $Pi$ preserves exact normalizing-constant ratios $Delta_e = log(Z_j / Z_i)$ regardless of pseudo-prior fit. Hence, conditional on $Pi$, $hat(Delta)^((2)) ->^p B z_"true"$ and $hat(Sigma)_Delta^((2)) ->^p Sigma_Delta(Pi) succ 0$, yielding $L_(hat(Omega))^+ B^top hat(Omega) hat(Delta)^((2)) ->^p L_Omega^+ B^top Omega B z_"true" = P_(bold(1)^perp) z_"true"$.
]

== Incremental Online Model Attachment ($M -> M + 1$ Hot-Reload)

In iterative Bayesian workflows and automated model-discovery loops @box1976science @murphy2026model, candidate models arrive sequentially. Rebuilding the entire $O(M)$-edge perturbation graph from scratch whenever a new model $M_(M+1)$ is proposed wastes $O(M)$ redundant bridge evaluations. Given a cached $M$-model graph state storing the executed graph $G_M = (V_M, E_M)$, cached edge estimates ${hat(Delta)_e}_(e in E_M)$ together with their per-sample empirical influence functions $psi_(e, m, n)$, and node draws, incremental online attachment hot-reloads $M_(M+1)$ at $O(1)$ incremental cost:
1. *Bhattacharyya neighbor selection ($kappa_"plan"$).* Score $d_"edge"(i, M + 1)$ via @eq:edge-cost against all cached models $i in {1, dots, M}$ using pilot moments and select the $k in {2, 3}$ closest neighbors $u_1, dots, u_k$.
2. *2-edge-connectivity and cycle-basis extension.* Append the $k$ directed edges $e_r = (u_r -> M + 1)$ ($r = 1, dots, k$). For each $r in {2, dots, k}$, find a shortest path $P(u_1 -> u_r)$ in $G_M$ and append the fundamental diagnostic cycle $C_r = P(u_1 -> u_r) + e_r - e_1$. Since $G_M$ is 2-edge-connected and $deg_(G_(M+1))(M + 1) = k >= 2$, $G_(M+1)$ remains 2-edge-connected with $k - 1 >= 1$ new diagnostic cycles validating the attached model.
3. *Two-phase $O(1)$ execution and exact cross-covariance reconciliation.* Plan and route only the $k$ new edges using $kappa_"plan"$, execute only those $k$ new edges using $kappa_"exec"$, and append their estimates to the cached list. Because the cached draws of $u_1, dots, u_k$ are reused verbatim, their influence vectors $psi_(e_r, u_r, n)$ align sample-for-sample with all cached edges incident to $u_r$; solving the Generalized GLS cycle-closure Laplacian on the $(M + 1)$-node graph captures exact old-to-new off-diagonal covariance in $hat(Sigma)_Delta$ and updates all $binom(M + 1, 2)$ pairwise log-Bayes factors in milliseconds.

= Empirical Evaluation

== Experimental Setup

We evaluate our double-precision (`float64`) JAX implementation on a 16-model Bayesian hierarchical regression family ($M = 16$, $binom(16, 2) = 120$ pairwise log-Bayes factors) with exact analytical ground-truth log-evidences. Every model shares a 10-dimensional curved non-Gaussian latent block $u in RR^10$ (five coupled Rosenbrock pairs with $b = 6.0$ and exact normalizing constant $log Z_u = 0$) combined with $N_"obs" = 120$ regression observations. The 16 models vary across nested main effects ($x_1, dots, x_4$), pairwise interactions ($x_1 x_2, x_3 x_4$), non-nested quadratic basis terms ($x_1^2, x_2^2$), and prior specifications (tight $sigma_beta = 0.4$, default $1.5$, diffuse $3.5$, and a strongly shifted informative prior $beta tilde Normal(0.85, 0.12^2)$), with total parameter dimensions $d_m in [11, 17]$.

We sweep three posterior draw budgets $N in {256, 512, 1024}$ across 3 independent random seeds and compare five methods head-to-head at matched total log-density evaluation budgets:
1. *FEP Graph (Gen. GLS):* 2-edge-connected graph ($|E| = 25$ edges, $10$ fundamental cycles), 3-tier router, and Full-Covariance Generalized DiffNet GLS with empirical influence-function covariance $hat(Sigma)_Delta^(-1)$.
2. *FEP Graph (Diag. GLS):* Paired ablation using diagonal precision $W_E = diag(1 / hat(v)_e)$ on the exact same edge estimates.
3. *Spanning-Tree Graph:* Identical conditional Student-$t$ lifting and 3-tier router restricted to the Kruskal MST ($|E| = 15$ edges, $0$ cycles).
4. *Independent Bridge Sampling:* Per-model Meng-Wong bridge sampling against a fitted Gaussian proposal @gronau2020bridgesampling, matched to the FEP graph's total evaluation budget.
5. *Independent Tempered SMC:* Per-model annealed SMC from a centered Gaussian reference on $u$ and prior on $beta$ using 24 power-spaced inverse temperatures and 4 Metropolis-Hastings rejuvenation steps, matched to the FEP graph's total evaluation budget.

== Multi-Model Accuracy, Covariance Calibration, and Variance Cancellation

#figure(
  image("../results/figures/fig1_rmse_vs_budget.svg", width: 95%),
  caption: [Pairwise log-Bayes factor RMSE (log scale) versus total log-density evaluation budget across all 120 pairs of the 16-model family (mean $plus.minus$ SD over 3 seeds).],
) <fig:rmse>

#figure(
  image("../results/figures/fig2_posterior_tvd.svg", width: 95%),
  caption: [Posterior model probability Total Variation Distance (TVD, log scale) across draw budgets $N in {256, 512, 1024}$.],
) <fig:tvd>

#figure(
  include "../results/tables/tab1_benchmark.typ",
  caption: [Multi-model Bayesian evidence benchmark on the 16-model family (120 pairwise log-Bayes factors; mean $plus.minus$ SD over 3 seeds, including cycle-closure $chi^2 / "df"$ calibration).],
) <tab:bench>

@fig:rmse, @fig:tvd, and @tab:bench summarize the multi-model benchmark. At $N = 1024$ draws ($134,144$ total log-density evaluations), the Generalized GLS FEP graph achieves a pairwise log-BF RMSE of $0.0242 plus.minus 0.0075$ nats and a posterior model probability TVD of $0.0020$. At the exact same evaluation budget, Independent Bridge Sampling records an RMSE of $0.1552 plus.minus 0.0085$ (6.4x worse) and a TVD of $0.0219$ (11x worse; up to 58x worse at $N = 512$), because its Gaussian proposal struggles to cover the curved 10-dimensional Rosenbrock shared block on every model separately. Independent Tempered SMC records an RMSE of $72.97 plus.minus 25.85$ and a TVD of $0.4223$, as matching the FEP evaluation budget leaves fewer than 100 particles per model to anneal through a 10-dimensional banana 16 separate times.

Comparing the paired Generalized GLS and Diagonal-GLS solvers shows the impact of shared-node covariance: peak off-diagonal edge correlations between incident edges sharing posterior draws reach $|rho| approx 0.79$ to $0.84$ across all runs. Accounting for $hat(Sigma)_Delta^(-1)$ moves cycle-closure $chi^2 / "df"$ calibration closer to the theoretical target of $1.0$ across budgets ($1.11$ vs. $0.77$ at $N = 512$; $0.54$ vs. $0.42$ at $N = 1024$), reduces posterior TVD by 8% to 20% at $N = 256$ and $N = 512$ ($0.0048$ vs. $0.0052$ and $0.0012$ vs. $0.0015$), and lowers cross-seed RMSE standard deviation by 35% at $N = 256$. Comparing the 2-edge-connected FEP graph against the Spanning-Tree ablation confirms Theorem 2: adding 10 cycle chords reduces pairwise log-BF RMSE by 50% at $N = 256$ ($0.1303 -> 0.0652$) and 32% at $N = 1024$ ($0.0355 -> 0.0242$), while cutting posterior TVD by 2.1x to 14.8x across budgets.

== Bidirectional Tier C SMC: Variance Reduction and Discrepancy Alarms

To evaluate Bidirectional Tier C SMC directly under matched compute, we compare Unidirectional Tier C SMC (100% forward particles) against Bidirectional Tier C SMC (50/50 split between forward $i -> j$ and reverse $j -> i$ particles, exact same $50,176$ total log-density evaluations) across 6 independent seeds on two edges: a hard prior-shifted edge (`M15_wide_int` $->$ `M16_shifted_prior`, true $Delta = -52.59$ nats) and a clean well-overlapped edge (`M03_x1_x2` $->$ `M06_x12_int`, null calibration check).

#figure(
  image("../results/figures/fig4_bidirectional_tier_c.svg", width: 92%),
  caption: [Matched-budget (50,176 evaluations) absolute log-BF error of Unidirectional vs. Bidirectional (50/50 split) Tier C SMC on the hard prior-shifted edge `M15_wide_int -> M16_shifted_prior` across 6 seeds.],
) <fig:tierc>

#figure(
  include "../results/tables/tab3_tier_c_bidirectional.typ",
  caption: [Matched-budget head-to-head comparison of Unidirectional vs. Bidirectional (50/50) Tier C SMC bridges (6 seeds per regime).],
) <tab:tierc>

@fig:tierc and @tab:tierc show two advantages of the 50/50 bidirectional split at the same compute budget. First, on the hard prior-shifted edge, one-way annealing suffers severe directional lag (Unidirectional RMSE $6.37$ nats, MAE $6.25$ nats); pooling forward and reverse bridges cuts RMSE by 45% to $3.51$ nats (and MAE by 51% to $3.09$ nats). Second, the orthogonal forward-reverse discrepancy statistic $z_e^"bi"$ flags the annealing asymmetry with a median $z_e^"bi" = 8.52$ (100.0% alarm rate at $z_e^"bi" > 3.0$), while keeping a calibrated null median of $0.86$ and 0.0% false-alarm rate (0/6) on the clean overlapped edge.

== Silent Mode-Drop Detection and Blame Localization

To test self-auditing without ground truth, we construct a 2-edge-connected graph ($|E| = 29$ edges, $14$ fundamental cycles) at $N = 512$ and inject synthetic silent mode-drop bias $delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats onto a single randomly selected edge $e^*$ across 12 independent Phase 2 executions per magnitude (60 trials total), keeping the corrupted edge's reported variance $hat(v)_(e^*)$ artificially uninflated. We compare three localizers head-to-head on the exact same 60 trials: (1) *Diagonal-GLS LOEO*, (2) *Generalized GLS LOEO* ($t_e^"blame" = (|(Omega r)_e|) / sqrt((M_Omega)_(e e))$), and (3) *Gen. GLS + Bidirectional Audit*, which audits the top-3 LOEO suspects with orthogonal forward-reverse $z_e^"bi"$ whenever the cycle-closure alarm ($max_C h_C > 3.0$) fires.

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 95%),
  caption: [Top-1 silent mode-drop localization accuracy across 3 localizers on the 29-edge, 14-cycle perturbation graph (12 trials per bias level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Silent mode-drop stress test on the 29-edge, 14-cycle 2-edge-connected perturbation graph versus the 15-edge spanning tree (12 trials per bias level).],
) <tab:fault>

@fig:blame and @tab:fault show the gains from full-covariance GLS and bidirectional discrepancy alarms. On clean null runs ($delta = 0.0$), the median maximum cycle holonomy is $2.31$ and the alarm triggers 0.0% of the time (0/12 false positives). On every corrupted run ($delta >= 0.5$ nats), the 2-edge-connected graph achieves 100.0% alarm recall (48/48), whereas the spanning-tree ablation has 0.0% recall by construction. On corruptions of at least $1.0$ nat (36 trials), replacing Diagonal-GLS LOEO with Generalized Full-Covariance GLS LOEO lifts Top-1 localization from 72.2% to 80.6% (and from 58.3% to 83.3% at $4.0$ nats) with no additional evaluations. Adding the targeted bidirectional discrepancy audit $z_e^"bi"$ on alarmed trials breaks the remaining 3-cycle ties, reaching 100.0% Top-1 exact localization (36/36) on corruptions $>= 1.0$ nat and 97.9% Top-1 (47/48) across all corruptions including $0.5$ nats.

== Multimodal Conditional Pseudo-Priors on Bimodal Private Parameters

To test `ConditionalMixStudentT` (@eq:cond-mix-t) against unimodal `ConditionalPseudoPrior` (@eq:cond-student-t), we construct an analytically exact model pair extending `M03_x1_x2` ($d = 13$) with a 2-dimensional sign-unidentified private block $eta = (eta_1, eta_2)$ coupled linearly to $(b_(x_1), b_(x_2))$ whose conditional posterior is a symmetric 2-component Gaussian mixture ($sigma_eta = 0.28$, true $Delta = +2.35$ nats). We sweep mode half-separations $s in {1.2, 2.0, 3.0}$ (Euclidean mode-to-mode distances of $12.1 sigma, 20.2 sigma, 30.3 sigma$) across 8 seeds at $N = 512$, evaluating Tier B Meng-Wong BAR on identical draws.

#figure(
  image("../results/figures/fig5_bimodal_ablation.svg", width: 96%),
  caption: [Bimodal private-parameter edge ablation (8 seeds per regime, $N = 512$): BAR overlap $I_(i j)$ (left) and log-BF RMSE (right) for unimodal Student-$t$ vs. 2-component `ConditionalMixStudentT`.],
) <fig:bimodal>

#figure(
  include "../results/tables/tab4_bimodal_ablation.typ",
  caption: [Unimodal `ConditionalPseudoPrior` vs. $C = 2$ `ConditionalMixStudentT` on a bimodal private-parameter edge ($Delta_"true" = +2.35$ nats, $N = 512$, 8 seeds per separation).],
) <tab:bimodal>

@fig:bimodal and @tab:bimodal confirm that the unimodal Student-$t$ pseudo-prior degrades as mode separation grows, placing mass in the valley between modes: BAR overlap falls from $0.474$ at $12.1 sigma$ to $0.250$ at $30.3 sigma$, with RMSE between $0.071$ and $0.092$ nats. In contrast, the 2-component `ConditionalMixStudentT` tracks both conditional modes via deterministic EM, keeping BAR overlap above $0.91$ across all separations (1.95x to 3.66x higher overlap) and cutting log-BF RMSE by 3.25x to 4.53x ($0.0167$ to $0.0218$ nats) while preserving exact evidence invariance.

== Incremental Online Model Attachment ($M = 12 -> 16$ Hot-Reload)

To evaluate online model discovery, we build a cached 12-model graph (`M01_base` through `M12_x34_only`) at $N = 512$ and sequentially attach the remaining four models (`M13_tight_lin`, `M14_tight_int`, `M15_wide_int`, `M16_shifted_prior`) one by one across 3 seeds. We compare: (1) *Incremental Hot-Reload* (attaching each new model to its $k = 3$ nearest Bhattacharyya neighbors, adding 3 edges and 2 diagnostic cycles per step), (2) *Full Graph Rebuild* from scratch at each $M in {13, 14, 15, 16}$, and (3) *Independent Bridge Sampling* matched to the incremental per-model evaluation budget.

#figure(
  image("../results/figures/fig6_incremental_attachment.svg", width: 96%),
  caption: [Sequential online model attachment ($M = 12 -> 16$, $N = 512$, 3 seeds): cumulative log-density evaluations (left) and pairwise log-BF RMSE across all $binom(M, 2)$ pairs (right).],
) <fig:inc>

#figure(
  include "../results/tables/tab5_incremental_attachment.typ",
  caption: [Sequential $M = 12 -> 16$ incremental hot-reload ($k = 3$ neighbors) vs. full graph rebuild and matched-budget independent bridge sampling ($N = 512$, mean over 3 seeds).],
) <tab:inc>

@fig:inc and @tab:inc show the $O(1)$ scaling advantage of incremental hot-reload. Across the four sequential model additions ($M = 12 -> 16$), Incremental Hot-Reload uses $27,136$ cumulative log-density evaluations compared to $242,347$ for Full Graph Rebuild, an 8.93x reduction in evaluations (and $approx 7 times$ faster wall-clock time per step). Because each attached model contributes $k = 3$ edges and 2 new fundamental cycles while sharing exact influence-function cross-covariances with the cached graph, Incremental Hot-Reload achieves a final 16-model pairwise log-BF RMSE of $0.0189$ nats and posterior TVD of $0.0016$, outperforming Full Graph Rebuild ($0.0372$ nats, TVD $0.0037$) and beating matched-budget Independent Bridge Sampling ($0.2241$ nats, TVD $0.0548$) by 11.8x in RMSE and 33.7x in TVD.

== Real-Data Validation on `posteriordb` Against BlackJAX Adaptive SMC

To test the perturbation graph without analytical ground truth on real data, we build a 6-model non-conjugate regression family ($binom(6, 2) = 15$ pairwise log-Bayes factors) from the `posteriordb` `sblrc-blr` dataset ($N_"obs" = 100$, five correlated predictors $X_1, dots, X_5$). The six models combine three nested and non-nested predictor subsets (${1, 2, 3, 4}$, ${1, 2, 3, 5}$, and ${1, 2, 3}$) with two observation likelihoods: Gaussian and variance-matched Student-$t_(nu=4)$ (scale $sigma sqrt((nu - 2) / nu)$ so $sigma$ is the residual standard deviation in both likelihoods). Every model uses the `sblrc-blr` priors $beta_j tilde Normal(0, 10^2)$ and half-normal $sigma tilde Normal_+(0, 10^2)$, so no model in the family is conjugate.

Across 3 independent replicates, we compare our 2-edge-connected FEP graph ($|E| = 9$ edges, 4 fundamental cycles, using BlackJAX NUTS pilot and execution chains with $max hat(R) = 1.0014$ and zero divergences) against independent per-model BlackJAX Adaptive Tempered SMC @zhou2016toward with 512 particles, target ESS $0.75$, and a covariance-tuned random-walk Metropolis rejuvenation kernel (8 inner steps per temperature, averaging $29.7$ adaptive temperatures per model).

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Non-conjugate 6-model validation on `posteriordb` `sblrc-blr` (15 pairwise log-Bayes factors, 3 independent replicates): FEP Cycle-Closure Perturbation Graph (BlackJAX NUTS draws) vs. Independent BlackJAX Adaptive Tempered SMC.],
) <tab:sota>

@tab:sota summarizes the results. The mean pairwise log-Bayes factors from FEP Graph (Gen. GLS) agree with the 3-replicate BlackJAX Adaptive SMC reference mean to an RMSE of $0.3323$ nats, which sits inside one Monte Carlo standard error of the SMC 3-replicate mean ($0.6190 / sqrt(3) = 0.3574$ nats). Across replicates, FEP Graph (Gen. GLS) achieves an RMS pairwise log-BF standard deviation of $0.0457$ nats, 13.5x lower than Independent BlackJAX Adaptive SMC ($0.6190$ nats), while using 11.3x fewer total log-density evaluations ($80,303$ including $37,295$ NUTS gradient evaluations and $43,008$ bridge evaluations, versus $911,360$ for SMC). Accounting for shared-node off-diagonal covariance (peak $|rho| = 0.41$) brings cycle-closure calibration to $chi^2 / "df" = 1.05$ with mean maximum holonomy $h_C = 1.38$ (zero false alarms), whereas Diagonal-GLS under-disperses to $chi^2 / "df" = 0.50$. In raw CPU wall-clock time, vectorized BlackJAX SMC is faster per replicate ($3.95$ s mean, $0.64$ s post-JIT) than running NUTS plus the graph ($7.87$ s total, of which the FEP graph takes $2.52$ s mean and $1.04$ s post-JIT), because SMC avoids per-chain leapfrog tree building. When posterior NUTS draws are already computed for parameter inference, the FEP graph adds $43,008$ evaluations ($1.04$ s post-JIT) to deliver 13.5x tighter pairwise log-Bayes factors with calibrated cycle-closure checks.

= Discussion and Limitations

Three practical boundaries remain. First, `ConditionalMixStudentT` ($C = 2$) handles bimodal private parameter blocks, but heavily multimodal posteriors with unknown component count $C > 2$ require adaptive component selection (such as BIC on Phase 1 pilot draws) or escalation to Bidirectional Tier C SMC.

Second, estimating the full $|E| times |E|$ empirical influence-function covariance $hat(Sigma)_Delta$ from small posterior draw budgets ($N <= 256$) introduces finite-sample conditioning noise. Correlation-preserving ridge shrinkage ($alpha = 0.08$) stabilizes $hat(Sigma)_Delta^(-1)$, and adaptive Ledoit-Wolf shrinkage selection is a natural next step for larger graphs ($M >= 50$).

Third, incremental online attachment caches per-node draws and edge influence functions in memory ($O(|E| N)$ floats). This is negligible for $M <= 200$, but long-running discovery loops will need periodic graph pruning or sparsification. On fully disconnected model families with zero shared parameters ($d_S = 0$), pairwise variance cancellation disappears, though the 2-edge-connected graph keeps its self-auditing cycle-closure and bidirectional discrepancy guarantees.

= Conclusion

FEP-style cycle-closure perturbation graphs add two properties to multi-model Bayesian inference that independent marginal-likelihood estimators lack: variance cancellation across shared non-Gaussian parameter blocks and self-auditing cycle-closure diagnostics that detect and localize silent mode drops without ground truth. Sheaf Model Selection combines exact unimodal and multimodal (`ConditionalMixStudentT`) conditional Student-$t$ dimension-lifting bridges, Bhattacharyya-guided 2-edge-connected topologies with $O(1)$ incremental online attachment, Generalized DiffNet GLS with empirical influence-function covariance $hat(Sigma)_Delta^(-1)$, generalized Sherman-Morrison LOEO blame scoring, matched-budget Bidirectional Tier C SMC discrepancy alarms, and a two-phase random-key split. Across our benchmarks, this design delivers Cramér-Rao efficient, online-extensible, and self-auditing multi-model Bayes factor estimation.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
