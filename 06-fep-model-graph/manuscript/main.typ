#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference",
  subtitle: "Dimension-Lifted Edge Bridges, Generalized Influence-Function GLS, and Bidirectional Holonomy Diagnostics",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Comparing a family of $M$ competing Bayesian models requires accurate pairwise log-Bayes factors and diagnostics that flag broken bridges. Estimating each marginal likelihood independently pays the variance of shared non-Gaussian parameter blocks $M$ separate times and provides no cross-model consistency check. We adapt relative Free Energy Perturbation (FEP) cycle-closure graphs from computational chemistry to trans-dimensional Bayesian model selection. Along each edge of a sparse 2-edge-connected perturbation graph, we lift endpoints onto a common product space using frozen conditional Multivariate Student-$t$ (or mixture Student-$t$) pseudo-priors, preserving exact normalizing-constant ratios by Tonelli's theorem. We derive a Generalized DiffNet GLS Laplacian solver using per-sample empirical influence functions to capture shared-node edge covariance, establish Cramér-Rao efficiency for the oracle covariance (and asymptotically for consistent plug-in estimators) while characterizing the implemented ridge-regularized solver as a finite-sample approximation, derive exact profile-GLS leave-one-edge-out (LOEO) blame scores, add a matched-budget bidirectional Tier C SMC bridge with a forward-reverse discrepancy score, and enforce a two-phase random-key split to prevent adaptive-bias leakage. On a 16-model analytical benchmark with a decoupled 10-dimensional Rosenbrock block and supplied endpoint draws, the perturbation graph reduces pairwise log-BF RMSE by 6.4x and posterior TVD by 11x to 58x relative to Gaussian-proposal independent bridge sampling at matched bridge evaluations; we also evaluate bidirectional Tier C SMC on a hard prior-shifted edge (45% RMSE reduction), a controlled single-edge injected-bias localization stress test, bimodal private-parameter edges, incremental model attachment, and a 6-model non-conjugate `posteriordb` comparison against BlackJAX Adaptive SMC.
  ],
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

Standard Bayesian workflows estimate each $log Z_m$ independently using bridge sampling against a Gaussian proposal @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered Sequential Monte Carlo (SMC) @zhou2016toward. Independent estimation has two structural weaknesses. First, when competing models share high-dimensional non-Gaussian nuisance structure (such as hierarchical random effects or curved latent geometries), independent estimators pay the normalizing-constant variance of that shared block $M$ separate times. Second, independent runs offer no cross-model consistency check: if a bridge or sampler suffers severe proposal mismatch on one edge or model, the resulting bias in $log Zhat_m$ goes undetected.

Computational chemistry solved an analogous multi-state evidence problem using relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar. In ligand-binding FEP, molecules form vertices of a sparse perturbation graph, alchemical bridges estimate pairwise free-energy differences $Delta Delta G_(i j)$, and closed cycles enforce thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). Chemistry FEP operates on fixed-dimensional molecular Hamiltonians in a shared coordinate space. Lifting this architecture to general Bayesian model selection requires solving five problems:

1. *Varying-dimension and non-nested parameter spaces.* Distinct probabilistic programs have different parameter sets and dimensions ($d_i != d_j$). Any pairwise bridge must reconcile heterogeneous vertex parameter spaces without hand-crafted Reversible Jump bijections @green1995reversible.
2. *Adaptive local difficulty across edges.* Some model pairs differ by a mild prior change where one-way importance sampling suffices, whereas others introduce correlated covariates or shifted priors that require Meng-Wong bridge sampling or model-tempering SMC.
3. *Shared-node off-diagonal edge covariance.* Recycling endpoint posterior draws from model $M_i$ across all edges incident to vertex $i$ induces strong off-diagonal covariance $Cov(hat(Delta)_(i j), hat(Delta)_(i k)) != 0$ (reaching $|rho| approx 0.79$ to $0.83$ in our benchmark). Standard diagonal-precision Laplacian reconciliation $W_E = diag(1 / hat(v)_e)$ ignores this correlation, losing asymptotic efficiency and miscalibrating cycle-closure $chi^2$ statistics.
4. *Fault localization under cycle symmetry.* When a single edge is corrupted, every cycle containing that edge displays non-zero cycle closure error. Even exact leave-one-edge-out (LOEO) residuals can tie when the corrupted edge sits inside a 3-cycle with a closely matched variance neighbor.
5. *Post-selection bias from adaptive refinement.* Inspecting cycle residuals and selectively re-running discrepant edges during final estimation conditions the output on observed Monte Carlo noise @taylor2015statistical.

We address all five problems with FEP-style cycle-closure perturbation graphs. Given $M$ candidate models and pilot draws, we partition each edge's parameters into shared and private blocks and lift both endpoints onto a common product space using frozen conditional Multivariate Student-$t$ pseudo-priors (or, for bimodal private blocks, a normalized $C$-component conditional Mixture of Multivariate Student-$t$s, `ConditionalMixStudentT`). Tonelli's theorem guarantees exact marginal likelihood ratios for arbitrary pseudo-prior error. We build a sparse 2-edge-connected perturbation graph ($|E| in [1.5 M, 2 M]$) using shared-coordinate Bhattacharyya distances and support incremental online model attachment ($M -> M + 1$ hot-reload), which adds only $O(1)$ new edges ($k in {2, 3}$) and $k - 1 >= 1$ new diagnostic cycles per model before a dense $O(M^3)$ global Laplacian solve.

Each edge routes across a 3-tier estimator hierarchy whose hardest tier runs bidirectional (50/50 split) forward ($i -> j$) and reverse ($j -> i$) replicated SMC bridges with a forward-reverse discrepancy score $z_e^"bi"$. Across all edges, we compute per-sample empirical influence functions $psi_(e, m, n)$ to form a regularized full edge covariance matrix $hat(Sigma)_Delta$, solve the Generalized DiffNet GLS normal equations $(B^top hat(Sigma)_Delta^(-1) B)^+ B^top hat(Sigma)_Delta^(-1) hat(Delta)$, derive the exact profile-GLS LOEO blame score $t_e^"blame" = (|(Omega r)_e|) / sqrt((M_Omega)_(e e))$, and enforce a strict two-phase planning-execution random-key split ($kappa_"plan" perp kappa_"exec"$) to prevent adaptive-bias leakage on static graphs.

We evaluate the method across six experiments: (1) a 16-model analytical benchmark with a decoupled 10-dimensional Rosenbrock block and supplied endpoint draws, where the perturbation graph cuts pairwise log-BF RMSE by 6.4x at $N = 1024$ and posterior TVD by 11x to 58x relative to Gaussian-proposal independent bridge sampling, while we report all cells of Generalized vs. Diagonal GLS candidly; (2) a matched-budget Tier C SMC study on a hard prior-shifted edge where the 50/50 bidirectional split cuts RMSE by 45%; (3) a controlled single-edge injected-bias stress test comparing Diagonal-GLS LOEO, Generalized GLS LOEO, and a directional audit; (4) a bimodal private-parameter ablation testing `ConditionalMixStudentT`; (5) an incremental attachment benchmark ($M = 12 -> 16$); and (6) a 6-model non-conjugate `posteriordb` comparison against BlackJAX Adaptive SMC.

= Related Work and Novelty Boundaries

== Marginal Likelihood and Pairwise Model Bridges

Meng and Wong @meng1996simulating introduced asymptotically optimal bridge sampling for estimating normalizing-constant ratios, and Gelman and Meng @gelman1998simulating unified importance, bridge, and path sampling along continuous families of intermediate densities. Gronau, Singmann, and Wagenmakers @gronau2020bridgesampling popularized single-model bridge sampling against fitted Gaussian and warped proposals (`bridgesampling`). For multi-model inference across differing dimensions, Green @green1995reversible introduced Reversible Jump MCMC (RJMCMC), and Karagiannis and Andrieu @karagiannis2013annealed improved acceptance rates with annealed importance sampling bridges (`aisRJ`). Carlin and Chib @carlin1995bayesian avoided Jacobian derivations by embedding all $M$ models in a global product space with pseudo-priors, Godsill @godsill2001relationship unified RJMCMC and product-space sampling in composite parameter spaces, and Barker and Link @barker2013bayesian showed that conditional pseudo-priors let single-model MCMC draws be recycled into trans-dimensional moves.

Sequential Monte Carlo methods estimate marginal likelihoods by annealing from prior to posterior @zhou2016toward or by tempering directly from an approximating model to a target model @mlikota2022sequential. Single-model diagnostics such as Pareto-smoothed importance sampling (PSIS-LOO) @vehtari2017practical and power-scaling sensitivity @kallioinen2024detecting assess predictive fit and prior influence, but neither computes global Bayes factors across a model family nor checks multi-model cycle consistency.

Our method builds on Godsill's composite space @godsill2001relationship and Barker-Link pseudo-priors @barker2013bayesian, lifting models locally along graph edges instead of globally in $product_(m=1)^M Theta_m$. Local lifting keeps edge dimension small while enabling global synchronization across all $M$ models.

== Chemistry FEP Networks, MBAR, and Graph Cycle Closure

In computational chemistry, Bennett @bennett1976efficient introduced the Bennett Acceptance Ratio (BAR), and Shirts and Chodera @shirts2008statistically generalized it to MBAR across multiple equilibrium states, with overlap diagnostics standardized in @klimovich2015guidelines and ensemble biasing in @pitera2012use. Wang et al. @wang2013modeling @wang2015accurate deployed automated relative binding free-energy (RBFE) perturbation graphs with cycle-closure reconciliation, Xu @xu2019optimal introduced DiffNet for A- and D-optimal variance allocation across pairwise difference networks @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal demonstrated that weighted least squares over cyclic graphs outperforms spanning trees, and Ding and Drohan @ding2024bayesmbar @ding2024cbayesmbar formulated Bayesian MBAR (`CBayesMBAR`) that couples free-energy calculations jointly through cycles. Algebraically, cycle-closure reconciliation is an instance of combinatorial Hodge decomposition @jiang2011statistical and weighted graph Laplacian electrical networks @spielman2011graph.

*Boundary with chemistry FEP, DiffNet, and CBayesMBAR.* We credit @bennett1976efficient @shirts2008statistically @wang2015accurate @xu2019optimal @ding2024cbayesmbar for pairwise bridge networks, MBAR covariance, and cycle-closure reconciliation. Hybrid alchemical topologies already embed differing active atoms into shared molecular coordinates, and MBAR / `CBayesMBAR` already capture cross-state covariance when samples are shared on a common space. Our boundary is threefold: (i) local pairwise conditional Student-$t$ dimension-lifting avoids building a single global product space $product_(m=1)^M Theta_m$ across heterogeneous probabilistic programs; (ii) our two-stage procedure compresses each edge to a scalar estimate and estimates shared-node off-diagonal covariance from aligned per-sample influence vectors (noting that both MBAR and our influence-function covariance assume independent endpoint draws unless adjusted for MCMC autocorrelation); and (iii) profile-GLS LOEO blame localization @cook1977detection @belsley1980regression, bidirectional Tier C SMC discrepancy scores, and two-phase selective-inference protection @taylor2015statistical provide diagnostic checks for trans-dimensional edge bridges. Our Bhattacharyya distance heuristic builds a sparse 2-edge-connected topology rather than optimizing DiffNet's A- or D-optimal variance allocation criterion.

= Mathematical Formulation and Theoretical Guarantees

Let ${M_1, dots, M_M}$ be a family of candidate Bayesian models with unnormalized log-densities $ell_m(theta_m) = log ptilde_m(theta_m)$ on unconstrained parameter spaces $Theta_m tilde.equiv RR^(d_m)$ equipped with Lebesgue measure (any bijective parameter constraints are folded into $ptilde_m$ via their log-Jacobian determinants), and marginal likelihoods $Z_m = integral_(Theta_m) exp(ell_m(theta_m)) dif theta_m$.

== Conditional Student-$t$ Dimension-Lifting Edge Bridges

Consider any directed edge $e = (i -> j)$ between models $M_i$ and $M_j$ with named parameter tuples. Partition the union of parameter names into three disjoint blocks: shared parameters $theta_S in RR^(d_S)$ present in both models, $M_i$-private parameters $theta_(i without j) in RR^(d_(i without j))$, and $M_j$-private parameters $theta_(j without i) in RR^(d_(j without i))$. Define the lifted edge space $Theta_(i j) = RR^(d_S) times RR^(d_(i without j)) times RR^(d_(j without i))$ under product Lebesgue measure.

Attach frozen, strictly normalized conditional densities $q_(j without i)(theta_(j without i) | theta_S)$ and $q_(i without j)(theta_(i without j) | theta_S)$ to define the lifted unnormalized densities on $Theta_(i j)$:
$
  tilde(P)_i^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_i(theta_S, theta_(i without j)) dot q_(j without i)(theta_(j without i) | theta_S), \
  tilde(P)_j^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_j(theta_S, theta_(j without i)) dot q_(i without j)(theta_(i without j) | theta_S).
$ <eq:lifted-pair>

#theorem(title: "Exact Evidence Invariance of Conditional Dimension-Lifting Bridges")[
  Suppose $q_(j without i)(dot | theta_S)$ and $q_(i without j)(dot | theta_S)$ are measurable proper probability densities for every $theta_S in RR^(d_S)$, meaning $integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) = 1$ and $integral_(RR^(d_(i without j))) q_(i without j)(theta_(i without j) | theta_S) dif theta_(i without j) = 1$, and that $0 < Z_i, Z_j < infinity$. Then the lifted normalizing constants equal the original marginal likelihoods identically:
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j) = Z_i, quad
    integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j.
  $
  Consequently, the lifted log-evidence ratio $log((integral tilde(P)_j^((i j))) / (integral tilde(P)_i^((i j)))) = log(Z_j / Z_i) = Delta_(i j)$ is invariant to any approximation error in $q_(j without i)$ and $q_(i without j)$.
]

#proof[
  Since $ptilde_i(theta_S, theta_(i without j)) >= 0$ and $q_(j without i)(theta_(j without i) | theta_S) >= 0$ are measurable non-negative functions on the product space $Theta_i times RR^(d_(j without i))$, Tonelli's theorem permits iterated integration:
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j)
    = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) ( integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) ) dif theta_S dif theta_(i without j)
    = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) dif theta_S dif theta_(i without j)
    = Z_i.
  $
  The identical calculation integrating out $theta_(i without j)$ yields $integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j$. Taking the log-ratio gives $Delta_(i j)$ independently of $q_(j without i)$ and $q_(i without j)$.
]

Although any proper conditional density preserves exactness of the target integral, finite-variance Monte Carlo estimation requires overlap between the lifted endpoints (and finite second moments of importance weights for Direct IS). Bridge variance is minimized when $q_(j without i)(theta_(j without i) | theta_S)$ approximates the true conditional posterior $p_j(theta_(j without i) | theta_S, y)$ while maintaining heavier tails to prevent weight explosions. From $n$ Phase 1 pilot posterior draws ${(theta_(S, t), theta_(P, t))}_(t=1)^n$ of model $M_j$, we fit a ridge-regularized conditional Multivariate Student-$t_nu$ distribution ($nu = 5$) using the empirical residual covariance:
$
  mu_(P | S)(theta_S) &= hat(mu)_P + hat(A)(theta_S - hat(mu)_S), quad
  hat(A) = hat(Sigma)_(P S)(hat(Sigma)_(S S) + lambda I)^(-1), \
  hat(S)_"resid" &= 1 / (n - 1) sum_(t=1)^n r_t r_t^top = hat(Sigma)_(P P) - hat(A) hat(Sigma)_(S P) - lambda hat(A) hat(A)^top, \
  hat(Sigma)_(P | S) &= (nu - 2) / nu c_"inf"^2 hat(S)_"resid" + epsilon I,
$ <eq:cond-student-t>
where $r_t = (theta_(P, t) - hat(mu)_P) - hat(A)(theta_(S, t) - hat(mu)_S)$, with ridge $lambda = 10^(-3)$, scale inflation $c_"inf" = 1.15$, and jitter $epsilon = 10^(-4)$. Sampling from the lifted endpoint $P_i^((i j))$ requires no additional MCMC: we take existing posterior draws $(theta_S, theta_(i without j)) tilde p_i$ and append $theta_(j without i) tilde q_(j without i)(dot | theta_S)$ in closed form. Whenever both models share an identical multiplicative density factor on $theta_S$, that factor cancels identically in the pointwise log-density ratio $log tilde(P)_j^((i j)) - log tilde(P)_i^((i j))$; when shared parameters enter differing likelihood or prior factors, those terms remain in the ratio but still benefit from partial cancellation when the posteriors overlap.

*Multimodal Conditional Pseudo-Priors (`ConditionalMixStudentT`).* When a private parameter block $theta_P | theta_S$ is multimodal (for example, a sign-unidentified factor loading or symmetric interaction), a unimodal conditional Student-$t$ centers its mass in the low-density valley between modes, reducing bridge overlap. We generalize @eq:cond-student-t to a strictly normalized $C$-component ($C = 2$) conditional Mixture of Multivariate Student-$t_nu$ densities:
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
identically for every $theta_S in RR^(d_S)$, so `ConditionalMixStudentT` preserves exact marginal likelihood ratios. Note that mixture weights $pi_c$ are constant rather than $theta_S$-dependent $pi_c(theta_S)$; this works well for symmetric sign-unidentified modes but loses efficiency if mode membership depends strongly on $theta_S$.

== Sparse 2-Edge-Connected Topology and Bidirectional 3-Tier Router

Evaluating all $binom(M, 2)$ edges costs $O(M^2)$, whereas a minimum spanning tree ($M - 1$ edges) contains zero cycles and cannot detect edge discrepancies. Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score every candidate pair $(i, j)$ using pilot moments $(hat(mu)_m, hat(Sigma)_m)$ on shared coordinates $theta_S$ plus a dimension-lift penalty:
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)),
$ <eq:edge-cost>
with $gamma = 0.35$ (and $D_B = 5.0$ when $d_S = 0$ for completely non-nested pairs). We construct the Kruskal minimum spanning tree $T$ ($M - 1$ edges) and greedily add low-cost non-tree chords $(u, v) in.not T$ that cover uncovered tree edges until every edge in $T$ participates in at least one cycle, guaranteeing 2-edge-connectivity. A small budget of additional low-cost chords (total $|E| in [1.5 M, 2 M]$) places edges inside overlapping cycles to strengthen fault localization. Each non-tree chord $e_"ch" = (u, v)$ defines a unique fundamental cycle $C$ through $T$ with signed indicator vector $c_C in {-1, 0, +1}^(|E|)$.

Along each directed edge $e = (i -> j)$, a 3-tier router selects the cheapest accurate estimator during Phase 1:
- *Tier A (Direct IS / PSIS).* Used when $d_(j without i) = 0$, pilot $ESS / N >= 0.25$, and PSIS Pareto shape $khat < 0.5$ @vehtari2017practical. Evaluates $hat(Delta)_e = logsumexp_n (ell_j^((i j))(theta_n) - ell_i^((i j))(theta_n)) - log N$ with self-normalized weights $tilde(w)_(e, n)$ and empirical influence function $psi_(e, i, n) = N_i tilde(w)_(e, n) - 1$.
- *Tier B (Meng-Wong BAR Bridge).* Default for lifted edges or whenever Tier A fails its overlap or $khat$ check. Solves the log-space Meng-Wong fixed point @meng1996simulating @bennett1976efficient (35 iterations) and records the asymptotic BAR variance, overlap factor $I_(i j) := 1/2 (bar(f)_1 + bar(f)_2) in [0, 1]$ (where $bar(f)_1, bar(f)_2$ are the sample means of the bridge weights defined in @eq:bar-if), and plug-in per-sample influence functions $psi_(e, i, n), psi_(e, j, n)$.
- *Tier C (Bidirectional Replicated Model-Tempering SMC).* Triggered when $I_(i j) < 0.05$ or by Phase 1 cycle-closure escalation. We split the particle budget 50/50 between forward ($i -> j$) and reverse ($j -> i$) replicated geometric SMC bridges ($R = 4$ replicates per direction, matching total log-density evaluations identically). Each direction pools its $R$ replicate log-estimates via log-mean-exp to form $hat(Delta)_(i -> j)$ (estimating $+Delta_(i j)$) and $hat(Delta)_(j -> i)$ (estimating $-Delta_(i j)$), and estimates directional variance $hat(v)_(i -> j), hat(v)_(j -> i)$ from the sample variance of replicate log-estimates divided by $R$. We pool both directions via inverse-variance weighting and emit a per-edge forward-reverse discrepancy score:
$
  hat(Delta)_e = (w_"fwd" hat(Delta)_(i -> j) - w_"rev" hat(Delta)_(j -> i)) / (w_"fwd" + w_"rev"), quad
  hat(v)_e = 1 / (w_"fwd" + w_"rev"), quad
  z_e^"bi" = (|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)|) / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)),
$ <eq:bi-smc>
where $w_"fwd" = 1 / hat(v)_(i -> j)$ and $w_"rev" = 1 / hat(v)_(j -> i)$.

*Null-law scope for $z_e^"bi"$.* Under an idealized model where $hat(Delta)_(i -> j)$ and $hat(Delta)_(j -> i)$ are independent Gaussian estimators for a prespecified edge with *known* variances $v_(i -> j), v_(j -> i)$ and fixed weights $w_"fwd" = 1 / v_(i -> j), w_"rev" = 1 / v_(j -> i)$,
$
  Cov(hat(Delta)_e, hat(Delta)_(i -> j) + hat(Delta)_(j -> i))
  = (w_"fwd" v_(i -> j) - w_"rev" v_(j -> i)) / (w_"fwd" + w_"rev") = 0,
$
so $hat(Delta)_e$ and $z_e^"bi"$ are independent and $z_e^"bi" tilde |Normal(0, 1)|$. In finite-sample execution, however, three departures arise: (i) $hat(v)_(i -> j)$ and $hat(v)_(j -> i)$ are random variance estimates with only $R - 1 = 3$ degrees of freedom each, giving $z_e^"bi"$ heavier Student-$t$ tails (approximated by a Welch-Satterthwaite $|t_nu|$ with $nu in [3, 6]$ rather than $|Normal(0, 1)|$); (ii) log-mean-exp pooling differs slightly from the arithmetic mean of replicate logs; and (iii) random weights and shared endpoint draws break exact finite-sample orthogonality. Accordingly, we treat $z_e^"bi"$ as an approximate Student-$t$ discrepancy diagnostic rather than an exact Gaussian test statistic.

== Generalized DiffNet GLS with Empirical Influence-Function Covariance

When posterior draws from vertex $m$ are reused across all edges incident to $m$, incident edge estimates are statistically correlated. For each Tier A or Tier B edge $e = (i -> j)$, under i.i.d. endpoint draws of sizes $N_i, N_j$, the estimator admits the first-order asymptotically linear expansion
$
  hat(Delta)_e - Delta_e = 1 / N_i sum_(n=1)^(N_i) psi_(e, i, n) + 1 / N_j sum_(n=1)^(N_j) psi_(e, j, n) + o_p(N^(-1/2)).
$ <eq:if-expansion>
For Tier A Direct IS, the delta method gives $psi_(e, i, n) = N_i tilde(w)_(e, n) - 1$ and $psi_(e, j, n) equiv 0$, whose sample variance $N_i^(-2) sum_n psi_(e, i, n)^2 = 1 / ESS_e - 1 / N_i$ matches the importance-sampling variance identically. For Tier B Meng-Wong BAR solving $g(r) = N_i^(-1) sum_n f_1(l_(1, n); r) - N_j^(-1) sum_n f_2(l_(2, n); r) = 0$ with $s_1 = N_i / (N_i + N_j)$, $s_2 = N_j / (N_i + N_j)$, $f_1(l; r) = (s_1 e^(r - l) + s_2)^(-1)$, and $f_2(l; r) = (s_1 + s_2 e^(l - r))^(-1)$, differentiating at the population root $r = Delta_e$ yields $-g'(Delta_e) = EE_1[f_1(1 - s_2 f_1)] + EE_2[f_2(1 - s_1 f_2)] = EE_1[f_1] = mu_f$. Substituting the sample means $bar(f)_1, bar(f)_2$ at the 35-iteration fixed point $hat(r)$ gives the plug-in M-estimation influence functions:
$
  psi_(e, i, n) = +(f_1(l_(1, n); hat(r)) - bar(f)_1) / bar(f)_1, quad
  psi_(e, j, n) = -(f_2(l_(2, n); hat(r)) - bar(f)_2) / bar(f)_2.
$ <eq:bar-if>

Because draws from distinct models $m != m'$ are independent, stacking the centered influence vectors incident to each vertex $m$ into $Psi_m in RR^(|E| times N_m)$ yields the lag-zero empirical edge covariance matrix:
$
  hat(Sigma)_(Delta, "IF") = sum_(m=1)^M 1 / (N_m (N_m - 1)) Psi_m Psi_m^top + diag(v_"extra"), \
  hat(Sigma)_Delta = (1 - alpha) hat(Sigma)_(Delta, "IF") + alpha diag(hat(Sigma)_(Delta, "IF")) + epsilon I,
$ <eq:edge-cov>
where $v_"extra"$ contributes replicate variance on Tier C SMC edges and correlation-preserving ridge shrinkage ($alpha = 0.08$, $epsilon = 10^(-8)$) guarantees strict positive definiteness ($hat(Sigma)_Delta succ 0$) for inversion $hat(Omega) = hat(Sigma)_Delta^(-1)$.

*i.i.d. vs. MCMC draw regime.* The lag-zero Gram matrix in @eq:edge-cov is consistent under i.i.d. endpoint draws. When endpoint draws come from autocorrelated MCMC or NUTS chains, the asymptotic covariance is the long-run covariance $sum_(m=1)^M N_m^(-1) (Gamma_m(0) + sum_(ell != 0) Gamma_m(ell))$, which requires a Newey-West (HAC), batch-means, or effective-sample-size (ESS) autocorrelation adjustment within each chain. Likewise, Tier C SMC reuses endpoint samples but enters @eq:edge-cov only through the diagonal term $diag(v_"extra")$, ignoring any endpoint-induced cross-edge covariance on Tier C edges. Our implementation uses the lag-zero regularized estimator @eq:edge-cov without autocorrelation inflation; we characterize the resulting finite-sample approximation explicitly after Theorem 2.

Let $B in RR^(|E| times M)$ be the directed edge-vertex incidence matrix with $B_(e, j) = +1$ and $B_(e, i) = -1$ for $e = (i -> j)$. Form the *Generalized Graph Laplacian* $L_Omega = B^top Omega B$ and its spectral Moore-Penrose pseudoinverse $L_Omega^+$ (discarding the zero eigenvalue of $op("span")(bold(1))$ using a relative cutoff $tau_"eig" = max(10^(-10), 10^(-9) lambda_max(L_Omega))$ for numerical stability). Note that our implementation pins $hat(z)_0 = 0$ for point estimates while returning the centered-gauge covariance $L_Omega^+$; pairwise contrast variances $(e_j - e_i)^top L_Omega^+ (e_j - e_i)$ are invariant to this gauge choice, whereas individual pinned node variances require transforming $L_Omega^+$ to the pinned gauge.

#theorem(title: "Generalized DiffNet GLS Optimality and Asymptotic Cramér-Rao Efficiency")[
  Let $G = (V, E)$ be a fixed connected perturbation graph and suppose $hat(Delta) = B z_"true" + eta$ with $EE[eta] = 0$ and known positive-definite oracle covariance $Cov(eta) = Sigma_Delta succ 0$. Let $Omega = Sigma_Delta^(-1)$ and $L_Omega = B^top Omega B$. Then:
  1. The oracle Generalized DiffNet GLS estimator $hat(z)_"rel"^"GLS" = L_Omega^+ B^top Omega hat(Delta)$ is the unique minimum-variance linear unbiased estimator (BLUE) of every contrast $a^top z_"true"$ ($a^top bold(1) = 0$), attaining the Cramér-Rao lower bound $Cov(a^top hat(z)_"rel"^"GLS") = a^top (B^top Sigma_Delta^(-1) B)^+ a$ under the Gaussian edge model $hat(Delta) tilde.op Normal(B z_"true", Sigma_Delta)$.
  2. For any diagonal precision matrix $W_E = diag(1 / v_e)$, the Diagonal-GLS estimator $hat(z)_"rel"^"diag" = L_(W_E)^+ B^top W_E hat(Delta)$ satisfies $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$ in the Loewner order on $bold(1)^perp$, with strict inequality for at least one contrast whenever $op("im")(Sigma_Delta W_E B)$ is not contained in $op("im")(B)$.
  3. Suppose all edges use Tier A or Tier B estimators (or Tier C with $R -> infinity$ independent endpoints), $N_m / N -> rho_m in (0, 1)$ as $N -> infinity$, and $sqrt(N)(hat(Delta) - B z_"true") ->^d Normal(0, V_Delta)$ with $V_Delta succ 0$. For any consistent plug-in covariance estimator satisfying $N hat(Sigma)_Delta ->^p V_Delta$ (such as @eq:edge-cov with vanishing shrinkage $alpha_N -> 0$ and jitter $epsilon_N = o(1 / N)$ under i.i.d. draws, or a consistent Newey-West / ESS-adjusted long-run influence-function covariance under Markov chain draws), the feasible Generalized GLS estimator achieves the same asymptotic Cramér-Rao covariance $(B^top V_Delta^(-1) B)^+$ as oracle GLS.
]

#proof[
  For any linear unbiased contrast estimator $c^top hat(Delta)$ of $a^top z_"true"$ ($a^top bold(1) = 0$), unbiasedness requires $B^top c = a$. Minimizing $Var(c^top hat(Delta)) = c^top Sigma_Delta c$ subject to $B^top c = a$ via Lagrange multipliers yields $Sigma_Delta c = B lambda$, hence $c = Omega B lambda$ and $B^top Omega B lambda = L_Omega lambda = a$. Since $G$ is connected and $Omega succ 0$, $op("ker")(L_Omega) = op("span")(bold(1))$ and $a perp bold(1)$, giving the unique orthogonal solution $lambda = L_Omega^+ a$ and $c_* = Omega B L_Omega^+ a$. Its variance is $c_*^top Sigma_Delta c_* = a^top L_Omega^+ B^top Omega Sigma_Delta Omega B L_Omega^+ a = a^top L_Omega^+ a$. Under $hat(Delta) tilde Normal(B z_"true", Sigma_Delta)$, the Fisher information for $z_"true"$ on $bold(1)^perp$ is $cal(I)(z) = B^top Sigma_Delta^(-1) B = L_Omega$, so $L_Omega^+$ is the exact Cramér-Rao lower bound.

  For Part 2, let $c_"diag" = W_E B L_(W_E)^+ a$; since $B^top c_"diag" = a$, Gauss-Markov optimality implies $c_*^top Sigma_Delta c_* <= c_"diag"^top Sigma_Delta c_"diag"$ for every $a perp bold(1)$, with equality for all $a$ iff $c_"diag" = c_*$, i.e., iff $Sigma_Delta W_E B L_(W_E)^+ = B L_Omega^+$, which holds iff $op("im")(Sigma_Delta W_E B) subset.eq op("im")(B)$. (On a single-cycle graph, the cycle space has dimension one, so the covariance improvement can have rank one.)

  For Part 3, let $hat(V)_Delta = N hat(Sigma)_Delta$. By hypothesis $hat(V)_Delta ->^p V_Delta succ 0$; since $hat(Omega) = N hat(V)_Delta^(-1)$, the scale factor $N$ cancels in $L_(hat(Omega))^+ B^top hat(Omega) = (B^top hat(V)_Delta^(-1) B)^+ B^top hat(V)_Delta^(-1)$. By the continuous mapping theorem, $(B^top hat(V)_Delta^(-1) B)^+ B^top hat(V)_Delta^(-1) ->^p (B^top V_Delta^(-1) B)^+ B^top V_Delta^(-1)$, so Slutsky's theorem yields $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$, where $P_(bold(1)^perp) = I - M^(-1) bold(1) bold(1)^top$.
]

*Finite-sample regularization caveat.* Because our implementation uses fixed shrinkage ($alpha = 0.08$), fixed jitter ($epsilon = 10^(-8)$), finite $R = 4$ Tier C replicates, and lag-zero influence functions without NUTS autocorrelation correction, $N hat(Sigma)_Delta$ does not converge to $V_Delta$ as $N -> infinity$. The implemented solver is therefore a regularized finite-sample approximation to oracle GLS, trading asymptotic unbiasedness of the covariance weights for conditioning stability at moderate draw budgets ($N in [256, 1024]$).

Under oracle covariance $Sigma_Delta$, the pure-edge residuals $r = hat(Delta) - B hat(z)_"rel"^"GLS"$ yield the global chi-squared statistic $Q_"cycle" = r^top Omega r tilde chi^2_(|E| - M + 1)$. For each fundamental cycle $C$, we define its signed cycle-closure error (*holonomy*) as $c_C^top hat(Delta)$ and its standardized holonomy magnitude as $h_C = (|c_C^top hat(Delta)|) / sqrt(c_C^top hat(Sigma)_Delta c_C)$.

== Exact Profile-GLS Leave-One-Edge-Out Blame Localization

Define the symmetric positive semi-definite residual precision matrix $M_Omega := Omega - Omega B L_Omega^+ B^top Omega$ and precision-weighted residual vector $u := M_Omega hat(Delta) = Omega r$. For any diagonal precision $W_E = diag(1 / hat(v)_e)$, define the corresponding edge hat matrix $H := W_E^(1/2) B L_(W_E)^+ B^top W_E^(1/2)$.

#theorem(title: "Exact Profile-GLS Leave-One-Edge-Out Blame Distribution")[
  Let $G = (V, E)$ be a connected graph with known oracle edge covariance $Sigma_Delta succ 0$ and $Omega = Sigma_Delta^(-1)$. Consider the single-edge additive-bias model $hat(Delta) = B z_"true" + delta e_k + eta$ with $eta tilde Normal(0, Sigma_Delta)$ for a prespecified edge $k in E$. Then:
  1. $(M_Omega)_(k k) > 0$ holds if and only if $G without {k}$ remains connected; hence $(M_Omega)_(k k) > 0$ for every $k in E$ if and only if $G$ is 2-edge-connected.
  2. Whenever $(M_Omega)_(k k) > 0$, profiling out $(z, delta)$ yields the retained marginal precision $Omega_(-k, -k) - Omega_(-k, k) Omega_(k, -k) / Omega_(k k) = (Sigma_(-k, -k))^(-1)$ on $hat(Delta)_(-k)$, the exact profile-GLS shift estimator
  $
    hat(delta)_k = ((Omega r)_k) / ((M_Omega)_(k k)),
  $
  and deleting edge $k$ (holding $Omega$ fixed) reduces the global cycle-closure statistic by exactly $Q_"cycle" - Q_"cycle"^((-k)) = ((Omega r)_k)^2 / (M_Omega)_(k k)$.
  3. Under $H_0: delta = 0$ for a prespecified edge $k$, $Var(hat(delta)_k) = 1 / (M_Omega)_(k k)$, so the studentized profile-GLS blame score
  $
    t_k^"blame" := (|hat(delta)_k|) / sqrt(Var(hat(delta)_k)) = (|(Omega r)_k|) / sqrt((M_Omega)_(k k))
  $
  follows a folded standard normal distribution $|Normal(0, 1)|$, and reduces identically to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E = diag(1 / hat(v)_e)$.
]

#proof[
  Since $M_Omega B = Omega B - Omega B L_Omega^+ L_Omega = 0$ and $M_Omega Sigma_Delta M_Omega = M_Omega$, we have $M_Omega succ.eq 0$. Thus $(M_Omega)_(k k) = e_k^top M_Omega e_k = 0$ iff $M_Omega e_k = 0$, which is equivalent to $Omega^(1/2) e_k in op("im")(Omega^(1/2) B)$, i.e., $e_k in op("im")(B)$. Because $B z = e_k$ requires $z$ to be constant on each connected component of $G without {k}$ while jumping by $1$ across $k$, $e_k in op("im")(B)$ holds iff $k$ is a cut-edge (bridge). Thus $(M_Omega)_(k k) > 0$ for all $k$ iff $G$ is 2-edge-connected.

  Profiling out $z$ in $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ yields the quadratic objective $(hat(Delta) - delta e_k)^top M_Omega (hat(Delta) - delta e_k) = Q_"cycle" - 2 delta u_k + delta^2 (M_Omega)_(k k)$. Minimizing over $delta$ gives $hat(delta)_k = u_k / (M_Omega)_(k k)$ and $Q_"cycle"^((-k)) = Q_"cycle" - u_k^2 / (M_Omega)_(k k)$ @cook1977detection @belsley1980regression, while minimizing $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ directly over $delta$ eliminates the $k$-th coordinate with Schur-complement precision $Omega_(-k, -k) - Omega_(-k, k) Omega_(k, -k) / Omega_(k k) = (Sigma_(-k, -k))^(-1)$.

  Under $H_0$, $u = M_Omega eta$ satisfies $EE[u] = 0$ and $Cov(u) = M_Omega Sigma_Delta M_Omega = M_Omega$, so $Var(u_k) = (M_Omega)_(k k)$ and $t_k^"blame" = (|u_k|) / sqrt((M_Omega)_(k k)) tilde |Normal(0, 1)|$. When $Omega = W_E = diag(1 / hat(v)_e)$, $u_k = r_k / hat(v)_k$ and $(M_Omega)_(k k) = (1 - H_(k k)) / hat(v)_k$, recovering $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ identically.
]

*Finite-sample and post-selection scope.* Theorem 3's exact $|Normal(0, 1)|$ null holds for a *prespecified* edge under known Gaussian covariance $Sigma_Delta$. On a single-cycle graph, $M_Omega$ has rank one, so every edge in the cycle produces the exact same $|t_k^"blame"|$ for any covariance, requiring an external per-edge measurement to disambiguate. In practice, replacing $Sigma_Delta$ with a same-data estimate $hat(Sigma)_Delta$, ranking edges across the graph, or conditioning on $max_C h_C > tau_"hol"$ departs from the marginal Gaussian null. When an edge $k$ also has a directional discrepancy score $z_k^"bi"$ (from Tier C SMC or a targeted audit of top-3 LOEO suspects), we combine them heuristically on a common scale via $S_k = (t_k^"blame")^2 + (z_k^"bi")^2$, $p_k = exp(-S_k / 2)$, and $z_k^"comb" = Phi^(-1)(1 - p_k / 2)$. Because $z_k^"bi"$ has approximate Student-$t$ tails with $R = 4$ replicates, auditing top-3 suspects is post-selective, and a fast Direct IS audit reusing execution draws is correlated with $t_k^"blame"$, we treat $z_k^"comb"$ as a multiple-testing-unadjusted ranking diagnostic rather than a calibrated exact $chi^2_2$ test.

== Two-Phase Holonomy Refinement

Inspecting $h_C$ and $t_e^"blame"$ and re-running only flagged edges within the final estimate introduces selective-inference bias @taylor2015statistical. On static graphs, we enforce a strict two-phase random-key contract (Algorithm 1). Let $P_(bold(1)^perp) := I - M^(-1) bold(1) bold(1)^top$ denote the orthogonal projector onto $bold(1)^perp$.

#algorithm(title: "Two-Phase Generalized Cycle-Closure Perturbation Graph")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase 1 pilot draws (key $kappa_"plan"$), Phase 2 execution draws (independent key $kappa_"exec" perp kappa_"plan"$), holonomy threshold $tau_"hol" = 3.0$, max refinement rounds $K_"ref" = 3$, mixture component count $C >= 1$ (default $C = 1$ unimodal; $C > 1$ enables `ConditionalMixStudentT`).
  1. *Phase 1 (Planning, $kappa_"plan"$ only):* Compute shared-coordinate Bhattacharyya costs @eq:edge-cost and build 2-edge-connected graph $G = (V, E)$ with fundamental cycles ${C_1, dots, C_b}$.
  2. For each edge $e = (i -> j)$, fit conditional Student-$t_5$ pseudo-priors @eq:cond-student-t (or @eq:cond-mix-t when $C > 1$) from pilot draws and assign initial tier (Tier A if $d_(j without i) = 0$, $ESS / N >= 0.25$, $khat < 0.5$; Tier B if $I_(i j) >= 0.05$; else Bidirectional Tier C SMC).
  3. Assemble $hat(Sigma)_Delta$ via @eq:edge-cov and solve Generalized GLS on pilot estimates. While $max_C h_C > tau_"hol"$ or $max_e z_e^"bi" > tau_"hol"$ (up to $K_"ref"$ rounds), select $e^* = op("arg max")_e z_e^"comb"$, upgrade its tier (Tier A $->$ Tier B $->$ Bidirectional Tier C $-> 2 times$ SMC steps), re-estimate $e^*$ using $kappa_"plan"$, and re-solve. Freeze plan $Pi = (G, {q_e}, {"tier"_e})$ together with its cached Phase 1 pilot estimates.
  4. *Phase 2 (Execution, $kappa_"exec"$ only):* Execute every edge in the frozen plan $Pi$ exactly once using fresh Phase 2 posterior draws and independent subkeys, assemble $hat(Sigma)_Delta$, solve $L_(hat(Omega))^+ B^top hat(Omega) hat(Delta)$, and return $hat(z)_"rel"^"GLS"$, $L_(hat(Omega))^+$, and cycle/bidirectional diagnostics.
]

#theorem(title: "Asymptotic Zero Adaptive-Bias Leakage of Two-Phase Holonomy Refinement")[
  Let $Pi = cal(A)(kappa_"plan")$ be any static graph topology, conditional pseudo-prior family, and edge-tier assignment produced by Phase 1. Suppose each edge estimator in Phase 2 is asymptotically consistent ($hat(Delta)_e^((2)) ->^p Delta_e$ as $N -> infinity$) given any fixed valid plan $Pi$, that the scaled precision matrix converges in probability to a positive-definite limit $N^(-1) hat(Omega)^((2)) ->^p Omega_"lim"(Pi) succ 0$ (which holds for both consistent plug-in covariances and fixed-shrinkage regularized estimators with $epsilon_N = o(1/N)$), and that $kappa_"exec"$ is statistically independent of $kappa_"plan"$. Then the Phase 2 Generalized GLS estimator $hat(z)_"rel"^((2))$ is asymptotically consistent, $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$, with zero selective-inference bias from Phase 1 holonomy refinement.
]

#proof[
  Because $Pi$ is a measurable function of $kappa_"plan"$ alone and $kappa_"exec" perp kappa_"plan"$, conditioning on $Pi$ leaves the distribution of the Phase 2 draws and edge subkeys unchanged. By Theorem 1, every lifted edge pair in $Pi$ preserves exact normalizing-constant ratios $Delta_e = log(Z_j / Z_i)$ regardless of pseudo-prior fit. Hence, conditional on $Pi$, $hat(Delta)^((2)) ->^p B z_"true"$ and $N^(-1) hat(Omega)^((2)) ->^p Omega_"lim"(Pi) succ 0$. Because the scale factor $N$ cancels in $L_(hat(Omega))^+ B^top hat(Omega)$, the continuous mapping theorem gives $hat(z)_"rel"^((2)) ->^p (B^top Omega_"lim" B)^+ B^top Omega_"lim" B z_"true" = P_(bold(1)^perp) z_"true"$.
]

Note that Direct IS, Meng-Wong BAR, and log-mean-exp SMC all carry $O(1/N)$ finite-sample bias on the $log Z$ scale (by Jensen's inequality), and Generalized GLS uses data-dependent weights $hat(Omega)$, so Theorem 4 guarantees asymptotic consistency without selective-inference leakage rather than exact finite-sample unbiasedness.

== Incremental Online Model Attachment ($M -> M + 1$ Hot-Reload)

In iterative Bayesian workflows and automated model-discovery loops @box1976science @murphy2026model, candidate models arrive sequentially. Rebuilding an entire $O(M)$-edge perturbation graph from scratch whenever a new model $M_(M+1)$ is proposed wastes $O(M)$ redundant bridge evaluations. Given a cached $M$-model graph state storing the executed graph $G_M = (V_M, E_M)$, cached Phase 1 pilot estimates, cached Phase 2 edge estimates ${hat(Delta)_e}_(e in E_M)$ with their per-sample empirical influence functions $psi_(e, m, n)$, and node draws, incremental online attachment hot-reloads $M_(M+1)$ by evaluating only $O(1)$ new edges:
1. *Bhattacharyya neighbor selection ($kappa_"plan"$).* Score $d_"edge"(i, M + 1)$ via @eq:edge-cost against all $M$ cached models using pilot moments ($O(M)$ work) and select the $k in {2, 3}$ closest neighbors $u_1, dots, u_k$.
2. *2-edge-connectivity and cycle-basis extension.* Append the $k$ directed edges $e_r = (u_r -> M + 1)$ ($r = 1, dots, k$). For each $r in {2, dots, k}$, find a shortest path $P(u_1 -> u_r)$ in $G_M$ and append the fundamental diagnostic cycle $C_r = P(u_1 -> u_r) + e_r - e_1$. Since $G_M$ is 2-edge-connected and $deg_(G_(M+1))(M + 1) = k >= 2$, $G_(M+1)$ remains 2-edge-connected and the cycle rank increases by $k - 1 >= 1$.
3. *Two-phase $O(1)$-edge execution and global reconciliation.* Plan and route only the $k$ new edges using $kappa_"plan"$ and the cached Phase 1 pilot estimates (preserving Phase-1/Phase-2 separation without reading Phase 2 execution estimates), execute only those $k$ new edges using $kappa_"exec"$, and append their estimates to the cached list. Because cached draws of $u_1, dots, u_k$ are reused verbatim, their influence vectors $psi_(e_r, u_r, n)$ align sample-for-sample with cached edges incident to $u_r$. While the number of new bridge evaluations is $O(1)$ (fixed $k$), the dense global covariance inversion and Laplacian solve still scale as $O(|E|^3 + M^3)$ in the worst case, taking milliseconds for $M <= 50$.

= Empirical Evaluation

== Experimental Setup

We evaluate our double-precision (`float64`) JAX implementation on a 16-model Bayesian hierarchical regression family ($M = 16$, $binom(16, 2) = 120$ pairwise log-Bayes factors) with exact analytical ground-truth log-evidences. Every model contains a shared 10-dimensional curved non-Gaussian latent block $u in RR^10$ (five coupled Rosenbrock pairs with $b = 6.0$ and exact normalizing constant $log Z_u = 0$) combined with $N_"obs" = 120$ linear regression observations (known noise scale $sigma_y = 0.85$). The 16 models vary across nested main effects ($x_1, dots, x_4$), pairwise interactions ($x_1 x_2, x_3 x_4$), non-nested quadratic basis terms ($x_1^2, x_2^2$), and prior specifications (tight $sigma_beta = 0.4$, default $1.5$, diffuse $3.5$, and a strongly shifted informative prior $beta tilde Normal(0.85, 0.12^2)$), with total parameter dimensions $d_m in [11, 17]$. Posterior model probabilities use a uniform model prior $P(M_m) = 1 / M$, and Total Variation Distance is $op("TVD")(hat(p), p) = 1/2 sum_(m=1)^M |hat(p)_m - p_m|$.

*Important benchmark properties.* In this analytical family, the shared 10D Rosenbrock block $u$ is independent of both the regression coefficients $beta$ and the data $y$, so its log-density cancels identically on every FEP edge. This fixture deliberately isolates shared-structure variance cancellation (the exact mechanism FEP exploits), whereas independent bridge sampling and from-scratch SMC must integrate the curved 10D block separately for each of the 16 models. Furthermore, exact i.i.d. endpoint posterior draws (pilot size $max(192, N / 2)$, execution size $N$) are supplied to the graph methods and Independent Bridge Sampling without counting MCMC warmup or sampling cost, whereas Independent Tempered SMC samples from scratch.

We sweep three posterior draw budgets $N in {256, 512, 1024}$ across 3 independent random seeds and compare five methods (noting exact evaluation counts in @tab:bench):
1. *FEP Graph (Gen. GLS):* 2-edge-connected graph ($|E| = 25$ edges, $10$ fundamental cycles), 3-tier router, and regularized Full-Covariance Generalized DiffNet GLS with empirical influence-function covariance $hat(Sigma)_Delta^(-1)$. Across all 9 runs in @tab:bench, all 225 executed edges routed to Tier A (53 edges) or Tier B (172 edges), with zero edges triggering Tier C SMC (`0/225`); Tier C is therefore evaluated directly in Section 4.3.
2. *FEP Graph (Diag. GLS):* Paired ablation using diagonal precision $W_E = diag(1 / hat(v)_e)$ on the exact same edge estimates and evaluation budget.
3. *Spanning-Tree Graph:* Identical conditional Student-$t$ lifting and 3-tier router restricted to the Kruskal MST ($|E| = 15$ edges, $0$ cycles), using 38% to 41% fewer evaluations ($23,424$ to $82,603$) than the cyclic graph ($39,808$ to $134,144$).
4. *Independent Bridge Sampling:* Per-model Meng-Wong bridge sampling against a fitted plain Gaussian proposal (without warped or Student-$t$ proposals) @gronau2020bridgesampling, matched to the cyclic FEP graph's bridge evaluation budget.
5. *Independent Tempered SMC:* Per-model annealed SMC from a centered Gaussian reference on $u$ and prior on $beta$ using 24 power-spaced inverse temperatures and 4 Metropolis-Hastings rejuvenation steps; a minimum particle floor of 64 per model yields $99,328$ evaluations at $N = 256$ and $N = 512$ (more than the FEP bridge budgets) and $133,989$ at $N = 1024$.

== Multi-Model Accuracy, Covariance Calibration, and Variance Cancellation

#figure(
  image("../results/figures/fig1_rmse_vs_budget.svg", width: 95%),
  caption: [Pairwise log-Bayes factor RMSE (log scale) versus total log-density evaluation budget across all 120 pairs of the 16-model family (mean $plus.minus$ cross-seed SD over 3 seeds).],
) <fig:rmse>

#figure(
  image("../results/figures/fig2_posterior_tvd.svg", width: 95%),
  caption: [Posterior model probability Total Variation Distance (TVD, log scale) under a uniform model prior across draw budgets $N in {256, 512, 1024}$ (mean $plus.minus$ cross-seed SD over 3 seeds).],
) <fig:tvd>

#figure(
  include "../results/tables/tab1_benchmark.typ",
  caption: [Multi-model Bayesian evidence benchmark on the 16-model family (120 pairwise log-Bayes factors; mean $plus.minus$ cross-seed SD over 3 seeds, including cycle-closure $chi^2 / "df"$ calibration). Wall-clock times for FEP Graph at $N = 256$ include first-call JAX JIT compilation (roughly $14.5$ s on seed 0), whereas baselines run in NumPy.],
) <tab:bench>

@fig:rmse, @fig:tvd, and @tab:bench summarize the multi-model benchmark. At $N = 1024$ draws ($134,144$ bridge evaluations), the Generalized GLS FEP graph achieves a pairwise log-BF RMSE of $0.0242 plus.minus 0.0075$ nats and a posterior model probability TVD of $0.0020$. At the same evaluation budget, Independent Bridge Sampling records an RMSE of $0.1552 plus.minus 0.0085$ (6.4x worse) and a TVD of $0.0219$ (11x worse; up to 58x worse at $N = 512$), because its plain Gaussian proposal must cover the curved 10-dimensional Rosenbrock block on each model separately whereas FEP edges cancel it identically. Independent Tempered SMC records an RMSE of $72.97 plus.minus 25.85$ and a TVD of $0.4223$, as matching the bridge evaluation budget leaves fewer than 100 particles per model to sample the 10-dimensional Rosenbrock block from scratch 16 separate times.

*Candid comparison of Generalized GLS vs. Diagonal GLS.* Peak off-diagonal edge correlations between incident edges sharing posterior draws reach $|rho| approx 0.79$ to $0.83$ across all 9 runs. Across these 3 seeds, the comparison between Generalized GLS and Diagonal GLS is mixed rather than uniformly one-sided. In point-estimate RMSE, Diagonal GLS is slightly lower at $N = 512$ ($0.0512$ vs. $0.0598$ nats) and $N = 1024$ ($0.0228$ vs. $0.0242$ nats), slightly lower in TVD at $N = 1024$ ($0.0018$ vs. $0.0020$), and closer to $1.0$ in $chi^2 / "df"$ at $N = 256$ ($1.01$ vs. $1.16$). This occurs because estimating a $25 times 25$ covariance matrix with fixed $alpha = 0.08$ shrinkage from finite draws introduces estimation noise in the precision weights, and 3 seeds have substantial Monte Carlo variability. Conversely, Generalized GLS reduces cross-seed RMSE SD by 35% at $N = 256$ ($0.0110$ vs. $0.0169$), lowers TVD by 8% at $N = 256$ ($0.0048$ vs. $0.0052$) and 18% at $N = 512$ ($0.0012$ vs. $0.0015$, exact unrounded $0.00121$ vs. $0.00148$), moves cycle-closure $chi^2 / "df"$ closer to $1.0$ at $N = 512$ ($1.11$ vs. $0.77$) and $N = 1024$ ($0.54$ vs. $0.42$), and improves LOEO Top-1 fault localization on strong corruptions (Section 4.4).

Comparing the 2-edge-connected FEP graph ($|E| = 25$) against the Spanning-Tree ablation ($|E| = 15$, which uses 38% to 41% fewer evaluations) shows that adding 10 cycle chords lowers pairwise log-BF RMSE by 50% at $N = 256$ ($0.1303 -> 0.0652$), 9% at $N = 512$ ($0.0657 -> 0.0598$), and 32% at $N = 1024$ ($0.0355 -> 0.0242$), while cutting posterior TVD by 2.1x to 14.8x across budgets. Because the cyclic graph spends more bridge evaluations than the tree, this tests the value of redundant cycles rather than Theorem 2's fixed-graph optimality.

== Bidirectional Tier C SMC: Variance Reduction and Discrepancy Alarms

Because no edge in the smooth 16-model family triggered Tier C SMC, we evaluate Bidirectional Tier C SMC directly under matched compute ($50,176$ total log-density evaluations) across 6 independent seeds on two edges: a hard prior-shifted edge (`M15_wide_int` $->$ `M16_shifted_prior`, true $Delta = -52.59$ nats) and a clean well-overlapped edge (`M03_x1_x2` $->$ `M06_x12_int`, null calibration check). We compare Unidirectional Tier C SMC (100% forward particles) against Bidirectional Tier C SMC (50/50 split between forward $i -> j$ and reverse $j -> i$ particles).

#figure(
  image("../results/figures/fig4_bidirectional_tier_c.svg", width: 92%),
  caption: [Matched-budget ($50,176$ evaluations) absolute log-BF error of Unidirectional vs. Bidirectional (50/50 split) Tier C SMC on the hard prior-shifted edge `M15_wide_int` $->$ `M16_shifted_prior` across 6 seeds.],
) <fig:tierc>

#figure(
  include "../results/tables/tab3_tier_c_bidirectional.typ",
  caption: [Matched-budget head-to-head comparison of Unidirectional vs. Bidirectional (50/50) Tier C SMC bridges (6 seeds per regime).],
) <tab:tierc>

@fig:tierc and @tab:tierc show two effects of the 50/50 bidirectional split at identical compute. On the hard prior-shifted edge, one-way annealing suffers directional lag (Unidirectional RMSE $6.37$ nats, MAE $6.25$ nats); pooling forward and reverse bridges cuts RMSE by 45% to $3.51$ nats (and MAE by 51% to $3.09$ nats), while the discrepancy score $z_e^"bi"$ flags the annealing asymmetry with a median of $8.52$ (6/6 alarms at $z_e^"bi" > 3.0$). On the clean overlapped edge, splitting the budget slightly increases RMSE ($0.0353 -> 0.0381$ nats) while emitting a median $z_e^"bi" = 0.86$ and 0/6 false alarms (one-sided 95% Clopper-Pearson upper bound of 39.3% on the per-edge false-alarm rate).

== Controlled Injected-Bias Fault Localization Stress Test

To test cycle-closure alarms and LOEO blame ranking under a controlled additive error model, we build a 2-edge-connected graph ($|E| = 29$ edges, $14$ fundamental cycles) at $N = 512$, generate 12 clean Phase 2 executions, and reuse those executions across injected single-edge bias magnitudes $delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats (60 paired trials total). On each corrupted trial, we add $plus.minus delta$ to a single randomly selected edge's estimate $hat(Delta)_(e^*)$ while keeping its reported variance $hat(v)_(e^*)$ artificially uninflated. We compare three localizers on the exact same 60 trials: (1) *Diagonal-GLS LOEO*, (2) *Generalized GLS LOEO* ($t_e^"blame" = (|(Omega r)_e|) / sqrt((M_Omega)_(e e))$), and (3) *Gen. GLS + Directional Audit*, which evaluates forward and reverse Direct IS on the execution draws for the top-3 LOEO suspects whenever the cycle-closure alarm ($max_C h_C > 3.0$) fires, with the same injected shift applied to the corrupted edge's forward audit measurement.

*Scope of this stress test.* Because the synthetic bias is injected directly into the corrupted edge and its forward audit score on reused execution draws (leaving the reverse direction unshifted), this benchmark evaluates the ranking mechanics of LOEO and one-way directional disambiguation under a specified single-edge additive error model. It does not simulate an upstream blinded sampler mode drop, nor does it validate Tier C SMC as an independent audit. Moreover, cycle closure has a fundamental structural limit: any coherent vertex-level bias of the form $B b$ (shifting all edges incident to a vertex consistently) has identically zero cycle sum ($c_C^top B b = 0$) and is invisible to cycle-closure tests alone.

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 95%),
  caption: [Top-1 localization accuracy in the controlled single-edge injected-bias stress test across 3 localizers on the 29-edge, 14-cycle perturbation graph (12 paired trials per bias level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Controlled single-edge injected-bias stress test on the 29-edge, 14-cycle perturbation graph versus the 15-edge spanning tree (12 paired trials per bias level; spanning-tree alarm is 0% by construction).],
) <tab:fault>

@fig:blame and @tab:fault summarize the paired injection trials. On clean null runs ($delta = 0.0$), the median maximum cycle holonomy is $2.31$ and 0/12 trials trigger an alarm (one-sided 95% upper bound of 22.1%). On all 48 corrupted runs ($delta >= 0.5$ nats), the 2-edge-connected graph triggers the holonomy alarm (48/48), whereas the spanning tree has 0.0% recall by construction. On corruptions of at least $1.0$ nat (36 trials), Generalized GLS LOEO lifts Top-1 localization from 72.2% (Diagonal-GLS) to 80.6% (+8.3 pp), with identical Top-1 at $0.5, 1.0, 2.0$ nats ($75.0\%, 75.0\%, 83.3\%$) and the full gain coming at $4.0$ nats ($58.3\% -> 83.3\%$). Adding the directional audit breaks remaining 3-cycle ties, reaching 36/36 (100.0%) Top-1 on $delta >= 1.0$ nat and 47/48 (97.9%) across all corruptions including $0.5$ nats.

== Multimodal Conditional Pseudo-Priors on Bimodal Private Parameters

To test `ConditionalMixStudentT` (@eq:cond-mix-t) against unimodal `ConditionalPseudoPrior` (@eq:cond-student-t), we construct an analytically exact model pair extending `M03_x1_x2` ($d = 13$) with a 2-dimensional sign-unidentified private block $eta = (eta_1, eta_2)$ coupled linearly to $(b_(x_1), b_(x_2))$ whose conditional posterior is a symmetric 2-component Gaussian mixture ($sigma_eta = 0.28$, true $Delta = +2.35$ nats). We sweep mode half-separations $s in {1.2, 2.0, 3.0}$ (Euclidean mode-to-mode distances of $12.1 sigma, 20.2 sigma, 30.3 sigma$) across 8 seeds at $N = 512$, evaluating Tier B Meng-Wong BAR on identical exact pilot and execution draws. Both mixture modes are present by construction in the exact pilot draws; if an upstream MCMC sampler misses a mode during pilot sampling, EM cannot discover the missing mode and escalation to Tier C SMC is required.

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
  caption: [Sequential online model attachment ($M = 12 -> 16$, $N = 512$, 3 seeds): cumulative attachment-step log-density evaluations excluding the $M = 12$ base build (left) and pairwise log-BF RMSE across all $binom(M, 2)$ pairs (right).],
) <fig:inc>

#figure(
  include "../results/tables/tab5_incremental_attachment.typ",
  caption: [Sequential $M = 12 -> 16$ incremental hot-reload ($k = 3$ neighbors) vs. full graph rebuild and matched-budget independent bridge sampling ($N = 512$, mean over 3 seeds; `Cum. Evals` excludes the cached $M = 12$ base graph).],
) <tab:inc>

@fig:inc and @tab:inc show the evaluation savings of incremental hot-reload conditional on a cached 12-model graph. Across the four sequential additions ($M = 12 -> 16$), Incremental Hot-Reload uses $27,136$ cumulative attachment evaluations compared to $242,347$ for Full Graph Rebuild, an 8.93x reduction (and roughly $7 times$ faster wall-clock time per step). Incremental Hot-Reload also achieves a lower final 16-model pairwise log-BF RMSE ($0.0189$ vs. $0.0372$ nats, TVD $0.0016$ vs. $0.0037$, and 11.8x lower RMSE than matched-budget Independent Bridge Sampling at $0.2241$ nats). Two experimental caveats apply: first, this accuracy gain is partly structural because appending $k = 3$ edges per model accumulates 31 edges and 16 fundamental cycles by $M = 16$, compared to 25 edges and 10 cycles for Full Graph Rebuild (`extra_chords_ratio = 0.6`), giving the final attached models higher degree; second, the saved @tab:inc run preceded our separation of cached Phase 1 pilot estimates in `attach_model_to_fep_graph` and conditioned new-edge holonomy checks on cached prior-round estimates.

== Real-Data Validation on `posteriordb` Against BlackJAX Adaptive SMC

To test the perturbation graph on real data without conjugate closed forms, we build a 6-model regression family ($binom(6, 2) = 15$ pairwise log-Bayes factors) from the `posteriordb` `sblrc-blr` dataset ($N_"obs" = 100$, five correlated predictors $X_1, dots, X_5$). The six models combine three nested and non-nested predictor subsets (${1, 2, 3, 4}$, ${1, 2, 3, 5}$, and ${1, 2, 3}$) with two observation likelihoods: Gaussian and variance-matched Student-$t_(nu=4)$ (scale $sigma sqrt((nu - 2) / nu)$ so $sigma$ is the residual standard deviation in both likelihoods). Every model uses the `sblrc-blr` priors $beta_j tilde Normal(0, 10^2)$ and half-normal $sigma tilde Normal_+(0, 10^2)$.

Across 3 independent replicates, we compare our 2-edge-connected FEP graph ($|E| = 9$ edges, 4 fundamental cycles, using BlackJAX NUTS pilot and execution chains with $max hat(R) = 1.0014$ and zero divergences) against independent per-model BlackJAX Adaptive Tempered SMC @zhou2016toward with 512 particles, target ESS $0.75$, a Gaussian reference $Normal(0, 3^2)$ on unconstrained parameters, and a covariance-tuned random-walk Metropolis (RMH) rejuvenation kernel (8 inner steps per temperature, averaging $29.7$ adaptive temperatures per model).

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Non-conjugate 6-model validation on `posteriordb` `sblrc-blr` (15 pairwise log-Bayes factors, 3 independent replicates): FEP Cycle-Closure Perturbation Graph (BlackJAX NUTS draws) vs. Independent BlackJAX Adaptive Tempered SMC (RMH rejuvenation). Reported FEP `Total Evals` sums $37,295$ post-warmup NUTS gradient steps (excluding 300 warmup transitions per chain) and $43,008$ scalar bridge log-density calls.],
) <tab:sota>

@tab:sota summarizes the comparison. Across 3 replicates, FEP Graph (Gen. GLS) achieves an RMS pairwise log-BF replicate SD of $0.0457$ nats, 13.5x lower than 3-replicate RMH BlackJAX Adaptive SMC ($0.6190$ nats). Accounting for shared-node off-diagonal covariance (peak $|rho| = 0.41$) brings cycle-closure calibration to $chi^2 / "df" = 1.05$ with mean maximum holonomy $1.38$ (zero false alarms), whereas Diagonal-GLS under-disperses to $chi^2 / "df" = 0.50$.

Three important caveats qualify @tab:sota:
1. *Noisy SOTA reference.* The mean pairwise log-Bayes factors from FEP Graph (Gen. GLS) differ from the 3-replicate RMH SMC mean by an RMS of $0.3323$ nats, which lies inside one Monte Carlo SE of the SMC 3-replicate mean ($0.6190 / sqrt(3) = 0.3574$ nats). However, because 3-replicate RMH SMC has a replicate SD of $0.6190$ nats, it is a noisy reference rather than exact ground truth; this agreement cannot certify pair-specific accuracy below $0.3$ nats, and a higher-precision or HMC-rejuvenated SMC reference is needed to validate the non-conjugate Student-$t$ contrasts tightly.
2. *Evaluation counting and kernel asymmetry.* The reported $80,303$ FEP evaluations sum $37,295$ *post-warmup* NUTS integration gradient steps and $43,008$ scalar bridge log-density evaluations (excluding the 300 NUTS warmup transitions per chain), whereas SMC uses $911,360$ scalar log-density evaluations with an RMH kernel rather than gradient-based HMC rejuvenation.
3. *Wall-clock speed.* In raw CPU wall-clock time, vectorized BlackJAX SMC is faster per replicate ($3.95$ s mean, $0.64$ s post-JIT) than running NUTS plus the graph ($7.87$ s total, of which the FEP graph takes $2.52$ s mean and $1.03$ s post-JIT), because SMC avoids per-chain leapfrog tree building. When posterior NUTS draws are already computed for parameter inference, the FEP graph adds $43,008$ scalar evaluations ($1.03$ s post-JIT) to deliver pairwise log-Bayes factors with cycle-closure checks.

= Discussion and Limitations

Four practical limitations remain. First, `ConditionalMixStudentT` ($C = 2$) handles bimodal private parameter blocks with constant mixture weights, but heavily multimodal posteriors with unknown component count $C > 2$ or $theta_S$-dependent mode weights require adaptive component selection on Phase 1 pilot draws or escalation to Bidirectional Tier C SMC.

Second, our empirical influence-function covariance @eq:edge-cov assumes lag-zero i.i.d. endpoint draws and uses fixed shrinkage ($alpha = 0.08$). On autocorrelated MCMC chains with lower ESS, lag-zero influence functions will underestimate variance and inflate $Q_"cycle"$ and false holonomy alarms; incorporating within-chain Newey-West (HAC) or batch-means long-run covariance estimators and adaptive vanishing shrinkage ($alpha_N -> 0$) is necessary to attain Theorem 2's asymptotic Cramér-Rao limit in general MCMC workflows.

Third, cycle-closure diagnostics cannot detect coherent vertex-level bias of the form $B b$ (such as a missed mode that shifts every edge incident to vertex $m$ identically), because $c_C^top B b = 0$ on every cycle. Combining cycle closure with single-model diagnostics or independent Tier C bridges on high-leverage nodes remains important.

Fourth, our synthetic and `posteriordb` benchmarks use small seed counts (3 replicates), supply exact draws on a decoupled Rosenbrock block in Table 1, and use a noisy 3-replicate RMH SMC reference in Table 6. Scaling future benchmarks to coupled hierarchical latent blocks, 20+ seeds, warped bridge baselines, and HMC-rejuvenated high-particle SMC references will provide sharper empirical resolution. Incremental attachment also caches per-node draws and edge influence functions in memory ($O(|E| N)$ floats), which is negligible for $M <= 200$ but will require periodic pruning in long-running discovery loops.

= Conclusion

FEP-style cycle-closure perturbation graphs add two properties to multi-model Bayesian inference that independent marginal-likelihood estimators lack: variance cancellation across shared parameter blocks and cycle-closure diagnostics that flag edge-level discrepancies without ground truth. The framework combines exact unimodal and multimodal (`ConditionalMixStudentT`) conditional Student-$t$ dimension-lifting bridges, Bhattacharyya-guided 2-edge-connected topologies with $O(1)$-edge incremental online attachment, regularized Generalized DiffNet GLS with empirical influence-function covariance $hat(Sigma)_Delta^(-1)$, exact profile-GLS LOEO blame scoring, matched-budget Bidirectional Tier C SMC discrepancy alarms, and a two-phase random-key split. Across our synthetic and `posteriordb` evaluations, this architecture achieves strong variance reduction on shared non-Gaussian structure while exposing clear theoretical and empirical boundaries for finite-sample covariance regularization, MCMC autocorrelation, and coherent vertex-level bias.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
