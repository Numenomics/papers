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
    Comparing $M$ competing Bayesian models requires accurate pairwise log-Bayes factors and diagnostics that flag broken bridges. Estimating each marginal likelihood independently pays the variance of shared non-Gaussian parameter blocks $M$ separate times and provides no cross-model consistency check. We adapt relative Free Energy Perturbation (FEP) cycle-closure graphs from computational chemistry to trans-dimensional Bayesian model selection. Along each edge of a sparse 2-edge-connected perturbation graph, we lift endpoints onto a common product space using frozen conditional Multivariate Student-$t$ (or mixture Student-$t$) pseudo-priors, preserving exact normalizing-constant ratios by Tonelli's theorem. We formulate a Generalized DiffNet GLS Laplacian solver using per-sample influence functions (with lag-zero covariance for i.i.d. draws and within-chain Bartlett HAC covariance for MCMC chains), establish oracle BLUE optimality and asymptotic equivalence to oracle GLS under consistent covariance estimation while characterizing our regularized solver as a finite-sample approximation, derive exact profile-GLS leave-one-edge-out (LOEO) blame scores with explicit structural-tie analysis, introduce pilot-tuned equal-weight bidirectional Tier C SMC bridges, and enforce a two-phase planning-execution split to prevent adaptive-bias leakage. Across 20 seeds on a 16-model analytical benchmark with a decoupled 10D Rosenbrock block, the perturbation graph reduces pairwise log-BF RMSE by 6.2x at $N = 1024$ and posterior TVD by 14.0x to 14.4x across budgets relative to plain Gaussian independent bridge sampling (and by 4.44x on a coupled-nuisance control against full-dimensional Gaussian independent bridge sampling). On a 6-model non-conjugate `posteriordb` family evaluated against independent quadrature and scrambled-Sobol references, the graph achieves 0.0205 nat mean-vector RMS error (0.0415 nat per-replicate RMSE) versus 0.3383 nat (0.5533 nat per-replicate) for BlackJAX Adaptive SMC.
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

#show table: set text(size: 8.0pt)
#show table: set par(justify: false)

= Introduction

Bayesian model discovery often compares families of competing probabilistic programs @box1976science @blei2014build @gelman2020bayesian. Automated discovery systems propose dozens of candidate models that vary across covariates, interaction terms, prior shrinkage scales, and structural assumptions @gandhi2025boxinggym @murphy2026model @yuh2026bayesian. Comparing $M$ candidate models ${M_1, dots, M_M}$ with unnormalized posteriors $ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m)$ on parameter spaces $Theta_m tilde.equiv RR^(d_m)$ requires accurate estimates of all $binom(M, 2)$ pairwise log-Bayes factors $Delta_(i j) = log(Z_j / Z_i)$, where $Z_m = integral_(Theta_m) ptilde_m(theta_m) dif theta_m$, and posterior model probabilities $P(M_m | y) prop Z_m P(M_m)$.

Standard Bayesian workflows estimate each $log Z_m$ independently using bridge sampling against a fitted proposal @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered Sequential Monte Carlo (SMC) @zhou2016toward. Independent estimation has two structural weaknesses. First, when competing models share high-dimensional non-Gaussian nuisance structure (such as hierarchical random effects or curved latent geometries), independent estimators integrate that shared block $M$ separate times unless it can be factored out analytically. Second, independent runs offer no cross-model consistency check: if a bridge or sampler suffers severe mismatch on one model or edge, the resulting bias in $log Zhat_m$ goes undetected.

Computational chemistry solved an analogous multi-state evidence problem using relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar. Molecules form vertices of a sparse perturbation graph, alchemical bridges estimate pairwise free-energy differences $Delta Delta G_(i j)$ (including hybrid-topology embeddings for differing active atoms @ries2022relative), and closed cycles check thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). Adapting this architecture to general Bayesian model selection requires solving five problems:

1. *Varying-dimension and non-nested parameter spaces.* Distinct probabilistic programs have different parameter sets and dimensions ($d_i != d_j$). Pairwise bridges must reconcile heterogeneous vertex parameter spaces without hand-crafted Reversible Jump bijections @green1995reversible, while avoiding infinite importance-weight variance on dimension-changing edges.
2. *Adaptive local difficulty across edges.* Some equal-dimension model pairs differ by a mild prior shift where Direct IS suffices, whereas lifted or shifted edges require Meng-Wong bridge sampling or model-tempering SMC.
3. *Shared-node off-diagonal edge covariance and MCMC autocorrelation.* Recycling endpoint posterior draws from vertex $i$ across all incident edges induces strong off-diagonal covariance $Cov(hat(Delta)_(i j), hat(Delta)_(i k)) != 0$, and Markov chain draws add cross-lag autocorrelation that lag-zero variance formulas miss.
4. *Fault localization under structural cycle ties.* When a single edge is corrupted, every cycle containing that edge displays non-zero holonomy. Moreover, any edges with identical-up-to-sign columns in the fundamental-cycle matrix $C$ produce identical leave-one-edge-out (LOEO) scores for every positive-definite covariance matrix, requiring an external per-edge measurement to disambiguate.
5. *Post-selection bias from adaptive refinement.* Inspecting cycle residuals and selectively re-running discrepant edges during final estimation conditions the output on observed Monte Carlo noise @taylor2015statistical.

We address all five problems with FEP-style cycle-closure perturbation graphs. Given $M$ candidate models and pilot draws, we partition each edge's parameters into shared and private blocks and lift both endpoints onto a common product space using frozen conditional Multivariate Student-$t$ pseudo-priors (or, for bimodal private blocks, a normalized $C$-component conditional Mixture of Multivariate Student-$t$s, `ConditionalMixStudentT`). Tonelli's theorem guarantees exact marginal likelihood ratios for arbitrary pseudo-prior error. We build a sparse 2-edge-connected graph (targeting $|E| in [1.5 M, 2 M]$ for $M >= 4$; $M = 3$ forms a 3-edge triangle and $M <= 2$ returns a tree) using shared-coordinate Bhattacharyya distances and support incremental online attachment ($M -> M + 1$), adding only $O(1)$ new edges ($k in {2, 3}$) and $k - 1 >= 1$ independent diagnostic cycles before a dense $O(|E|^3 + M^3)$ global solve.

Each edge routes across a 3-tier hierarchy that restricts Tier A Direct IS to equal-dimension edges with finite-moment eligibility, checks BAR root convergence to $10^(-10)$ with a bracketed fallback in Tier B, and uses pilot-tuned equal-weight bidirectional SMC in Tier C. Across all edges, we form a regularized edge covariance $hat(Sigma)_Delta$ from aligned plug-in influence vectors (using within-chain Bartlett HAC long-run covariance when MCMC chain IDs are supplied), solve the Generalized DiffNet GLS normal equations $(B^top hat(Sigma)_Delta^(-1) B)^+ B^top hat(Sigma)_Delta^(-1) hat(Delta)$ with precision $hat(Omega) = hat(Sigma)_Delta^(-1)$, compute profile-GLS LOEO blame scores with explicit structural-tie classes, and enforce a two-phase planning-execution random-key split ($kappa_"plan" perp kappa_"exec"$) with strictly pilot-only plan metadata. Section 4 evaluates this framework across synthetic controls (including a factored independent bridge baseline, a coupled-nuisance family, and an i.i.d. vs. AR(1) calibration study), Tier C bidirectional pooling, tie-aware and blinded fault localization, bimodal pseudo-priors with a single-mode pilot control, incremental attachment with matched-topology replay, and a 6-model `posteriordb` comparison against independent quadrature/Sobol references and BlackJAX Adaptive SMC.

= Related Work and Novelty Boundaries

== Marginal Likelihood and Pairwise Model Bridges

Meng and Wong @meng1996simulating introduced asymptotically optimal bridge sampling for normalizing-constant ratios, and Gelman and Meng @gelman1998simulating unified importance, bridge, and path sampling. The reverse-logistic and biased-sampling literature @geyer1994estimating @kong2003theory @tan2004likelihood established likelihood-based multi-distribution normalizing-constant estimators and their asymptotic covariance theory, which Shirts and Chodera @shirts2008statistically formulated as MBAR. Gronau, Singmann, and Wagenmakers @gronau2020bridgesampling popularized single-model bridge sampling against fitted Gaussian and warped proposals (`bridgesampling`). For varying-dimension models, Green @green1995reversible introduced Reversible Jump MCMC (RJMCMC), Karagiannis and Andrieu @karagiannis2013annealed introduced annealed importance sampling bridges (`aisRJ`), Carlin and Chib @carlin1995bayesian embedded all $M$ models in a global product space with pseudo-priors, Godsill @godsill2001relationship unified RJMCMC and composite-space sampling, and Barker and Link @barker2013bayesian showed how conditional pseudo-priors recycle single-model MCMC draws into trans-dimensional moves.

Sequential Monte Carlo methods estimate marginal likelihoods by annealing from prior to posterior @zhou2016toward or by tempering between models @mlikota2022sequential. Single-model diagnostics such as PSIS-LOO @vehtari2017practical and power-scaling sensitivity @kallioinen2024detecting assess predictive fit and prior sensitivity, but neither computes global Bayes factors across a model family nor checks cycle consistency. Our method builds on Godsill's composite space @godsill2001relationship and Barker-Link pseudo-priors @barker2013bayesian, lifting models locally along graph edges rather than globally in $product_(m=1)^M Theta_m$.

== Chemistry FEP Networks, MBAR, and Graph Cycle Closure

In computational chemistry, Bennett @bennett1976efficient introduced BAR, Shirts and Chodera @shirts2008statistically generalized it to MBAR, and @klimovich2015guidelines @pitera2012use @ries2022relative standardized overlap diagnostics, ensemble biasing, and hybrid alchemical topologies. Wang et al. @wang2013modeling @wang2015accurate deployed automated relative binding free-energy perturbation graphs with cycle-closure reconciliation, Xu @xu2019optimal introduced DiffNet for A- and D-optimal variance allocation @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal showed weighted least squares over cyclic graphs outperforms spanning trees, and Ding and Drohan @ding2024bayesmbar @ding2024cbayesmbar formulated Bayesian MBAR (`CBayesMBAR`) coupling free-energy calculations jointly through cycles. Algebraically, cycle-closure reconciliation is an instance of combinatorial Hodge decomposition @jiang2011statistical and weighted graph Laplacian electrical networks @spielman2011graph.

*Boundary with chemistry FEP, MBAR, DiffNet, and CBayesMBAR.* We credit @geyer1994estimating @kong2003theory @shirts2008statistically @wang2015accurate @xu2019optimal @ries2022relative @ding2024cbayesmbar for multi-state bridge networks, hybrid topologies, and joint cycle reconciliation. Our contribution is threefold: (i) local pairwise conditional Student-$t$ (and mixture Student-$t$) dimension-lifting avoids building a single global product space $product_(m=1)^M Theta_m$ across heterogeneous probabilistic programs; (ii) our two-stage procedure compresses each edge to a scalar estimate and estimates shared-node off-diagonal covariance from aligned per-sample influence vectors, extended to within-chain Bartlett HAC long-run covariances for autocorrelated MCMC draws; and (iii) profile-GLS LOEO blame scoring with explicit structural-tie accounting @cook1977detection @belsley1980regression, pilot-tuned bidirectional Tier C SMC discrepancy scores, and two-phase selective-inference protection @taylor2015statistical provide diagnostic checks for trans-dimensional edge bridges. Our Bhattacharyya heuristic builds a sparse 2-edge-connected topology rather than optimizing DiffNet's variance-allocation criterion.

= Mathematical Formulation and Theoretical Guarantees

Let ${M_1, dots, M_M}$ be a family of candidate Bayesian models with unnormalized log-densities $ell_m(theta_m) = log ptilde_m(theta_m)$ on unconstrained parameter spaces $Theta_m tilde.equiv RR^(d_m)$ equipped with Lebesgue measure (any bijective parameter constraints are folded into $ptilde_m$ via their log-Jacobian determinants), and marginal likelihoods $Z_m = integral_(Theta_m) exp(ell_m(theta_m)) dif theta_m$. Throughout, let $P_(bold(1)^perp) := I - M^(-1) bold(1) bold(1)^top$ denote the orthogonal projector onto $bold(1)^perp subset RR^M$.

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
  Since $ptilde_i(theta_S, theta_(i without j)) >= 0$ and $q_(j without i)(theta_(j without i) | theta_S) >= 0$ are measurable non-negative functions on $Theta_i times RR^(d_(j without i))$, Tonelli's theorem permits iterated integration:
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j)
    = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) ( integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) ) dif theta_S dif theta_(i without j)
    = Z_i.
  $
  The identical calculation integrating out $theta_(i without j)$ yields $integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j$. Taking the log-ratio gives $Delta_(i j)$ independently of $q_(j without i)$ and $q_(i without j)$.
]

Although any proper conditional density preserves exactness of the target integral, finite-variance Monte Carlo estimation requires overlap between the lifted endpoints (and finite second moments of importance weights for Direct IS). From $n$ Phase 1 pilot posterior draws ${(theta_(S, t), theta_(P, t))}_(t=1)^n$ of model $M_j$, we fit a ridge-regularized conditional Multivariate Student-$t_nu$ distribution ($nu = 5$) using the empirical residual covariance:
$
  mu_(P | S)(theta_S) &= hat(mu)_P + hat(A)(theta_S - hat(mu)_S), quad
  hat(A) = hat(Sigma)_(P S)(hat(Sigma)_(S S) + lambda I)^(-1), \
  hat(S)_"resid" &= 1 / (n - 1) sum_(t=1)^n r_t r_t^top = hat(Sigma)_(P P) - hat(A) hat(Sigma)_(S P) - lambda hat(A) hat(A)^top, \
  hat(Sigma)_(P | S) &= (nu - 2) / nu c_"inf"^2 hat(S)_"resid" + epsilon I,
$ <eq:cond-student-t>
where $r_t = (theta_(P, t) - hat(mu)_P) - hat(A)(theta_(S, t) - hat(mu)_S)$, with ridge $lambda = 10^(-3)$, scale inflation $c_"inf" = 1.15$, and jitter $epsilon = 10^(-4)$. Sampling from $P_i^((i j))$ requires no additional MCMC: we take existing posterior draws $(theta_S, theta_(i without j)) tilde p_i$ and append $theta_(j without i) tilde q_(j without i)(dot | theta_S)$ in closed form. Whenever both models share an identical multiplicative density factor on $theta_S$, that factor cancels identically in $log tilde(P)_j^((i j)) - log tilde(P)_i^((i j))$; when shared parameters enter differing likelihood or prior factors (as in our coupled-nuisance control in Section 4.2), those terms remain in the ratio but still benefit from partial cancellation when the posteriors overlap.

*Multimodal Conditional Pseudo-Priors (`ConditionalMixStudentT`).* When a private parameter block $theta_P | theta_S$ is multimodal, a unimodal conditional Student-$t$ places mass in the low-density valley between modes. We generalize @eq:cond-student-t to a strictly normalized $C$-component ($C = 2$) conditional Mixture of Multivariate Student-$t_nu$ densities:
$
  q_"mix"(theta_P | theta_S) = sum_(c=1)^C pi_c \, t_nu (theta_P | mu_(P, c) + A_c (theta_S - mu_(S, c)), Sigma_(P | S, c)),
  quad pi_c > 0, quad sum_(c=1)^C pi_c = 1,
$ <eq:cond-mix-t>
fitted deterministically from Phase 1 pilot draws via 1st-principal-component quantile initialization on global conditional residuals followed by Student-$t$ EM updates (with final scale inflation $c_"inf"^2$). Pointwise evaluation is exact via $logsumexp$, sampling draws $c tilde op("Cat")(pi)$ followed by a closed-form Student-$t$ draw, and by linearity of integration $integral q_"mix"(theta_P | theta_S) dif theta_P = sum_c pi_c = 1$ for every $theta_S$. Note that $C$ is user-selected (default $C = 1$ unimodal) and mixture weights $pi_c$ are constant rather than $theta_S$-dependent; as we verify in Section 4.5, EM cannot discover a mode absent from pilot draws.

== Sparse 2-Edge-Connected Topology and Bidirectional 3-Tier Router

Evaluating all $binom(M, 2)$ edges costs $O(M^2)$, whereas a spanning tree ($M - 1$ edges) contains zero cycles. Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score every candidate pair $(i, j)$ using pilot moments $(hat(mu)_m, hat(Sigma)_m)$ on shared coordinates $theta_S$ plus a dimension-lift penalty:
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)),
$ <eq:edge-cost>
with $gamma = 0.35$ (and $D_B = 5.0$ when $d_S = 0$). We construct the Kruskal minimum spanning tree $T$ ($M - 1$ edges) and greedily add low-cost non-tree chords $(u, v) in.not T$ until every tree edge lies in at least one cycle (guaranteeing 2-edge-connectivity for $M >= 3$), plus a small budget of additional chords (design target $|E| in [1.5 M, 2 M]$ for $M >= 4$; $M = 3$ forms a 3-edge triangle and $M <= 2$ returns a tree). Each non-tree chord $e_"ch" = (u, v)$ defines a unique fundamental cycle $C$ through $T$ with signed indicator vector $c_C in {-1, 0, +1}^(|E|)$.

Along each directed edge $e = (i -> j)$, a 3-tier router selects the cheapest eligible estimator during Phase 1:
- *Tier A (Direct IS / PSIS).* Eligible *only* when both endpoints share the exact same parameter space ($d_(i without j) = 0$ and $d_(j without i) = 0$), pilot $ESS / N >= 0.25$, and Pareto shape $khat < 0.5$ @vehtari2017practical. Restricting Tier A to equal-dimension edges prevents infinite importance-weight variance that would otherwise occur when a source-private Gaussian coordinate is replaced by a heavier-tailed lifted target Student-$t$ pseudo-prior in the numerator ($integral q_t(x)^2 / p_"Gauss"(x | theta_S) dif x = infinity$). Our Pareto shape estimator centers log weights before range checking (ensuring invariance to additive log-density shifts), fits the Zhang-Stephens generalized Pareto profile likelihood at the posterior-mean scale $hat(theta)$ with Vehtari-ArviZ prior shrinkage $(n khat + 5) / (n + 10)$ toward $0.5$, and returns $+infinity$ on any failed fit so the edge escalates safely to Tier B.
- *Tier B (Meng-Wong BAR Bridge).* Default for all lifted edges ($d_(i without j) + d_(j without i) > 0$) and whenever Tier A fails its overlap or $khat$ check. Solves the strictly decreasing log-space Meng-Wong estimating equation $h(r) = (logsumexp_n log f_1(l_(1, n); r) - log N_i) - (logsumexp_n log f_2(l_(2, n); r) - log N_j) = 0$ @meng1996simulating @bennett1976efficient in centered coordinates to residual tolerance $|h(hat(r))| <= 10^(-10)$ on both the fixed-point path (up to 200 iterations) and the bracketed `brentq` fallback; an unconverged BAR solve escalates to Tier C during Phase 1 planning and raises an execution error before GLS reconciliation during Phase 2. Records the sample overlap $hat(I)_(i j) := 1/2 (bar(f)_1 + bar(f)_2)$ (whose population counterpart $I_(i j)^* = EE_1[f_1] = EE_2[f_2]$ lies in $[0, 1]$, though empirical sample overlap can exceed $1$ on degenerate constant-ratio samples).
- *Tier C (Pilot-Tuned Equal-Weight Bidirectional SMC).* Triggered when $hat(I)_(i j) < 0.05$, if BAR fails to converge, or by Phase 1 cycle-closure escalation. Requires at least $N_"avail" >= 2 R$ draws per endpoint ($R = 4$ replicates per direction), splitting the particle budget 50/50 between forward ($i -> j$) and reverse ($j -> i$) replicated geometric SMC bridges using frozen per-coordinate random-walk proposal scales fitted strictly on Phase 1 pilot draws. Each direction pools its $R$ replicate log-estimates via log-mean-exp to form $hat(Delta)_(i -> j)$ and $hat(Delta)_(j -> i)$, with directional variance estimated as the maximum of the ratio-scale delta-method variance and the replicate log-variance divided by $R$ (floored at $10^(-6)$). We combine directions with prespecified equal weights and emit a forward-reverse discrepancy score:
$
  hat(Delta)_e = 1 / 2 (hat(Delta)_(i -> j) - hat(Delta)_(j -> i)), quad
  hat(v)_e = 1 / 4 (hat(v)_(i -> j) + hat(v)_(j -> i)), quad
  z_e^"bi" = (|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)|) / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)).
$ <eq:bi-smc>
We also benchmark inverse-variance weighting ($w_"fwd" = 1 / hat(v)_(i -> j), w_"rev" = 1 / hat(v)_(j -> i)$) in Section 4.3. Because $R = 4$ replicates are small, log-mean-exp is nonlinear, and endpoint draws are reused across incident edges, we treat $z_e^"bi"$ strictly as a heuristic forward-reverse discrepancy diagnostic rather than a calibrated exact Gaussian or Student-$t$ test statistic.

== Generalized DiffNet GLS with Influence-Function Covariance

When posterior draws from vertex $m$ are reused across incident edges, edge estimates are correlated. For each Tier A or Tier B edge $e = (i -> j)$ with finite second moments and i.i.d. endpoint draws of sizes $N_i, N_j$, the estimator admits the first-order asymptotically linear expansion in terms of *population* influence functions $psi^*_(e, i), psi^*_(e, j)$:
$
  hat(Delta)_e - Delta_e = 1 / N_i sum_(n=1)^(N_i) psi^*_(e, i)(theta_(i, n)) + 1 / N_j sum_(n=1)^(N_j) psi^*_(e, j)(theta_(j, n)) + o_p(N^(-1/2)).
$ <eq:if-expansion>
For Tier A Direct IS with unnormalized weight $w(theta) = tilde(P)_j^((i j))(theta) / tilde(P)_i^((i j))(theta)$, the population influence function is $psi^*_(e, i)(theta) = w(theta) / EE_i[w] - 1$ and $psi^*_(e, j) equiv 0$. For Tier B Meng-Wong BAR with $s_1 = N_i / (N_i + N_j)$, $s_2 = N_j / (N_i + N_j)$, $f_1(l; r) = (s_1 e^(r - l) + s_2)^(-1)$, $f_2(l; r) = (s_1 + s_2 e^(l - r))^(-1)$, and population expectation $mu_f = EE_1[f_1(l; Delta_e)] = EE_2[f_2(l; Delta_e)]$, differentiating at the population root $Delta_e$ gives $-g'(Delta_e) = mu_f$ and population influences $psi^*_(e, i)(theta) = +(f_1(l(theta); Delta_e) - mu_f) / mu_f$, $psi^*_(e, j)(theta) = -(f_2(l(theta); Delta_e) - mu_f) / mu_f$.

To estimate the edge covariance matrix, we form the centered *plug-in* empirical influence vectors $hat(psi)_(e, i, n)$ and $hat(psi)_(e, j, n)$ (which sum to zero on the sample): for Tier A, $hat(psi)_(e, i, n) = N_i tilde(w)_(e, n) - 1$ (note that $N_i^(-2) sum_n hat(psi)_(e, i, n)^2 = 1 / ESS_e - 1 / N_i$, whereas our implementation divides by $N_i (N_i - 1)$ and applies a $10^(-6)$ edge variance floor); for Tier B,
$
  hat(psi)_(e, i, n) = +(f_1(l_(1, n); hat(r)) - bar(f)_1) / bar(f)_1, quad
  hat(psi)_(e, j, n) = -(f_2(l_(2, n); hat(r)) - bar(f)_2) / bar(f)_2,
$ <eq:bar-if>
evaluated at the converged BAR root $hat(r)$. Stacking the centered plug-in vectors incident to each vertex $m$ into $hat(Psi)_m in RR^(|E| times N_m)$ yields the lag-zero empirical covariance for i.i.d. draws:
$
  hat(Sigma)_(Delta, "IF") = sum_(m=1)^M 1 / (N_m (N_m - 1)) hat(Psi)_m hat(Psi)_m^top,
$ <eq:edge-cov-iid>
followed by elementwise diagonal maximization against each edge's reported variance $hat(v)_e$ (which incorporates Tier C variance and $10^(-6)$ edge variance floors), a $10^(-8)$ diagonal floor, correlation-preserving shrinkage ($alpha = 0.08$), and ridge jitter ($epsilon = 10^(-8)$):
$
  hat(Sigma)_Delta = (1 - alpha) hat(Sigma)_(Delta, "diag-max") + alpha diag(hat(Sigma)_(Delta, "diag-max")) + epsilon I.
$ <eq:edge-cov>

*Chain-aware covariance for MCMC draws.* When endpoint draws at vertex $m$ come from $C_m$ independent MCMC chains (such as BlackJAX NUTS), flattening chains discards chain boundaries and lag-zero @eq:edge-cov-iid misses cross-lag autocorrelation across incident edges. When chain IDs are supplied, we replace $hat(Psi)_m hat(Psi)_m^top$ with the positive semi-definite within-chain multivariate Bartlett (Newey-West HAC) long-run covariance:
$
  hat(S)_(m, "HAC") = sum_(c=1)^(C_m) ( hat(Psi)_(m, c) hat(Psi)_(m, c)^top + sum_(ell=1)^(B_c) (1 - ell / (B_c + 1)) (hat(Gamma)_(m, c)(ell) + hat(Gamma)_(m, c)(ell)^top) ),
$ <eq:edge-cov-hac>
with bandwidth $B_c = max(1, floor(L_c^(1/3)))$ on chain $c$ of length $L_c$, scaled by $1 / (N_m (N_m - 1))$. Note that Tier C SMC reuses endpoint samples but enters @eq:edge-cov only on the diagonal, ignoring endpoint-induced cross-edge covariance on Tier C edges.

Let $B in RR^(|E| times M)$ be the directed edge-vertex incidence matrix with $B_(e, j) = +1$ and $B_(e, i) = -1$ for $e = (i -> j)$, and let $Omega = Sigma_Delta^(-1)$ (or working precision $hat(Omega) = hat(Sigma)_Delta^(-1)$). Form the *Generalized Graph Laplacian* $L_Omega = B^top Omega B$ and its spectral Moore-Penrose pseudoinverse $L_Omega^+$, checking that its numerical rank equals $M - 1$ (discarding only the zero eigenvalue of $op("span")(bold(1))$ via cutoff $tau_"eig" = max(10^(-12), 10^(-11) lambda_max(L_Omega))$ and flagging ill-conditioning if rank $< M - 1$). Our implementation pins $hat(z)_0 = 0$ for point estimates while returning the centered-gauge working covariance $L_(hat(Omega))^+$: pairwise contrast variances $(e_j - e_i)^top L_(hat(Omega))^+ (e_j - e_i)$ are gauge-invariant, whereas individual pinned node variances require transforming $L_(hat(Omega))^+$ to the pinned gauge.

#theorem(title: "Oracle Generalized DiffNet GLS Optimality and Asymptotic Equivalence")[
  Let $G = (V, E)$ be a fixed connected perturbation graph and suppose $hat(Delta) = B z_"true" + eta$ with $EE[eta] = 0$ and known positive-definite oracle covariance $Cov(eta) = Sigma_Delta succ 0$. Let $Omega = Sigma_Delta^(-1)$ and $L_Omega = B^top Omega B$. Then:
  1. The oracle Generalized DiffNet GLS estimator $hat(z)_"rel"^"GLS" = L_Omega^+ B^top Omega hat(Delta)$ is the unique minimum-variance linear unbiased estimator (BLUE) of every contrast $a^top z_"true"$ ($a^top bold(1) = 0$). Within the Gaussian edge-summary experiment $hat(Delta) tilde.op Normal(B z_"true", Sigma_Delta)$ with parameter-independent covariance $Sigma_Delta$, it attains the Cramér-Rao lower bound $Cov(a^top hat(z)_"rel"^"GLS") = a^top (B^top Sigma_Delta^(-1) B)^+ a$.
  2. For any diagonal precision matrix $W_E = diag(1 / v_e)$, the Diagonal-GLS estimator $hat(z)_"rel"^"diag" = L_(W_E)^+ B^top W_E hat(Delta)$ satisfies $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$ in the Loewner order on $bold(1)^perp$, with strict inequality for at least one contrast whenever $op("im")(Sigma_Delta W_E B)$ is not contained in $op("im")(B)$.
  3. Let $N$ denote the normalizing draw budget (e.g., total endpoint draws with $N_m / N -> rho_m in (0, 1)$, or per-model budget $N_m / N = 1$). Suppose $sqrt(N)(hat(Delta) - B z_"true") ->^d Normal(0, V_Delta)$ with $V_Delta succ 0$. For any consistent plug-in covariance estimator satisfying $N hat(Sigma)_Delta ->^p V_Delta$, the feasible Generalized GLS estimator is asymptotically equivalent to oracle GLS, with limiting law $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$.
]

#proof[
  For any linear unbiased contrast estimator $c^top hat(Delta)$ of $a^top z_"true"$ ($a^top bold(1) = 0$), unbiasedness requires $B^top c = a$. Minimizing $Var(c^top hat(Delta)) = c^top Sigma_Delta c$ subject to $B^top c = a$ yields $Sigma_Delta c = B lambda$, hence $c = Omega B lambda$ and $L_Omega lambda = a$. Since $G$ is connected and $Omega succ 0$, $op("ker")(L_Omega) = op("span")(bold(1))$ and $a perp bold(1)$, giving $lambda = L_Omega^+ a$, $c_* = Omega B L_Omega^+ a$, and variance $a^top L_Omega^+ a$. Under $hat(Delta) tilde Normal(B z_"true", Sigma_Delta)$, the Fisher information on $bold(1)^perp$ is $L_Omega$, establishing the Cramér-Rao bound for that Gaussian edge-summary experiment.

  For Part 2, $c_"diag" = W_E B L_(W_E)^+ a$ satisfies $B^top c_"diag" = a$, so Gauss-Markov optimality implies $c_*^top Sigma_Delta c_* <= c_"diag"^top Sigma_Delta c_"diag"$ for all $a perp bold(1)$, with equality for all $a$ iff $op("im")(Sigma_Delta W_E B) subset.eq op("im")(B)$.

  For Part 3, let $hat(V)_Delta = N hat(Sigma)_Delta ->^p V_Delta succ 0$. The scale factor $N$ cancels in $L_(hat(Omega))^+ B^top hat(Omega) = (B^top hat(V)_Delta^(-1) B)^+ B^top hat(V)_Delta^(-1)$, so the continuous mapping theorem and Slutsky's theorem yield $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$.
]

*Working-covariance vs. oracle-limit scope.* Part 3 establishes the limiting normal law under $N hat(Sigma)_Delta ->^p V_Delta$ (not convergence of finite-sample second moments or an information bound over all estimators based on raw draws). In our implementation, fixed shrinkage ($alpha = 0.08$), fixed jitter ($epsilon = 10^(-8)$), $10^(-6)$ edge variance floors, elementwise diagonal maximization, and finite Tier C replicates mean $N hat(Sigma)_Delta$ does not converge to $V_Delta$ as $N -> infinity$. Consequently, $L_(hat(Omega))^+$ returned to callers is a *working covariance* rather than the exact sampling covariance $A Sigma_Delta A^top$ (where $A = (B^top W B)^+ B^top W$ for working weights $W$). We test empirical contrast coverage and cycle test size directly under both i.i.d. and serially correlated chains in Section 4.2.

Under the Gaussian edge-error null $eta tilde Normal(0, Sigma_Delta)$ with known oracle covariance $Sigma_Delta$, the pure-edge residuals $r = hat(Delta) - B hat(z)_"rel"^"GLS"$ yield $Q_"cycle" = r^top Omega r tilde chi^2_(|E| - M + 1)$. For each fundamental cycle $C$, we define its signed cycle-closure error (*holonomy*) as $c_C^top hat(Delta)$ and its standardized holonomy magnitude as $h_C = (|c_C^top hat(Delta)|) / sqrt(c_C^top hat(Sigma)_Delta c_C)$.

== Exact Profile-GLS Leave-One-Edge-Out Blame Localization

Define the symmetric positive semi-definite residual precision matrix $M_Omega := Omega - Omega B L_Omega^+ B^top Omega$ and precision-weighted residual vector $u := M_Omega hat(Delta) = Omega r$. For any diagonal precision $W_E = diag(1 / hat(v)_e)$, define $H := W_E^(1/2) B L_(W_E)^+ B^top W_E^(1/2)$.

#theorem(title: "Exact Profile-GLS Leave-One-Edge-Out Blame Distribution")[
  Let $G = (V, E)$ be a connected graph with known oracle edge covariance $Sigma_Delta succ 0$ and $Omega = Sigma_Delta^(-1)$. Consider the single-edge additive-bias model $hat(Delta) = B z_"true" + delta e_k + eta$ with $eta tilde Normal(0, Sigma_Delta)$ for a prespecified edge $k in E$. Then:
  1. $(M_Omega)_(k k) > 0$ holds if and only if $G without {k}$ remains connected; hence $(M_Omega)_(k k) > 0$ for every $k in E$ if and only if $G$ is 2-edge-connected.
  2. Whenever $(M_Omega)_(k k) > 0$, profiling out $(z, delta)$ yields the retained marginal precision $Omega_(-k, -k) - Omega_(-k, k) Omega_(k, -k) / Omega_(k k) = (Sigma_(-k, -k))^(-1)$ on $hat(Delta)_(-k)$, the exact profile-GLS shift estimator $hat(delta)_k = (Omega r)_k / (M_Omega)_(k k)$, and deleting edge $k$ (holding $Omega$ fixed) reduces $Q_"cycle"$ by exactly $Q_"cycle" - Q_"cycle"^((-k)) = ((Omega r)_k)^2 / (M_Omega)_(k k)$.
  3. Under $H_0: delta = 0$ for a prespecified edge $k$, $Var(hat(delta)_k) = 1 / (M_Omega)_(k k)$, so the studentized profile-GLS blame score
  $
    t_k^"blame" := (|hat(delta)_k|) / sqrt(Var(hat(delta)_k)) = (|(Omega r)_k|) / sqrt((M_Omega)_(k k))
  $
  follows $|Normal(0, 1)|$, and reduces identically to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E = diag(1 / hat(v)_e)$.
]

#proof[
  Since $M_Omega B = 0$ and $M_Omega Sigma_Delta M_Omega = M_Omega$, we have $(M_Omega)_(k k) = 0$ iff $e_k in op("im")(B)$, which holds iff $k$ is a cut-edge (bridge). Profiling out $z$ in $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ gives $(hat(Delta) - delta e_k)^top M_Omega (hat(Delta) - delta e_k) = Q_"cycle" - 2 delta u_k + delta^2 (M_Omega)_(k k)$, yielding $hat(delta)_k = u_k / (M_Omega)_(k k)$ and $Q_"cycle"^((-k)) = Q_"cycle" - u_k^2 / (M_Omega)_(k k)$ @cook1977detection @belsley1980regression, while minimizing over $delta$ first yields the Schur-complement precision $(Sigma_(-k, -k))^(-1)$. Under $H_0$, $u = M_Omega eta$ has $Cov(u) = M_Omega$, giving $t_k^"blame" tilde |Normal(0, 1)|$, which simplifies to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E$.
]

*Structural equivalence classes and post-selection scope.* For any fundamental cycle basis $C in {-1, 0, +1}^(b times |E|)$ in row form, $M_Omega = C^top (C Sigma_Delta C^top)^(-1) C$. Consequently, any two edges $e_1, e_2$ whose columns in $C$ are identical up to sign ($c_(:, e_1) = plus.minus c_(:, e_2)$, i.e., a 2-edge cut) have the *exact same* absolute standardized blame $|t_(e_1)^"blame"| = |t_(e_2)^"blame"|$ for *every* positive-definite covariance $Sigma_Delta$ and every fault magnitude. Such structural ties occur even inside multicycle graphs and cannot be broken by full-covariance GLS alone (any apparent difference is floating-point noise). We therefore compute structural equivalence classes from $C$, apply a prespecified numerical tie tolerance ($10^(-8)$), report unique-hit, tied-hit, and shortlist-inclusion rates separately, and expand the top-3 on-demand directional audit to include any edges tied at the rank-3 boundary. When combining $t_k^"blame"$ with a directional discrepancy score $z_k^"bi"$ via $S_k = (t_k^"blame")^2 + (z_k^"bi")^2$ and $z_k^"comb" = Phi^(-1)(1 - 1/2 exp(-S_k / 2))$, we treat $z_k^"comb"$ strictly as an unadjusted ranking score rather than a calibrated exact $chi^2_2$ test.

== Two-Phase Holonomy Refinement and Incremental Online Attachment

Inspecting $h_C$ and $t_e^"blame"$ and re-running flagged edges within the final estimate introduces selective-inference bias @taylor2015statistical. We enforce a strict two-phase random-key contract (Algorithm 1), freezing all edge tiers, pseudo-priors, pilot-fitted SMC proposal scales, and the bidirectional Tier C flag inside the immutable plan $Pi$, and computing all plan diagnostics (`plan_max_holonomy`, `refine_rounds_used`) strictly from Phase 1 pilot estimates.

#algorithm(title: "Two-Phase Generalized Cycle-Closure Perturbation Graph")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase 1 pilot draws (key $kappa_"plan"$), independent Phase 2 execution draws (key $kappa_"exec" perp kappa_"plan"$), holonomy threshold $tau_"hol" = 3.0$, max refinement rounds $K_"ref" = 3$, mixture count $C >= 1$.
  1. *Phase 1 (Planning, $kappa_"plan"$ only):* Compute shared-coordinate Bhattacharyya costs @eq:edge-cost and build 2-edge-connected graph $G = (V, E)$ with fundamental cycles ${C_1, dots, C_b}$.
  2. For each edge $e = (i -> j)$, fit conditional Student-$t_5$ pseudo-priors @eq:cond-student-t (or @eq:cond-mix-t when $C > 1$) and frozen SMC proposal scales from pilot draws. Route to Tier A only if $d_(i without j) = d_(j without i) = 0$, $ESS / N >= 0.25$, and $khat < 0.5$; else Tier B BAR (converged to $10^(-10)$) if $hat(I)_(i j) >= 0.05$; else Bidirectional Tier C SMC.
  3. Solve Generalized GLS on pilot estimates. While $max_C h_C > tau_"hol"$ or $max_e z_e^"bi" > tau_"hol"$ (up to $K_"ref"$ rounds), select $e^* = op("arg max")_e z_e^"comb"$, upgrade its tier, re-estimate $e^*$ on pilot draws using $kappa_"plan"$, and re-solve. Freeze plan $Pi = (G, {q_e}, {"tier"_e})$ together with its final pilot-only diagnostics and cached pilot estimates.
  4. *Phase 2 (Execution, $kappa_"exec"$ only):* Execute every edge in the frozen plan $Pi$ once using fresh Phase 2 draws and independent subkeys, assemble $hat(Sigma)_Delta$ (using @eq:edge-cov-hac when chain IDs are present), solve $L_(hat(Omega))^+ B^top hat(Omega) hat(Delta)$, and return $hat(z)_"rel"^"GLS"$, $L_(hat(Omega))^+$, and execution diagnostics.
]

#theorem(title: "Asymptotic Zero Adaptive-Bias Leakage for a Fixed Frozen Plan")[
  Let $Pi = cal(A)(kappa_"plan")$ be any static graph topology, conditional pseudo-prior family, and edge-tier assignment produced once from Phase 1 pilot draws and held fixed as the Phase 2 execution draw budget $N -> infinity$. Suppose Phase 2 draws and subkeys ($kappa_"exec"$) are statistically independent of Phase 1 pilot draws and subkeys ($kappa_"plan"$), that conditional on $Pi$ each Phase 2 edge estimator is consistent ($hat(Delta)_e^((2)) ->^p Delta_e$, requiring $R -> infinity$ or increasing particles on Tier C edges), and that $N^(-1) hat(Omega)^((2)) ->^p Omega_"lim"(Pi) succ 0$. Then $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$, avoiding any selective-inference leakage from reusing Phase 2 execution draws for plan selection or refinement.
]

#proof[
  Because $Pi$ depends only on Phase 1 pilot draws and $kappa_"plan"$, independence of Phase 2 draws and $kappa_"exec"$ leaves the conditional distribution of Phase 2 estimates unchanged. By Theorem 1, every lifted edge in $Pi$ preserves $Delta_e = log(Z_j / Z_i)$. Conditional on $Pi$, $hat(Delta)^((2)) ->^p B z_"true"$ and $N^(-1) hat(Omega)^((2)) ->^p Omega_"lim"(Pi) succ 0$; cancelling $N$ in $L_(hat(Omega))^+ B^top hat(Omega)$ and applying the continuous mapping theorem gives $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$.
]

*Growing-pilot and online scope.* Theorem 4 holds for a fixed random plan as execution $N -> infinity$; when the pilot size and fitted proposals grow with $N$, consistency requires joint convergence or uniform control along the selected plan sequence. In incremental online attachment ($M -> M + 1$), we store cached Phase 1 pilot estimates separately from Phase 2 execution estimates: selecting the $k in {2, 3}$ closest Bhattacharyya neighbors ($O(M log M)$ sorting) appends $k$ new edges $e_r = (u_r -> M + 1)$ and $k - 1 >= 1$ new cycles $C_r = P(u_1 -> u_r) + e_r - e_1$ (independent modulo the old cycle space because each uses its own new edge besides $e_1$, though not necessarily fundamental relative to the original spanning tree). New-edge tier routing and holonomy refinement read only cached Phase 1 pilot estimates (preserving complete invariance of all frozen plan fields to perturbations of cached Phase 2 execution estimates), and consistency additionally requires that the sequential model-arrival rule does not depend on previous Phase 2 execution outputs.

= Empirical Evaluation

== Experimental Setup

We evaluate our `float64` JAX implementation on a 16-model Bayesian hierarchical regression family ($M = 16$, $binom(16, 2) = 120$ pairwise log-Bayes factors) with exact analytical log-evidences (`code/python/run_bench.py:135-184`). Every model combines a shared 10-dimensional curved non-Gaussian latent block $u in RR^10$ (five coupled Rosenbrock pairs with $b = 6.0$, exact $log Z_u = 0$) with $N_"obs" = 120$ linear regression observations ($sigma_y = 0.85$) across nested main effects, pairwise interactions, quadratic basis terms, and varying priors ($d_m in [11, 17]$). Posterior model probabilities use a uniform model prior $P(M_m) = 1 / M$, with $op("TVD")(hat(p), p) = 1/2 sum_(m=1)^M |hat(p)_m - p_m|$.

*Benchmark properties and controls.* In the main 16-model fixture, $u$ is independent of $(beta, y)$ so its log-density cancels identically on FEP edges, and exact i.i.d. endpoint draws (pilot size $max(192, N / 2)$, execution size $N$) are supplied to graph and bridge methods without counting MCMC sampling cost. To test both boundaries of this fixture, we include: (a) a *Factored Independent Bridge* baseline that analytically removes the known normalized 10D block $u$, and (b) a separate 6-model *Coupled-Nuisance Control* where $u$ is conditionally coupled to $beta$ (shifting even Rosenbrock coordinates by $0.35 bar(beta)$ with conditional density $p(u | beta)$ integrating to $1$ at every $beta$, yielding a dependent joint density in the original coordinates with unchanged exact evidence $Z_("reg", m)$) compared against full-dimensional Gaussian independent bridge sampling.

We sweep $N in {256, 512, 1024}$ across *20 independent random seeds* (60 runs, 1,500 cyclic edge executions) comparing six methods (@tab:bench): (1) *FEP Graph (Gen. GLS)* ($|E| = 25$ edges, 10 cycles, working precision $hat(Sigma)_Delta^(-1)$); (2) *FEP Graph (Diag. GLS)* (paired ablation on the exact same edges, reporting its own Laplacian solve time); (3) *Spanning-Tree Graph* ($|E| = 15$ edges, 0 cycles); (4) *Independent Bridge Sampling* (plain Gaussian proposal matched to cyclic FEP evals); (5) *Factored Indep. Bridge* (plain Gaussian proposal on $beta$ alone); and (6) *Independent Tempered SMC* (24 power-spaced temperatures, 4 MH moves, Gaussian reference on $u$ with alternating means $(1, 2)$ and SDs $(1.5, 2.5)$, minimum 64 particles/model). Across all 1,500 cyclic edge executions in @tab:bench, `234` routed to Tier A (100% equal-dimension $d_(i without j) = d_(j without i) = 0$; zero infinite-variance lifted edges), `1,266` to Tier B (100% converged to $|h(hat(r))| <= 10^(-10)$), and `0` to Tier C.

== Multi-Model Accuracy, Controls, and Uncertainty Calibration

#figure(
  image("../results/figures/fig1_rmse_vs_budget.svg", width: 95%),
  caption: [Pairwise log-Bayes factor RMSE (log scale) vs. total log-density evaluations across 120 pairs of the 16-model family (mean $plus.minus$ cross-seed SD over 20 seeds; lower log-scale error bars clipped at $10^(-4)$).],
) <fig:rmse>

#figure(
  image("../results/figures/fig2_posterior_tvd.svg", width: 95%),
  caption: [Posterior model probability TVD (log scale) under a uniform model prior across draw budgets $N in {256, 512, 1024}$ (mean $plus.minus$ cross-seed SD over 20 seeds; lower bars clipped at $3 times 10^(-4)$).],
) <fig:tvd>

#figure(
  include "../results/tables/tab1_benchmark.typ",
  caption: [Multi-model Bayesian evidence benchmark on the 16-model family (120 pairwise log-BFs; mean $plus.minus$ cross-seed SD over 20 seeds). `Diag. GLS` reports its own Laplacian solve time (`0.001` s) on the shared edge estimates; `Gen. GLS` at $N = 256$ includes first-call JAX JIT compilation on seed 0.],
) <tab:bench>

@fig:rmse, @fig:tvd, and @tab:bench summarize the 20-seed benchmark. At $N = 1024$ ($141,312$ evals), Generalized GLS achieves a pairwise log-BF RMSE of $0.0238 plus.minus 0.0104$ nats and TVD of $0.0020$, versus $0.1476 plus.minus 0.0287$ nats (6.2x worse) and TVD $0.0294$ (14.39x worse on unrounded means; 14.03x to 14.39x across budgets) for plain Gaussian Independent Bridge Sampling, and $57.44 plus.minus 12.03$ nats for from-scratch Independent Tempered SMC. Adding 10 cycle chords over the Spanning-Tree ablation ($82,944$ evals at $N = 1024$) reduces RMSE by 40% at $N = 256$ ($0.0856 -> 0.0516$), 26% at $N = 512$ ($0.0548 -> 0.0403$), and 30% at $N = 1024$ ($0.0340 -> 0.0238$), and cuts TVD by 2.61x to 3.05x.

*Paired Generalized GLS vs. Diagonal GLS (20 seeds).* Across all 20 seeds, paired RMSE differences (mean $plus.minus$ SE, `Gen. GLS - Diag. GLS`) are small and statistically indistinguishable from zero: $+0.0006 plus.minus 0.0007$ at $N = 256$, $+0.0010 plus.minus 0.0010$ at $N = 512$, and $+0.0005 plus.minus 0.0004$ at $N = 1024$ (`9/20` wins each). On TVD, Generalized GLS wins `17/20` seeds at $N = 256$ (paired mean $plus.minus$ SE: $-0.00075 plus.minus 0.00035$) and `11/20` at $N = 512$ and $1024$, and moves observed mean $Q / "df"$ closer to $1.0$ across all three budgets (`1.03` vs. `0.86`, `0.86` vs. `0.73`, `0.78` vs. `0.68`).

*Factored-block and coupled-nuisance controls.* When the normalized 10D Rosenbrock block is known to be separable and factored out analytically (`Factored Indep. Bridge`), independent bridge sampling on $beta$ alone achieves $0.0038 plus.minus 0.0008$ nats at $N = 1024$ (outperforming graph bridges because each model integrates only a low-dimensional Gaussian regression posterior). However, on our 6-model *Coupled-Nuisance Control* (12 seeds, $N = 512$, $27,648$ evals) where the 10D Rosenbrock block is conditionally coupled to $beta$ in the joint density ($p(u | beta)$ integrating to $1$ at every $beta$), the FEP graph achieves RMSE $0.0460 plus.minus 0.0196$ nats (TVD $0.0019$) versus $0.2045 plus.minus 0.0539$ nats (TVD $0.0224$) for matched-budget full-dimensional Gaussian Independent Bridge Sampling, a *4.44x* RMSE and *11.6x* TVD reduction.

*Uncertainty calibration under i.i.d. vs. autocorrelated chains.* Across 40 independent 6-model graphs ($N = 512$, $"df" = 4$), lag-zero Generalized GLS under i.i.d. draws achieves *95.0%* nominal 95% contrast coverage, mean $Q / "df" = 0.82 plus.minus 0.64$, and empirical $alpha = 0.05$ cycle test size *5.0%*. Under 4 stationary AR(1) chains with lag-1 autocorrelation $rho = 0.70$, lag-zero covariance collapses to *72.8%* contrast coverage, mean $Q / "df" = 4.15 plus.minus 3.16$, and *62.5%* cycle rejection; enabling our within-chain Bartlett HAC covariance @eq:edge-cov-hac recovers *89.5%* contrast coverage, lowers mean $Q / "df"$ to $1.43 plus.minus 1.07$, and reduces cycle rejection to *15.0%*.

== Bidirectional Tier C SMC: RMSE Reduction and Discrepancy Alarms

We evaluate Tier C SMC under matched compute ($50,176$ evaluations) across 12 independent seeds with proposal scales fitted strictly on Phase 1 pilot draws on two edges: a hard prior-shifted edge (`M15_wide_int` $->$ `M16_shifted_prior`, $Delta = -52.59$ nats) and a clean overlapped edge (`M03_x1_x2` $->$ `M06_x12_int`). We compare Unidirectional (100% forward), Bidirectional Equal-Weight @eq:bi-smc, and Bidirectional Inverse-Variance Weighting (IVW).

#figure(
  image("../results/figures/fig4_bidirectional_tier_c.svg", width: 92%),
  caption: [Matched-budget ($50,176$ evals, 12 seeds, pilot-tuned proposal scales) absolute log-BF error of Unidirectional, Bidirectional IVW, and Bidirectional Equal-Weight Tier C SMC on `M15_wide_int` $->$ `M16_shifted_prior`.],
) <fig:tierc>

#figure(
  include "../results/tables/tab3_tier_c_bidirectional.typ",
  caption: [Matched-budget comparison of Unidirectional, Bidirectional Equal-Weight, and Bidirectional IVW Tier C SMC (12 seeds per regime, pilot-tuned scales), reporting mean signed bias, cross-seed SD, and RMSE separately.],
) <tab:tierc>

@fig:tierc and @tab:tierc demonstrate why prespecified equal weighting is superior to estimated inverse-variance weighting on hard bridges. On the hard prior-shifted edge, one-way annealing suffers severe directional lag (bias $-5.38$, SD $1.51$, RMSE $5.57$ nats). Equal-weight bidirectional pooling cuts RMSE by *86%* to $0.77$ nats (bias $+0.41$, SD $0.69$), whereas estimated IVW weights yield RMSE $3.23$ nats (bias $+2.54$, SD $2.09$, increasing cross-seed SD relative to unidirectional). The discrepancy score $z_e^"bi"$ flags 12/12 hard runs (median $9.13$). On the clean overlapped edge, equal-weight pooling slightly raises RMSE ($0.0347 -> 0.0388$ nats; IVW $0.0437$) with median $z_e^"bi" = 0.44$ and 0/12 false alarms (one-sided 95% Clopper-Pearson upper bound of 22.1%).

== Tie-Aware Fault Localization and Blinded Upstream Controls

On a 29-edge, 14-cycle graph ($N = 512$), we first run 60 paired single-edge injection trials ($delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats across 12 clean executions) with explicit structural-tie accounting (`tie_tol = 10^(-8)`) and a genuinely on-demand directional audit (computed only for top-3 LOEO suspects, expanding across any boundary tie at rank 3, when $max_C h_C > 3.0$). Computing equivalence classes from the cycle matrix $C$ reveals *21 equivalence classes*, with *12 of the 29 edges lying in 4 multi-edge structural tie classes* (of sizes 2, 2, 3, and 5).

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 95%),
  caption: [Tie-aware Top-1 localization rates (`tie_tol = 10^(-8)`) in the controlled single-edge injected-bias stress test on the 29-edge, 14-cycle graph (12 paired trials per bias level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Tie-aware single-edge injected-bias stress test on the 29-edge, 14-cycle graph (12 paired trials per bias level; spanning-tree alarm is 0% by construction). `Audit Evals` reports actual on-demand directional IS evaluations per trial.],
) <tab:fault>

@fig:blame and @tab:fault clarify two points. First, once structural ties are handled at $10^(-8)$ tolerance, *Diagonal-GLS LOEO and Generalized GLS LOEO have identical localization accuracy* at every magnitude: on $delta >= 1.0$ nat (36 trials), both achieve *63.9% unique Top-1* (23/36), *100.0% tied Top-1* (36/36), and *100.0% shortlist inclusion* (36/36). Neither covariance choice can break structural 2-edge-cut ties without an external edge measurement. Second, our genuinely on-demand directional audit evaluates an average of $3.38$ edges ($6,928$ density calls per triggered execution, vs. $59,392$ to audit all 29 edges), breaking every structural tie under the one-way injection model to reach *100.0% unique Top-1* (36/36) on $delta >= 1.0$ nat and *95.8%* (46/48) across all corruptions ($delta >= 0.5$ nats).

*Blinded upstream controls on fresh runs.* Because the paired stress test injects a known forward shift on reused executions, we also run three independent blinded controls strictly through the same frozen edge executor: (i) across *24 independent clean executions*, `3/24` (12.5%) trigger $max_C h_C > 3.0$, reflecting unadjusted multiple testing across 14 cycles; (ii) across *12 blinded single-edge upstream corruptions* (supplying intercept-shifted source draws $+1.25$ on one randomly selected edge only, with the audit running blindly on the actual draws), `10/12` (83.3%) trigger an alarm, achieving *80.0%* (8/10) detected-trial unique Top-1 and *66.7%* (8/12) unconditional unique Top-1; and (iii) across *12 blinded shared-vertex corruptions* (shifting `M05_all_lin`'s shared slope $b_(x_1)$ by $+0.65$), `12/12` (100%) trigger an alarm because incident edges respond asymmetrically, whereas any coherent vertex shift $B b$ remains structurally invisible ($c_C^top B b = 0$).

== Multimodal Conditional Pseudo-Priors and Single-Mode Pilot Failure Mode

We test `ConditionalMixStudentT` (@eq:cond-mix-t) against unimodal `ConditionalPseudoPrior` (@eq:cond-student-t) on an analytically exact pair extending `M03_x1_x2` ($d = 13$) with a 2D sign-unidentified private block $eta = (eta_1, eta_2)$ coupled linearly to $(b_(x_1), b_(x_2))$ ($sigma_eta = 0.28$, $Delta_"true" = +2.35$ nats) across mode half-separations $s in {1.2, 2.0, 3.0}$ (8 seeds, $N = 512$, converged BAR).

#figure(
  image("../results/figures/fig5_bimodal_ablation.svg", width: 96%),
  caption: [Bimodal private-parameter edge ablation (8 seeds per regime, $N = 512$, both modes present in pilot): BAR overlap $hat(I)_(i j)$ (left) and log-BF RMSE (right) for unimodal Student-$t$ vs. $C = 2$ `ConditionalMixStudentT`.],
) <fig:bimodal>

#figure(
  include "../results/tables/tab4_bimodal_ablation.typ",
  caption: [Unimodal `ConditionalPseudoPrior` vs. $C = 2$ `ConditionalMixStudentT` on a bimodal private-parameter edge ($Delta_"true" = +2.35$ nats, $N = 512$, 8 seeds per separation, both modes sampled in pilot).],
) <tab:bimodal>

When both modes appear in the pilot draws (@fig:bimodal and @tab:bimodal), `ConditionalMixStudentT` ($C = 2$) keeps BAR overlap above $0.91$ across all separations (1.95x to 3.66x higher than unimodal) and cuts log-BF RMSE by 3.25x to 4.53x ($0.0167$ to $0.0218$ nats vs. $0.0708$ to $0.0918$ nats).

*Single-mode pilot failure mode.* To test what happens when an upstream pilot misses a mode, we repeat $s = 3.0$ ($30.3 sigma$, 8 seeds) with pilot draws restricted to the $+s$ mode while execution draws cover both modes. Under forced Tier B BAR execution (without invoking pilot routing), because half the execution draws still overlap $+s$, mean execution BAR overlap remains $0.625$ (unimodal) and $0.609$ (mixture), with `0/8` executions crossing the $0.05$ overlap threshold. Neither proposal recovers the missing mode: unimodal yields RMSE $0.0604$ (bias $+0.0305$) and $C = 2$ mixture yields RMSE $0.0734$ (bias $+0.0394$). Thus `ConditionalMixStudentT` accelerates bridges only when pilot draws populate the modes; it is not an automatic mode-discovery mechanism.

== Incremental Online Model Attachment ($M = 12 -> 16$ Hot-Reload)

Starting from a cached 12-model graph ($N = 512$, 3 seeds), we sequentially attach `M13_tight_lin` through `M16_shifted_prior` using our strictly pilot-only plan metadata (`k = 3` neighbors per step), comparing against Full Graph Rebuild, matched-budget Independent Bridge Sampling (whose excluded 12-model starting fit used $4,096$ proposal and $512$ posterior draws per model), and a *Matched-Topology Fresh Replay* at $M = 16$ that holds the frozen 31-edge plan and endpoint draws fixed while drawing fresh edge randomness.

#figure(
  image("../results/figures/fig6_incremental_attachment.svg", width: 96%),
  caption: [Sequential online model attachment ($M = 12 -> 16$, $N = 512$, 3 seeds): cumulative attachment-step evaluations excluding the cached $M = 12$ base build (left) and pairwise log-BF RMSE (right).],
) <fig:inc>

#figure(
  include "../results/tables/tab5_incremental_attachment.typ",
  caption: [Sequential $M = 12 -> 16$ incremental hot-reload ($k = 3$) vs. full graph rebuild, matched-budget independent bridge sampling (excluded 12-model base fit: $4,096$ proposal and $512$ posterior draws per model), and `M = 16 (31e)` Matched-Topology Fresh Replay (same frozen 31-edge plan and endpoint draws with fresh edge randomness; $N = 512$, mean over 3 seeds; `Cum. Evals` excludes the cached $M = 12$ base graph).],
) <tab:inc>

@fig:inc and @tab:inc show that Incremental Hot-Reload uses $30,720$ cumulative attachment evaluations versus $259,584$ for Full Graph Rebuild, an *8.45x* reduction (excluding the cached 12-model base build; average step wall time $0.09$ s vs. $0.57$ s, with global GLS reconciliation taking milliseconds). At $M = 16$, Incremental Hot-Reload (31 edges) achieves RMSE $0.0197 plus.minus 0.0087$ nats, Matched-Topology Fresh Replay on the identical frozen 31-edge plan and endpoint draws with fresh edge randomness achieves $0.0232 plus.minus 0.0083$ nats ($59,392$ fresh execution evals), and Full Graph Rebuild (25 edges) achieves $0.0334 plus.minus 0.0194$ nats.

== Real-Data Validation on `posteriordb` Against Independent References and BlackJAX SMC

We build a 6-model non-conjugate regression family ($binom(6, 2) = 15$ pairwise log-BFs) on `posteriordb` `sblrc-blr` ($N_"obs" = 100$, five correlated predictors), crossing three predictor subsets (${1,2,3,4}$, ${1,2,3,5}$, ${1,2,3}$) with Gaussian and variance-matched Student-$t_(nu=4)$ likelihoods under `sblrc-blr` priors ($beta_j tilde Normal(0, 10^2)$, $sigma tilde Normal_+(0, 10^2)$). To test accuracy directly, we compute reproducible independent reference log-evidences: analytic $beta$-marginalization plus 1D adaptive quadrature in $log sigma in [-20, 20]$ for Gaussian models (`M1`: $-673.47580$, `M3`: $-666.71454$, `M5`: $-673.74801$), and 8 scrambled Sobol sequences ($32,768$ points each) with a mode-centered multivariate $t_7$ proposal for Student-$t_4$ models (`M2`: $-676.14228$, `M4`: $-672.98448$, `M6`: $-676.92260$, between-scramble numerical SEs $0.00008$ to $0.00013$ nat; these numerical SEs do not bound systematic integration error).

Across 3 independent replicates, we compare FEP Graph (`|E| = 9`, 4 cycles, using 12 batched BlackJAX NUTS chains partitioned into 3 replicates of 2 pilot + 2 execution chains, pooled $max hat(R) = 1.0014$, 0 sampling divergences) under chain-aware Bartlett HAC, lag-zero IF, and Diagonal GLS against independent BlackJAX Adaptive Tempered SMC @zhou2016toward (512 particles, target ESS $0.75$, $Normal(0, 3^2)$ reference, covariance-tuned RMH with 8 inner steps, averaging $29.7$ temperatures; we assert finite log-evidence and terminal $beta = 1.0$ on all 18 runs).

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Non-conjugate 6-model validation on `posteriordb` `sblrc-blr` (15 pairwise log-BFs, 3 replicates) against independent quadrature/Sobol references. `Scalar Calls` reports bridge log-density calls for FEP (`39,936`) and logical target calls for SMC (`1,002,496`, 11 calls/particle/step including the adaptive ESS pass). Separately, batched 12-chain NUTS uses `54,473` warmup and `37,295` sampling gradient steps per replicate (`5.37` s amortized wall time). `Steady (s)` reports post-JIT steady-state graph/SMC wall time (cold rep 0: `5.99` s FEP graph vs. `9.47` s SMC).],
) <tab:sota>

@tab:sota provides direct accuracy evidence on real data. Against the independent references, FEP Graph (Gen. GLS, HAC) achieves a per-replicate 15-contrast RMSE of $0.0415 plus.minus 0.0053$ nats and a 3-replicate mean-vector RMSE of $0.0205$ nats (`0.0194` lag-0, `0.0198` diagonal), compared to $0.5533 plus.minus 0.3090$ nats per replicate and $0.3383$ nats mean-vector RMSE for BlackJAX Adaptive SMC. Across 3 replicates, HAC Gen. GLS has 13.9x lower replicate SD (`0.0445` vs. `0.6190` nats). Observed mean $Q / "df"$ values are $0.90$ (HAC), $1.05$ (lag-0), and $0.50$ (diagonal), though 3 graphs alone cannot establish calibration. Separating compute units cleanly: FEP requires `39,936` scalar bridge calls (`1.01` s steady-state post-JIT) on top of `54,473` warmup and `37,295` post-warmup NUTS gradient steps (`5.37` s amortized from the 12-chain batched run), whereas standalone vectorized RMH SMC uses `1,002,496` logical scalar target calls in `0.58` s steady-state post-JIT (`9.47` s cold rep 0). Thus, when NUTS draws are already computed for parameter inference, the FEP graph delivers high-accuracy Bayes factors and cycle checks in about one second of steady-state CPU time.

= Discussion and Limitations

Four practical limitations remain. First, `ConditionalMixStudentT` ($C = 2$) uses a user-selected component count and constant mixture weights; as our single-mode pilot control confirms, it cannot discover modes absent from pilot draws, and strongly $theta_S$-dependent mode weights require more flexible conditional proposals or Tier C SMC.

Second, while our within-chain Bartlett HAC covariance @eq:edge-cov-hac substantially restores contrast coverage and cycle test size under AR(1) chains (`72.8% -> 89.5%` coverage, `62.5% -> 15.0%` rejection), fixed shrinkage ($alpha = 0.08$), fixed variance floors, and finite Tier C replicate counts keep $L_(hat(Omega))^+$ a regularized working covariance rather than an exact oracle-limit estimator.

Third, cycle-closure diagnostics have two structural limits: (i) coherent vertex-level bias $B b$ has identically zero cycle sum ($c_C^top B b = 0$), and (ii) edges in the same structural equivalence class of $C$ tie identically under LOEO for any covariance, requiring on-demand per-edge audits (and graph-wise multiple-testing calibration beyond unadjusted $tau_"hol" = 3.0$).

Fourth, our `posteriordb` comparison uses 3 replicates and RMH-rejuvenated SMC rather than HMC-rejuvenated SMC, and incremental attachment caches per-node draws and influence vectors in memory ($O(|E| N)$ floats), which will require pruning in very long discovery loops.

= Conclusion

FEP-style cycle-closure perturbation graphs bring shared-structure variance cancellation and ground-truth-free cycle diagnostics to multi-model Bayesian inference. Combining exact unimodal and multimodal (`ConditionalMixStudentT`) conditional Student-$t$ dimension-lifting bridges, equal-dimension Tier A eligibility with shift-invariant PSIS diagnostics, converged Meng-Wong BAR bridges, pilot-tuned equal-weight bidirectional Tier C SMC, chain-aware Bartlett HAC Generalized DiffNet GLS with precision $hat(Sigma)_Delta^(-1)$, tie-aware profile-GLS LOEO blame scoring, and strict two-phase planning-execution separation with pilot-only plan metadata yields strong accuracy gains on both coupled synthetic and real non-conjugate `posteriordb` families while clarifying exact theoretical and diagnostic boundaries.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
