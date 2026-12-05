#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference",
  subtitle: "Dimension-Lifted Edge Bridges, Graph Laplacian Reconciliation, and Self-Auditing Holonomy Refinement",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Probabilistic Inference Suite (Project #110)",
    ),
  ),
  venue: "Working Preprint",
  keywords: (
    "Bayesian model selection",
    "Bayes factors",
    "bridge sampling",
    "cycle closure",
    "graph Laplacian",
    "free energy perturbation",
    "leave-one-edge-out diagnostics",
  ),
  bib-path: "/06-fep-model-graph/manuscript/references.bib",
)

= Introduction

Bayesian model discovery increasingly operates over families of competing probabilistic programs rather than isolated models @box1976science @blei2014build @gelman2020bayesian. Recent automated discovery systems propose dozens of candidate models in parallel that vary across covariates, interaction terms, prior shrinkage scales, and structural assumptions @gandhi2025boxinggym @murphy2026model @yuh2026bayesian. Comparing $M$ candidate models ${M_1, dots, M_M}$ with unnormalized posteriors $ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m)$ on parameter spaces $Theta_m tilde.equiv RR^(d_m)$ requires accurate estimates of all $binom(M, 2)$ pairwise log-Bayes factors $Delta_(i j) = log(Z_j / Z_i)$, where $Z_m = integral_(Theta_m) ptilde_m(theta_m) dif theta_m$, and posterior model probabilities $P(M_m | y) prop Z_m P(M_m)$.

Standard Bayesian workflows estimate each $log Z_m$ independently using bridge sampling against a Gaussian proposal @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered Sequential Monte Carlo (SMC) @zhou2016toward. Independent estimation has two structural weaknesses. First, when competing models share high-dimensional non-Gaussian nuisance structure (such as hierarchical random effects or curved latent geometries), independent estimators pay the normalizing-constant variance of that shared block $M$ separate times. Second, independent runs offer no cross-model consistency check: if a sampler drops a posterior mode or suffers proposal mismatch on model $M_m$, the resulting bias in $log Zhat_m$ goes undetected.

Computational chemistry solved an analogous multi-state evidence problem using relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar. In ligand-binding FEP, molecules form vertices of a sparse perturbation graph, alchemical bridges estimate pairwise free-energy differences $Delta Delta G_(i j)$, and closed cycles enforce thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). However, chemistry FEP operates on fixed-dimensional molecular Hamiltonians in a shared coordinate space. Lifting this architecture to general Bayesian model selection requires solving four problems that do not arise in molecular physics:

1. *Varying-dimension and non-nested parameter spaces.* Distinct probabilistic programs have different parameter sets and dimensions ($d_i != d_j$). Any pairwise bridge must reconcile heterogeneous vertex parameter spaces without hand-crafted Reversible Jump bijections @green1995reversible.
2. *Adaptive local difficulty across edges.* Some model pairs differ by a mild prior change where one-way importance sampling suffices, whereas others introduce correlated covariates or shifted priors that require Meng-Wong bridge sampling or model-tempering SMC.
3. *Fault localization under asymmetric pseudo-prior failure.* When a single edge drops a mode, every cycle containing that edge displays non-zero holonomy. Global least squares alone smears the discrepancy across neighbors instead of identifying the broken edge.
4. *Post-selection bias from adaptive refinement.* Inspecting cycle residuals and selectively re-running discrepant edges during final estimation conditions the output on observed Monte Carlo noise @taylor2015statistical.

We resolve all four problems in a unified framework, *Sheaf Model Selection* (FEP-style cycle-closure perturbation graphs). Given $M$ candidate models and cheap pilot draws, we partition each edge's parameters into shared and private blocks and lift both endpoints onto a common product space using frozen conditional Multivariate Student-$t$ pseudo-priors. We prove via Fubini's theorem that this lifting preserves exact marginal likelihood ratios for arbitrary pseudo-prior approximation error. We assemble a sparse 2-edge-connected perturbation graph ($|E| in [1.5 M, 2 M]$) using shared-coordinate Bhattacharyya distances, route each edge across a 3-tier estimator hierarchy, and reconcile all pairwise log-Bayes factors through the Moore-Penrose pseudoinverse of the weighted graph Laplacian. Using the Sherman-Morrison identity, we derive exact closed-form leave-one-edge-out (LOEO) blame $z$-scores that localize single-edge mode drops, and we enforce a strict two-phase (`plan_key` / `exec_key`) contract that eliminates adaptive-bias leakage.

On a 16-model hierarchical regression family with a shared 10-dimensional non-Gaussian Rosenbrock latent block and exact analytical log-evidences, our method reduces pairwise log-Bayes factor RMSE by 8.2x and posterior model probability TVD by 21x relative to matched-budget independent bridge sampling, and reduces RMSE by 36% relative to a spanning-tree ablation. Under synthetic silent mode-drop corruptions, the 2-edge-connected graph achieves 100% alarm recall at a 0% null false-positive rate (versus 0% recall for a spanning tree) and 75.0% Top-1 (86.1% Top-2) exact LOEO blame localization precision on corruptions of at least 1 nat.

= Related Work and Novelty Boundaries

== Marginal Likelihood and Pairwise Model Bridges

Meng and Wong @meng1996simulating introduced asymptotically optimal bridge sampling for estimating normalizing-constant ratios, and Gelman and Meng @gelman1998simulating unified importance, bridge, and path sampling along continuous families of intermediate densities. Gronau, Singmann, and Wagenmakers @gronau2020bridgesampling popularized single-model bridge sampling against a fitted Gaussian proposal (`bridgesampling`). For multi-model inference across differing dimensions, Green @green1995reversible introduced Reversible Jump MCMC (RJMCMC), and Karagiannis and Andrieu @karagiannis2013annealed improved acceptance rates with annealed importance sampling bridges (`aisRJ`). Carlin and Chib @carlin1995bayesian avoided Jacobian derivations by embedding all $M$ models in a global product space with pseudo-priors, Godsill @godsill2001relationship unified RJMCMC and product-space sampling in composite parameter spaces, and Barker and Link @barker2013bayesian showed that conditional pseudo-priors let single-model MCMC draws be recycled into trans-dimensional moves.

Sequential Monte Carlo methods estimate marginal likelihoods by annealing from prior to posterior @zhou2016toward or by tempering directly from an approximating model to a target model @mlikota2022sequential. Single-model diagnostics such as Pareto-smoothed importance sampling (PSIS-LOO) @vehtari2017practical and power-scaling sensitivity @kallioinen2024detecting assess predictive fit and prior influence, but neither computes global Bayes factors across a model family nor checks multi-model cycle consistency.

Our method builds on Godsill's composite space @godsill2001relationship and Barker-Link pseudo-priors @barker2013bayesian, but lifts models *locally along graph edges* rather than globally in $product_(m=1)^M Theta_m$. This local lifting keeps edge dimension small while enabling global synchronization across all $M$ models.

== Chemistry FEP Networks, Hodge Theory, and Cellular Sheaves

In computational chemistry, Bennett @bennett1976efficient introduced the Bennett Acceptance Ratio (BAR), and Shirts and Chodera @shirts2008statistically generalized it to MBAR across multiple equilibrium states, with overlap diagnostics standardized in @klimovich2015guidelines and ensemble biasing in @pitera2012use. Wang et al. @wang2013modeling @wang2015accurate deployed automated relative binding free-energy (RBFE) perturbation graphs with cycle-closure reconciliation, Xu @xu2019optimal introduced DiffNet for A- and D-optimal variance allocation across pairwise difference networks @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal demonstrated that weighted least squares over cyclic graphs outperforms spanning trees, and Ding and Drohan @ding2024bayesmbar @ding2024cbayesmbar formulated Bayesian MBAR on cyclic graphs.

Algebraically, cycle-closure reconciliation is an instance of combinatorial Hodge decomposition @jiang2011statistical and weighted graph Laplacian electrical networks @spielman2011graph. When vertices carry distinct parameter spaces $Theta_m$ connected by projection maps onto shared coordinates, the model graph forms a discrete cellular sheaf @hansen2019toward.

*Boundary with fixed-Hamiltonian FEP/DiffNet.* We explicitly credit @bennett1976efficient @shirts2008statistically @wang2015accurate @xu2019optimal for the weighted Laplacian reconciliation paradigm. Unlike chemistry FEP, where all vertices share a single fixed-dimensional molecular configuration space, Bayesian model graphs have heterogeneous, non-nested parameter stalks $Theta_m tilde.equiv RR^(d_m)$ and suffer asymmetric pseudo-prior collapse that can produce severe bias with deceptively small within-chain variance. Our contribution is lifting cycle-closure networks to trans-dimensional probabilistic programs via conditional Student-$t$ bridges, a 3-tier adaptive router, exact Sherman-Morrison LOEO blame localization @cook1977detection @belsley1980regression, and two-phase selective-inference protection @taylor2015statistical.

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

== Sparse 2-Edge-Connected Topology and 3-Tier Edge Router

Evaluating all $binom(M, 2)$ edges costs $O(M^2)$, whereas a minimum spanning tree ($M - 1$ edges) contains zero cycles and cannot detect silent failures. Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score every candidate pair $(i, j)$ using pilot moments $(hat(mu)_m, hat(Sigma)_m)$ on shared coordinates $theta_S$ plus a dimension-lift penalty:
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)),
$ <eq:edge-cost>
with $gamma = 0.35$ (and $D_B = 5.0$ when $d_S = 0$ for completely non-nested pairs). We construct the Kruskal minimum spanning tree $T$ ($M - 1$ edges) and greedily add low-cost non-tree chords $(u, v) in.not T$ that cover uncovered tree edges until every edge in $T$ participates in at least one cycle, guaranteeing 2-edge-connectivity. A small budget of additional low-cost chords (total $|E| in [1.5 M, 2 M]$) places edges inside overlapping cycles to break blame-localization symmetries. Each non-tree chord $e_"ch" = (u, v)$ defines a unique fundamental cycle $C$ through $T$ with signed indicator vector $c_C in {-1, 0, +1}^(|E|)$.

Along each directed edge $e = (i -> j)$, a 3-tier router selects the cheapest accurate estimator during Phase 1:
- *Tier A (Direct IS / PSIS).* Used when $d_(j without i) = 0$, pilot $ESS / N >= 0.25$, and PSIS Pareto shape $khat < 0.5$ @vehtari2017practical. Evaluates $hat(Delta)_e = logsumexp_n (ell_j^((i j))(theta_n) - ell_i^((i j))(theta_n)) - log N$ with delta-method variance $hat(v)_e = max(1 / ESS - 1 / N, 10^(-6))$.
- *Tier B (Meng-Wong BAR Bridge).* Default for lifted edges or whenever Tier A fails its overlap or $khat$ check. Solves the log-space Meng-Wong fixed point @meng1996simulating @bennett1976efficient and records the asymptotic BAR variance and overlap factor $I_(i j) in [0, 1]$.
- *Tier C (Replicated Model-Tempering SMC).* Triggered when $I_(i j) < 0.05$ or by Phase 1 holonomy escalation. Runs $R = 4$ independent replicates of a frozen-schedule geometric SMC bridge $log tilde(P)_(beta_t) = (1 - beta_t) log tilde(P)_i^((i j)) + beta_t log tilde(P)_j^((i j))$ with systematic resampling and random-walk Metropolis-Hastings rejuvenation, pooling $hat(Delta)_e = log(R^(-1) sum_(r=1)^R exp(hat(Delta)_e^((r))))$ with empirical replicate variance $hat(v)_e$.

== Weighted Graph Laplacian Reconciliation and Blame Localization

Let $B in RR^(|E| times M)$ be the directed edge-vertex incidence matrix with $B_(e, j) = +1$ and $B_(e, i) = -1$ for edge $e = (i -> j)$. Given edge estimates $hat(Delta) in RR^(|E|)$ with diagonal precision matrix $W_E = diag(1 / hat(v)_e)$, form the weighted graph Laplacian $L = B^top W_E B$ and its Moore-Penrose pseudoinverse $L^+$ via eigendecomposition.

#theorem(title: "GLS Optimality and Variance Reduction of Weighted Graph Laplacian Reconciliation")[
  Let $G = (V, E)$ be a connected graph and suppose $hat(Delta) = B z_"true" + epsilon$ with $EE[epsilon] = 0$ and $Cov(epsilon) = W_E^(-1)$. Then:
  1. The weighted Laplacian estimator $hat(z)_"rel" = L^+ B^top W_E hat(Delta)$ is the unique minimum-variance linear unbiased estimator (BLUE) of all contrast vectors $a^top z_"true"$ with $a^top bold(1) = 0$, and its contrast variance is $Var(hat(z)_j - hat(z)_i) = (e_j - e_i)^top L^+ (e_j - e_i) = R_"eff"(i, j)$.
  2. For any spanning tree $T subset.eq E$ of $G$, adding cycle chords strictly reduces or preserves every pairwise contrast variance: $Var_G(hat(z)_j - hat(z)_i) <= Var_T(hat(z)_j - hat(z)_i)$, with strict inequality whenever the path between $i$ and $j$ in $T$ shares an edge with a cycle chord.
]

#proof[
  For any linear unbiased contrast estimator $c^top hat(Delta)$ estimating $a^top z_"true"$ (where $a^top bold(1) = 0$), unbiasedness requires $c^top B = a^top$. Minimizing $Var(c^top hat(Delta)) = c^top W_E^(-1) c$ subject to $B^top c = a$ via Lagrange multipliers gives $W_E^(-1) c = B lambda$, hence $B^top W_E B lambda = L lambda = a$. Because $G$ is connected, $op("ker")(L) = op("span")(bold(1))$ and $a perp bold(1)$, so $lambda = L^+ a$ is the unique solution orthogonal to $bold(1)$, giving $c = W_E B L^+ a$ and $c^top hat(Delta) = a^top L^+ B^top W_E hat(Delta) = a^top hat(z)_"rel"$. Its variance is $a^top L^+ B^top W_E W_E^(-1) W_E B L^+ a = a^top L^+ L L^+ a = a^top L^+ a$.

  For Part 2, decompose $L_G = L_T + sum_(e in E without T) w_e b_e b_e^top succ.eq L_T$ in the Loewner order on $bold(1)^perp$. Since matrix inversion on the positive-definite subspace $bold(1)^perp$ is operator-antitone, $L_G^+ prec.eq L_T^+$, yielding $(e_j - e_i)^top L_G^+ (e_j - e_i) <= (e_j - e_i)^top L_T^+ (e_j - e_i)$ @spielman2011graph. Strict inequality holds whenever $b_e^top L_T^+ (e_j - e_i) != 0$ for some chord $e$, which occurs whenever the chord closes a cycle overlapping the tree path from $i$ to $j$.
]

#remark(title: "Independent vs. Shared-Node Edge Covariance")[
  Conditioned on the observed dataset $y$, the true log-evidences $log Z_m$ are deterministic constants; randomness in $hat(Delta)$ arises purely from Monte Carlo sampling. When each edge uses an independent pairwise run, $Cov(epsilon) = W_E^(-1)$ is exact. When endpoint draws from node $m$ are reused across multiple incident edges (as in our Tier A/B reuse of `exec_draws`), incident edges have mild off-diagonal covariance $Cov(hat(Delta)_(i j), hat(Delta)_(i k)) != 0$; diagonal $W_E$ remains unbiased and generalizes directly to full GLS $(B^top hat(Sigma)_Delta^(-1) B)^+ B^top hat(Sigma)_Delta^(-1) hat(Delta)$ when an empirical influence-function covariance $hat(Sigma)_Delta$ is available.
]

To detect silent mode-drops without ground truth, we form the pure-edge GLS residuals $r = hat(Delta) - B hat(z)_"rel"$, which lie in the weighted cycle space $op("ker")(B^top W_E)$ @jiang2011statistical. For each fundamental cycle $C$ with signed indicator $c_C$, exactness implies $c_C^top Delta_"true" = 0$, yielding the standardized cycle holonomy $h_C = |c_C^top hat(Delta)| / sqrt(sum_(e in C) hat(v)_e)$ and global statistic $Q_"cycle" = r^top W_E r tilde chi^2_(|E| - M + 1)$.

When one edge $e^*$ drops a mode, every cycle containing $e^*$ displays large $h_C$. To pinpoint $e^*$, let $H = W_E^(1/2) B L^+ B^top W_E^(1/2)$ be the weighted projection (hat) matrix, whose diagonal entries are $H_(e e) = w_e (B L^+ B^top)_(e e) = w_e R_"eff"(e) in [0, 1]$.

#theorem(title: "Exact Sherman-Morrison Leave-One-Edge-Out Blame Distribution")[
  Let $e = (i -> j)$ be any edge of a connected graph $G$. Then:
  1. Removing edge $e$ leaves $G without {e}$ connected if and only if $H_(e e) < 1$. In particular, $H_(e e) < 1$ holds for every edge $e in E$ if and only if $G$ is 2-edge-connected.
  2. Whenever $H_(e e) < 1$, the exact leave-one-edge-out (LOEO) discrepancy between $hat(Delta)_e$ and the prediction $hat(Delta)_e^((-e)) = b_e^top hat(z)_"rel"^((-e))$ computed from $G without {e}$ is
  $
    r_e^((-e)) := hat(Delta)_e - hat(Delta)_e^((-e)) = r_e / (1 - H_(e e)).
  $
  3. Under the null hypothesis $hat(Delta) tilde Normal(B z_"true", W_E^(-1))$, $Var(r_e^((-e))) = hat(v)_e / (1 - H_(e e))$, so the studentized blame score
  $
    t_e^"blame" := |r_e^((-e))| / sqrt(Var(r_e^((-e)))) = |r_e| / sqrt(hat(v)_e (1 - H_(e e)))
  $
  follows a folded standard normal distribution $|Normal(0, 1)|$.
]

#proof[
  In an electrical network with conductances $w_e$, the leverage $H_(e e) = w_e R_"eff"(e)$ equals the fraction of unit current flowing directly across edge $e$ when injected at its endpoints @spielman2011graph. Thus $H_(e e) = 1$ if and only if no parallel path connects $i$ and $j$ in $G without {e}$, meaning $e$ is a bridge. Every edge satisfies $H_(e e) < 1$ if and only if $G$ has no bridges (2-edge-connectivity).

  For $H_(e e) < 1$, let $L_((-e)) = L - w_e b_e b_e^top$. Applying the Sherman-Morrison rank-1 update on $bold(1)^perp$ (since $b_e perp bold(1)$) gives:
  $
    L_((-e))^+ = L^+ + (w_e L^+ b_e b_e^top L^+) / (1 - w_e b_e^top L^+ b_e) = L^+ + (w_e L^+ b_e b_e^top L^+) / (1 - H_(e e)).
  $
  Multiplying by $B_((-e))^top W_((-e)) hat(Delta)_((-e)) = B^top W_E hat(Delta) - w_e b_e hat(Delta)_e$ and projecting onto $b_e^top$ yields:
  $
    hat(Delta)_e^((-e)) = b_e^top L_((-e))^+ (B^top W_E hat(Delta) - w_e b_e hat(Delta)_e)
    = b_e^top hat(z)_"rel" - H_(e e) / (1 - H_(e e)) (hat(Delta)_e - b_e^top hat(z)_"rel")
    = hat(Delta)_e - r_e / (1 - H_(e e)),
  $
  establishing $r_e^((-e)) = r_e / (1 - H_(e e))$ @cook1977detection @belsley1980regression.

  Finally, under $hat(Delta) tilde Normal(B z_"true", W_E^(-1))$, the residual vector satisfies $r = (I - B L^+ B^top W_E) epsilon$, so $Cov(r) = W_E^(-1) - B L^+ B^top$. Its $e$-th diagonal entry is $Var(r_e) = hat(v)_e - (B L^+ B^top)_(e e) = hat(v)_e (1 - H_(e e))$. Dividing by $(1 - H_(e e))^2$ gives $Var(r_e^((-e))) = hat(v)_e / (1 - H_(e e))$, and normalizing $|r_e^((-e))|$ by its standard deviation produces $t_e^"blame" = |r_e| / sqrt(hat(v)_e (1 - H_(e e))) tilde |Normal(0, 1)|$.
]

== Two-Phase Holonomy Refinement

Inspecting $h_C$ and $t_e^"blame"$ and re-running only flagged edges within the final estimate introduces selective-inference bias @taylor2015statistical. We enforce a strict two-phase random-key contract (Algorithm 1):

#algorithm(title: "Two-Phase Cycle-Closure Perturbation Graph (Sheaf Model Selection)")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase 1 pilot draws (from `plan_key`), Phase 2 execution draws (from `exec_key` $perp$ `plan_key`), holonomy threshold $tau_"hol" = 3.0$, max refinement rounds $K_"ref" = 3$.
  1. *Phase 1 (`plan_key` only):* Compute shared-coordinate Bhattacharyya costs @eq:edge-cost and build 2-edge-connected graph $G = (V, E)$ with fundamental cycles ${C_1, dots, C_b}$.
  2. For each edge $e = (i -> j)$, fit conditional Student-$t_5$ pseudo-priors @eq:cond-student-t from pilot draws and assign initial tier (Tier A if $d_(j without i) = 0$, $ESS / N >= 0.25$, $khat < 0.5$; Tier B if $I_(i j) >= 0.05$; else Tier C SMC).
  3. Solve the weighted Laplacian on pilot estimates. While $max_C h_C > tau_"hol"$ and rounds $< K_"ref"$, select $e^* = op("arg max")_e t_e^"blame"$, upgrade its tier (Tier A $->$ Tier B $->$ Tier C $-> 2 times$ SMC steps), re-estimate $e^*$ on `plan_key`, and re-solve. Freeze the resulting plan $Pi = (G, {q_e}, {"tier"_e})$.
  4. *Phase 2 (`exec_key` only):* Execute every edge in the frozen plan $Pi$ exactly once using fresh `exec_draws` and independent subkeys, solve $L^+ B^top W_E hat(Delta)$, and return $hat(z)_"rel"$, $Cov(hat(z)_"rel")$, and cycle diagnostics.
]

#theorem(title: "Zero Adaptive-Bias Leakage of Two-Phase Holonomy Refinement")[
  Let $Pi = cal(A)("plan_key")$ be any graph topology, conditional pseudo-prior family, and edge-tier assignment produced by Phase 1. Suppose each edge estimator in Phase 2 is unbiased (or asymptotically consistent as $N -> infinity$) for $Delta_e$ given any fixed valid plan $Pi$, and that `exec_key` is statistically independent of `plan_key`. Then the Phase 2 GLS estimator $hat(z)_"rel"^((2))$ satisfies $EE[hat(z)_"rel"^((2)) | Pi] = z_"true"$ (or converges in probability to $z_"true"$ up to an additive constant), with zero selective-inference bias from Phase 1 holonomy refinement.
]

#proof[
  Because $Pi$ is a measurable function of `plan_key` alone and `exec_key` $perp$ `plan_key`, conditioning on $Pi$ leaves the distribution of the Phase 2 draws and edge subkeys unchanged. By Theorem 1, every lifted edge pair in $Pi$ preserves exact normalizing-constant ratios $Delta_e = log(Z_j / Z_i)$ regardless of pseudo-prior fit. Hence, conditional on $Pi$, the Phase 2 edge estimates satisfy $EE[hat(Delta)^((2)) | Pi] = B z_"true"$ (or $hat(Delta)^((2)) ->^p B z_"true"$). Because $L^+ B^top W_E$ is a fixed linear operator conditional on $Pi$ (using weights $W_E$ independent of $hat(Delta)^((2))$ or consistent $hat(v)_e$), taking conditional expectations yields $EE[hat(z)_"rel"^((2)) | Pi] = L^+ B^top W_E B z_"true" = P_(bold(1)^perp) z_"true"$. By the tower property, the unconditional expectation is exact as well.
]

Furthermore, even within Phase 1, exact log-Bayes factors satisfy $Delta_"true" in op("im")(B)$, so their projection onto the cycle space $op("ker")(B^top W_E)$ is identically zero. Holonomy diagnostics therefore target pure Monte Carlo error or bias without leaking true model-comparison signal.

= Empirical Evaluation

== Experimental Setup

We evaluate our fp64 JAX implementation (`model_fep_graph.py`) on a 16-model Bayesian hierarchical regression family ($M = 16$, $binom(16, 2) = 120$ pairwise log-Bayes factors) with exact analytical ground-truth log-evidences. Every model shares a 10-dimensional curved non-Gaussian latent block $u in RR^10$ (five coupled Rosenbrock pairs with $b = 6.0$, matching the geometry in the Harlequin benchmark suite, with exact normalizing constant $log Z_u = 0$) combined with $N_"obs" = 120$ regression observations. The 16 models vary across nested main effects ($x_1, dots, x_4$), pairwise interactions ($x_1 x_2, x_3 x_4$), non-nested quadratic basis terms ($x_1^2, x_2^2$), and prior specifications (tight $sigma_beta = 0.4$, default $1.5$, diffuse $3.5$, and a strongly shifted informative prior $beta tilde Normal(0.85, 0.12^2)$), with total parameter dimensions $d_m in [11, 17]$.

We sweep three posterior draw budgets $N in {256, 512, 1024}$ across 3 independent random seeds and compare four methods at matched total log-density evaluation budgets:
1. *FEP Cycle-Closure Graph:* 2-edge-connected graph ($|E| = 25$ edges, $10$ fundamental cycles), 3-tier router, GLS Laplacian reconciliation, and two-phase holonomy refinement.
2. *Spanning-Tree Graph:* Identical conditional Student-$t$ lifting and 3-tier router restricted to the Kruskal MST ($|E| = 15$ edges, $0$ cycles).
3. *Independent Bridge Sampling:* Per-model Meng-Wong bridge sampling against a fitted Gaussian proposal @gronau2020bridgesampling, matched to the FEP graph's total evaluation budget.
4. *Independent Tempered SMC:* Per-model annealed SMC from a centered Gaussian reference on $u$ and prior on $beta$ using 24 power-spaced inverse temperatures and 4 Metropolis-Hastings rejuvenation steps, matched to the FEP graph's total evaluation budget.

We report pairwise log-Bayes factor RMSE across all 120 model pairs, posterior model probability Total Variation Distance (TVD), total log-density evaluations, and wall-clock time on CPU.

== Multi-Model Accuracy and Variance Cancellation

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
  caption: [Multi-model Bayesian evidence benchmark on the 16-model family (120 pairwise log-Bayes factors; mean $plus.minus$ SD over 3 seeds).],
) <tab:bench>

@fig:rmse, @fig:tvd, and @tab:bench summarize the multi-model benchmark. At $N = 1024$ draws ($134,144$ total log-density evaluations), the FEP Cycle-Closure Graph achieves a pairwise log-BF RMSE of $0.0228 plus.minus 0.0073$ nats and a posterior model probability TVD of $0.0018$. At the exact same evaluation budget, Independent Bridge Sampling records an RMSE of $0.1872 plus.minus 0.0275$ (8.2x worse) and a TVD of $0.0378$ (21x worse), because its Gaussian proposal struggles to cover the curved 10-dimensional Rosenbrock shared block on every model separately. Independent Tempered SMC records an RMSE of $74.34 plus.minus 39.60$ and a TVD of $0.4845$, as matching the FEP evaluation budget leaves fewer than 100 particles per model to anneal through a 10-dimensional non-Gaussian banana 16 separate times.

Comparing the 2-edge-connected FEP graph against the Spanning-Tree ablation confirms Theorem 2: adding 10 cycle chords reduces pairwise log-BF RMSE from $0.1303$ to $0.0661$ at $N = 256$ (49% reduction), from $0.0657$ to $0.0512$ at $N = 512$ (22% reduction), and from $0.0355$ to $0.0228$ at $N = 1024$ (36% reduction), while cutting posterior TVD by 2.7x to 11.9x across budgets. Across all 9 FEP runs (225 total edge executions), the 3-tier router dispatched 53 edges (23.6%) to Tier A Direct IS (passing both $ESS / N >= 0.25$ and $khat < 0.5$) and 172 edges (76.4%) to Tier B Meng-Wong BAR. Because the Bhattacharyya-guided topology placed edges between high-overlap neighbors, zero edges collapsed below $I_(i j) < 0.05$ into Tier C SMC during clean execution.

== Silent Mode-Drop Detection and Blame Localization

To test self-auditing without ground truth, we construct a 2-edge-connected graph ($|E| = 29$ edges, $14$ fundamental cycles) at $N = 512$ and inject synthetic silent mode-drop bias $delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats onto a single randomly selected edge $e^*$ across 12 independent Phase 2 executions per magnitude (60 trials total), keeping the corrupted edge's reported variance $hat(v)_(e^*)$ artificially uninflated.

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 95%),
  caption: [Exact Sherman-Morrison leave-one-edge-out blame $|t_e^"blame"|$ on the corrupted edge versus the highest clean edge across silent mode-drop magnitudes (12 trials per level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Silent mode-drop stress test on the 29-edge, 14-cycle 2-edge-connected perturbation graph versus the 15-edge spanning tree (12 trials per bias level).],
) <tab:fault>

@fig:blame and @tab:fault show sharp separation between clean and corrupted graphs. On clean null runs ($delta = 0.0$), the median maximum fundamental-cycle holonomy is $2.26$ and the holonomy alarm ($max_C h_C > 3.0$) triggers 0.0% of the time (0/12 false positives). On every corrupted run ($delta >= 0.5$ nats), the 2-edge-connected graph achieves 100.0% alarm recall (48/48), whereas the spanning-tree ablation has 0.0% recall by construction. For corruptions of at least $1.0$ nat, the exact Sherman-Morrison LOEO blame score identifies the exact corrupted edge as the Top-1 suspect in 75.0% of trials and within the Top-2 suspects in 86.1% of trials (reaching 91.7% Top-2 at 2.0 and 4.0 nats). The remaining Top-1 ties occur when a corrupted edge sits inside a single 3-cycle whose adjacent edge shares identical cycle membership and comparable variance; adding overlapping chords resolves these ties directly.

= Discussion and Limitations

Three practical boundaries merit attention. First, when a private parameter block $theta_(j without i)$ is strongly multimodal, a unimodal conditional Student-$t$ pseudo-prior can lose overlap and trigger Tier C SMC escalation; replacing the unimodal conditional fit with a 2 to 4 component conditional Student-$t$ mixture preserves exact evidence invariance (Theorem 1) while covering multiple modes. Second, our current GLS solver uses a diagonal edge precision matrix $W_E$; accounting for off-diagonal covariance between incident edges that reuse endpoint draws via an empirical influence-function covariance matrix $hat(Sigma)_Delta$ would approach the exact semiparametric Cramér-Rao bound. Third, on fully disconnected model families with zero shared parameters ($d_S = 0$), pairwise variance cancellation disappears, though the 2-edge-connected graph retains its self-auditing cycle-closure guarantee.

= Conclusion

FEP-style cycle-closure perturbation graphs bring two properties to multi-model Bayesian inference that independent marginal-likelihood estimators lack: direct variance cancellation across shared non-Gaussian parameter blocks and self-auditing cycle-closure diagnostics that detect and localize silent mode drops without ground truth. By combining exact conditional Student-$t$ dimension-lifting bridges, Bhattacharyya-guided 2-edge-connected topologies, a 3-tier adaptive estimator router, Sherman-Morrison LOEO blame scoring, and a strict two-phase random-key contract, Sheaf Model Selection turns multi-model Bayes factor estimation into a fast, accurate, and auditable network computation.
