#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference",
  subtitle: "Dimension-Lifted Edge Bridges, Influence-Function GLS, and Holonomy Diagnostics",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Comparing $M$ Bayesian models requires pairwise log-Bayes factors and diagnostics that flag failed bridges. Estimating each marginal likelihood separately integrates shared non-Gaussian blocks $M$ times and provides no cross-model consistency check. We adapt relative Free Energy Perturbation (FEP) cycle-closure graphs to trans-dimensional Bayesian model selection. Along each edge of a 2-edge-connected graph, frozen conditional Multivariate Student-$t$ (or mixture Student-$t$) pseudo-priors lift both endpoints onto a common product space while preserving normalizing-constant ratios by Tonelli's theorem. A Generalized Least Squares (GLS) Laplacian solver using per-sample influence functions, decaying shrinkage, sandwich covariance, and within-chain Bartlett HAC covariance reconciles edge estimates, paired with leave-one-edge-out blame scores, a 3-tier edge router (Direct IS, BAR/Warp-III, and bidirectional SMC), and a two-phase planning-execution split. On benchmarks sharing coupled 10D Rosenbrock or 16D funnel-and-curved latent blocks, FEP graphs cut pairwise log-Bayes factor RMSE by 3.0x to 6.6x over independent bridges at matched evaluations. On an 8-model bimodal graph, cycle-closure holonomy detects 24/24 unidirectional SMC edge drops and 24/24 single-vertex NUTS mode drops. On unimodal low-dimensional real-data benchmarks, Independent Warp-III remains more accurate and cheaper, motivating escalation to FEP graphs when models share coupled non-Gaussian latent blocks.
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

Bayesian model discovery compares families of competing probabilistic programs that vary across covariates, interactions, priors, and structural assumptions @box1976science @blei2014build @gelman2020bayesian @gandhi2025boxinggym @murphy2026model @yuh2026bayesian. Given $M$ candidate models ${M_1, dots, M_M}$ with unnormalized posteriors $ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m)$ on $Theta_m tilde.equiv RR^(d_m)$, model comparison requires all $binom(M, 2)$ pairwise log-Bayes factors $Delta_(i j) = log(Z_j / Z_i)$, where $Z_m = integral_(Theta_m) ptilde_m(theta_m) dif theta_m$, and posterior model probabilities $P(M_m | y) prop Z_m P(M_m)$.

Standard workflows estimate each $log Z_m$ independently via bridge sampling @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered Sequential Monte Carlo (SMC) @zhou2016toward. Independent estimation has two structural weaknesses. First, when models share high-dimensional non-Gaussian nuisance structure (such as hierarchical random effects or curved latent geometries), independent estimators integrate that shared block $M$ times unless it factors out analytically. Second, independent runs provide no cross-model consistency check: a biased bridge or trapped sampler on one model goes undetected.

Computational chemistry solved an analogous problem with relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar. Molecules form vertices of a sparse perturbation graph, alchemical bridges estimate pairwise free-energy differences $Delta Delta G_(i j)$ (using hybrid topologies for differing atoms @ries2022relative), and closed cycles check thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). Adapting FEP graphs to general Bayesian model selection requires solving five problems:

1. _Varying-dimension parameter spaces._ Distinct models have different parameter sets and dimensions ($d_i != d_j$). Pairwise bridges must reconcile heterogeneous spaces without hand-crafted Reversible Jump bijections @green1995reversible while avoiding infinite importance-weight variance on dimension-changing edges.
2. _Heterogeneous edge difficulty._ Equal-dimension pairs with mild prior shifts admit Direct IS, whereas lifted or shifted edges require Meng-Wong bridge sampling or model-tempering SMC.
3. _Shared-node covariance and MCMC autocorrelation._ Reusing endpoint draws across incident edges induces strong off-diagonal covariance $Cov(hat(Delta)_(i j), hat(Delta)_(i k)) != 0$, and MCMC draws add cross-lag autocorrelation missed by lag-zero variance formulas.
4. _Fault localization under structural ties._ Edges with identical-up-to-sign columns in the fundamental-cycle matrix $C$ produce identical leave-one-edge-out (LOEO) scores for every positive-definite covariance, requiring an external per-edge audit to disambiguate.
5. _Post-selection bias._ Inspecting cycle residuals and re-running flagged edges during final estimation conditions the output on Monte Carlo noise @taylor2015statistical.

We construct FEP-style cycle-closure perturbation graphs that address all five problems. Along each edge of a sparse 2-edge-connected graph (targeting $|E| in [1.5 M, 2 M]$ for $M >= 4$), frozen conditional Multivariate Student-$t$ (or $C$-component mixture Student-$t$) pseudo-priors lift both endpoints onto a common product space while preserving normalizing-constant ratios by Tonelli's theorem. A 3-tier router assigns edges to equal-dimension Direct IS (Tier A), Meng-Wong BAR with optional Phase-1 adaptive Warp-III @meng2002warp (Tier B), or pilot-tuned bidirectional SMC (Tier C). Across all edges, a Generalized Least Squares (GLS) Laplacian solver reconciles estimates using aligned per-sample influence functions, decaying shrinkage, sandwich covariance, and within-chain Bartlett HAC covariance for MCMC draws, paired with tie-aware profile-GLS LOEO blame scores and a strict two-phase planning-execution split ($kappa_"plan" perp kappa_"exec"$). Section 4 evaluates this framework across synthetic coupled-nuisance controls, mode-drop fault localization, real-data `posteriordb` lattices (including a 478.5-nat chasm), and an 8-model Linespots Runtime case study, with secondary ablations and proofs in the Appendices.

= Related work

Meng and Wong @meng1996simulating introduced optimal bridge sampling, Gelman and Meng @gelman1998simulating unified importance, bridge, and path sampling, and Chen and Shao @chen1997estimating developed Monte Carlo normalizing-constant ratios across differing dimensions. Nonequilibrium work-based BAR @crooks2000path @shirts2003equilibrium, Annealed Importance Sampling @neal2001ais, and multi-distribution reverse-logistic/MBAR theory @geyer1994estimating @kong2003theory @tan2004likelihood @shirts2008statistically extended these ideas to multi-state ensembles. Single-model `bridgesampling` @gronau2020bridgesampling and tempered SMC @zhou2016toward @mlikota2022sequential estimate marginal likelihoods individually, while phylogenetic stepping-stone methods @lartillot2006computing @baele2013accurate temper directly between model pairs. For trans-dimensional models, RJMCMC @green1995reversible, `aisRJ` @karagiannis2013annealed, Carlin-Chib product-space sampling @carlin1995bayesian, Godsill's composite-space framework @godsill2001relationship, and Barker-Link conditional pseudo-priors @barker2013bayesian bridge differing dimensions. Single-model diagnostics such as PSIS-LOO @vehtari2017practical and power-scaling sensitivity @kallioinen2024detecting assess predictive fit and prior sensitivity but neither estimate global Bayes factors nor check cycle consistency.

In computational chemistry, BAR @bennett1976efficient, MBAR @shirts2008statistically, and standardized overlap and hybrid-topology guidelines @klimovich2015guidelines @pitera2012use @ries2022relative underpin automated FEP cycle-closure networks @wang2013modeling @wang2015accurate. DiffNet @xu2019optimal optimizes A- and D-optimal variance allocation @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal showed cyclic weighted least squares beats spanning trees, and `CBayesMBAR` @ding2024bayesmbar @ding2024cbayesmbar couples free energies jointly through cycles. Algebraically, cycle-closure reconciliation is combinatorial Hodge decomposition @jiang2011statistical and weighted graph Laplacian inversion @spielman2011graph.

Relative to chemistry FEP, MBAR, DiffNet, and `CBayesMBAR`, our framework adds three elements: (i) local pairwise conditional Student-$t$ (and mixture Student-$t$) dimension-lifting avoids a global product space $product_(m=1)^M Theta_m$; (ii) edge-level compression paired with aligned influence-function covariance (and within-chain Bartlett HAC for MCMC chains) captures shared-node correlation without global MBAR state coupling; and (iii) tie-aware profile-GLS LOEO blame scoring @cook1977detection @belsley1980regression, bidirectional Tier C discrepancy scores, and two-phase selective-inference separation @taylor2015statistical diagnose broken bridges. Our Bhattacharyya heuristic builds a sparse 2-edge-connected topology rather than optimizing DiffNet's variance-allocation criterion.

= Mathematical formulation

Let ${M_1, dots, M_M}$ be candidate models with unnormalized log-densities $ell_m(theta_m) = log ptilde_m(theta_m)$ on unconstrained spaces $Theta_m tilde.equiv RR^(d_m)$ (folding bijective constraints into $ptilde_m$ via log-Jacobians) and marginal likelihoods $Z_m = integral_(Theta_m) exp(ell_m(theta_m)) dif theta_m$. Let $P_(bold(1)^perp) := I - M^(-1) bold(1) bold(1)^top$ denote the orthogonal projector onto $bold(1)^perp subset RR^M$. Proofs of all theoretical results appear in Appendix A; numerical safeguards appear in Appendix B.

== Conditional Student-$t$ dimension-lifting edge bridges

For any directed edge $e = (i -> j)$, partition the union of parameter names into shared parameters $theta_S in RR^(d_S)$, $M_i$-private parameters $theta_(i without j) in RR^(d_(i without j))$, and $M_j$-private parameters $theta_(j without i) in RR^(d_(j without i))$, forming the lifted product space $Theta_(i j) = RR^(d_S) times RR^(d_(i without j)) times RR^(d_(j without i))$. Attach frozen, strictly normalized conditional densities $q_(j without i)(theta_(j without i) | theta_S)$ and $q_(i without j)(theta_(i without j) | theta_S)$ to define the lifted unnormalized densities on $Theta_(i j)$:
$
  tilde(P)_i^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_i(theta_S, theta_(i without j)) dot q_(j without i)(theta_(j without i) | theta_S), \
  tilde(P)_j^((i j))(theta_S, theta_(i without j), theta_(j without i)) &:= ptilde_j(theta_S, theta_(j without i)) dot q_(i without j)(theta_(i without j) | theta_S).
$ <eq:lifted-pair>

#proposition(title: "Evidence Invariance of Conditional Dimension-Lifting Bridges (Carlin-Chib / Godsill / Chen-Shao)")[
  Suppose $q_(j without i)(theta_(j without i) | theta_S)$ and $q_(i without j)(theta_(i without j) | theta_S)$ are jointly measurable and proper probability densities for every $theta_S in RR^(d_S)$, with $0 < Z_i, Z_j < infinity$. Then
  $
    integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j) = Z_i, quad
    integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j,
  $
  so the lifted log-evidence ratio equals $log(Z_j / Z_i) = Delta_(i j)$ regardless of approximation error in $q_(j without i)$ and $q_(i without j)$.
]

From $n$ Phase-1 pilot posterior draws ${(theta_(S, t), theta_(P, t))}_(t=1)^n$ of model $M_j$, we fit a ridge-regularized conditional Multivariate Student-$t_nu$ distribution ($nu = 5$):
$
  mu_(P | S)(theta_S) &= hat(mu)_P + hat(A)(theta_S - hat(mu)_S), quad
  hat(A) = hat(Sigma)_(P S)(hat(Sigma)_(S S) + lambda I)^(-1), \
  hat(S)_"resid" &= 1 / (n - 1) sum_(t=1)^n r_t r_t^top = hat(Sigma)_(P P) - hat(A) hat(Sigma)_(S P) - lambda hat(A) hat(A)^top, \
  hat(Sigma)_(P | S) &= (nu - 2) / nu c_"inf"^2 hat(S)_"resid" + epsilon I,
$ <eq:cond-student-t>
where $r_t = (theta_(P, t) - hat(mu)_P) - hat(A)(theta_(S, t) - hat(mu)_S)$, $lambda = 10^(-3)$, $c_"inf" = 1.15$, and $epsilon = 10^(-4)$. Sampling from $P_i^((i j))$ requires no extra MCMC: we take existing draws $(theta_S, theta_(i without j)) tilde p_i$ and append $theta_(j without i) tilde q_(j without i)(dot | theta_S)$ in closed form. Identical multiplicative factors on $theta_S$ cancel identically in $log tilde(P)_j^((i j)) - log tilde(P)_i^((i j))$; coupled factors on $theta_S$ remain in the ratio but benefit from partial cancellation when posteriors overlap.

For multimodal private blocks, we generalize @eq:cond-student-t to a normalized $C$-component ($C = 2$) conditional Mixture of Multivariate Student-$t_nu$ densities:
$
  q_"mix"(theta_P | theta_S) = sum_(c=1)^C pi_c \, t_nu (theta_P | mu_(P, c) + A_c (theta_S - mu_(S, c)), Sigma_(P | S, c)),
  quad pi_c > 0, quad sum_(c=1)^C pi_c = 1,
$ <eq:cond-mix-t>
fitted deterministically from Phase-1 pilot draws via 1st-PC quantile initialization and Student-$t$ EM. By linearity, $integral q_"mix"(theta_P | theta_S) dif theta_P = 1$ for every $theta_S$. Here $C$ is user-selected (default $C = 1$) and weights $pi_c$ are constant in $theta_S$; EM cannot discover modes absent from pilot draws (Appendix C).

== Sparse 2-edge-connected topology and bidirectional 3-tier router

Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score every candidate pair $(i, j)$ using shared-coordinate pilot moments plus a dimension-lift penalty:
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)),
$ <eq:edge-cost>
with $gamma = 0.35$ ($D_B = 5.0$ if $d_S = 0$). We build the Kruskal minimum spanning tree $T$ ($M - 1$ edges) and greedily add low-cost chords $(u, v) in.not T$ until every tree edge lies in at least one cycle (2-edge-connectivity for $M >= 3$), targeting $|E| in [1.5 M, 2 M]$ for $M >= 4$ ($M = 3$ forms a triangle; $M <= 2$ returns a tree). Each chord defines a unique fundamental cycle $C$ through $T$ with signed indicator $c_C in {-1, 0, +1}^(|E|)$.

During Phase 1, each edge routes across three tiers (full numerical details in Appendix B):
- _Tier A (Direct IS / PSIS with bidirectional pilot guard)._ Restricted to equal-dimension edges ($d_(i without j) = d_(j without i) = 0$) passing forward and reverse pilot checks ($ESS / N >= 0.25$, Pareto $khat < 0.5$ @vehtari2017practical, and forward-reverse agreement $<= 3.0$). The equal-dimension rule prevents infinite importance-weight variance on lifted edges, and the reverse check blocks mode-drop routing on unimodal-to-bimodal edges.
- _Tier B (Meng-Wong BAR and optional Phase-1 Warp-III)._ Default for lifted edges and Tier A failures. Solves the log-space BAR estimating equation @meng1996simulating @bennett1976efficient to $|h(hat(r))| <= 10^(-10)$ and records overlap $hat(I)_(i j) := 1/2 (bar(f)_1 + bar(f)_2)$. When adaptive Warp-III is enabled, low-overlap edges ($hat(I)_(i j) < 0.50$) trial Two-Sample Warp-III @meng2002warp in Phase 1 and upgrade if it improves overlap and variance-per-evaluation (or directly during Phase-1 holonomy refinement). We avoid unconditional Warp-III because independent whitening breaks cancellation of shared curved manifolds.
- _Tier C (Pilot-tuned equal-weight bidirectional SMC)._ Triggered when $hat(I)_(i j) < 0.05$, BAR fails to converge, or Phase-1 holonomy escalates the edge. Splits the budget 50/50 between forward ($i -> j$) and reverse ($j -> i$) replicated geometric SMC ($R = 4$ replicates per direction, frozen pilot proposal scales), combining directional log-mean-exp estimates with equal weights and emitting a heuristic discrepancy score:
$
  hat(Delta)_e = 1 / 2 (hat(Delta)_(i -> j) - hat(Delta)_(j -> i)), quad
  hat(v)_e = 1 / 4 (hat(v)_(i -> j) + hat(v)_(j -> i)), quad
  z_e^"bi" = (|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)|) / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)).
$ <eq:bi-smc>
For severe chasms, ESS-adaptive Tier C discovers and freezes a non-uniform temperature ladder $0 = beta_0 < dots < beta_K = 1$, per-step Cholesky covariances $L_k$, and (for preconditioned HMC) leapfrog step sizes $epsilon_k$ during Phase 1, then runs the frozen ladder forward and backward on fresh Phase-2 draws without adaptation.

== Generalized DiffNet GLS with influence-function covariance

Reusing draws from vertex $m$ across incident edges induces off-diagonal edge covariance. For each Tier A or Tier B edge $e = (i -> j)$ with finite second moments and i.i.d. endpoint draws of sizes $N_i, N_j$, the estimator admits the asymptotically linear expansion
$
  hat(Delta)_e - Delta_e = 1 / N_i sum_(n=1)^(N_i) psi^*_(e, i)(theta_(i, n)) + 1 / N_j sum_(n=1)^(N_j) psi^*_(e, j)(theta_(j, n)) + o_p(N^(-1/2)).
$ <eq:if-expansion>
For Tier A Direct IS, $hat(psi)_(e, i, n) = N_i tilde(w)_(e, n) - 1$ and $hat(psi)_(e, j, n) equiv 0$. For Tier B BAR with $s_1 = N_i / (N_i + N_j)$, $s_2 = N_j / (N_i + N_j)$, $f_1(l; r) = (s_1 e^(r - l) + s_2)^(-1)$, and $f_2(l; r) = (s_1 + s_2 e^(l - r))^(-1)$, the centered plug-in influence vectors at converged root $hat(r)$ are
$
  hat(psi)_(e, i, n) = +(f_1(l_(1, n); hat(r)) - bar(f)_1) / bar(f)_1, quad
  hat(psi)_(e, j, n) = -(f_2(l_(2, n); hat(r)) - bar(f)_2) / bar(f)_2.
$ <eq:bar-if>
Stacking centered vectors incident to vertex $m$ into $hat(Psi)_m in RR^(|E| times N_m)$ gives the lag-zero i.i.d. covariance
$
  hat(Sigma)_(Delta, "IF") = sum_(m=1)^M 1 / (N_m (N_m - 1)) hat(Psi)_m hat(Psi)_m^top.
$ <eq:edge-cov-iid>
We take the elementwise diagonal maximum against each edge's reported variance $hat(v)_e$ (yielding $hat(Sigma)_(Delta, "diag-max")$, incorporating Tier C variances and $10^(-6)$ variance floors), then apply decaying $O(N^(-1/2))$ shrinkage $alpha_N = min(0.08, N_"eff"^(-1/2))$ and jitter $epsilon_N = 10^(-8) / N_"eff"$:
$
  hat(Sigma)_Delta = (1 - alpha_N) hat(Sigma)_(Delta, "diag-max") + alpha_N diag(hat(Sigma)_(Delta, "diag-max")) + epsilon_N I.
$ <eq:edge-cov>
Because $alpha_N -> 0$ and $N epsilon_N -> 0$, Tier A/B graphs satisfy $N hat(Sigma)_Delta ->^p V_Delta$ without asymptotic shrinkage bias. For finite $N$, we report the sandwich covariance of $hat(z)_"rel"^"GLS" = A hat(Delta)$ (with $A := L_(hat(Omega))^+ B^top hat(Omega)$ and $hat(Omega) = hat(Sigma)_Delta^(-1)$):
$
  hat(Sigma)_"sandwich" = A hat(Sigma)_(Delta, "diag-max") A^top = L_(hat(Omega))^+ B^top hat(Omega) hat(Sigma)_(Delta, "diag-max") hat(Omega) B L_(hat(Omega))^+.
$ <eq:sandwich-cov>
When vertex $m$ comes from $C_m$ independent MCMC chains, we replace $hat(Psi)_m hat(Psi)_m^top$ with the within-chain multivariate Bartlett (Newey-West HAC) long-run covariance using Andrews' AR(1) plug-in bandwidth $B_c$ (Appendix B):
$
  hat(S)_(m, "HAC") = sum_(c=1)^(C_m) ( hat(Psi)_(m, c) hat(Psi)_(m, c)^top + sum_(ell=1)^(B_c) (1 - ell / (B_c + 1)) (hat(Gamma)_(m, c)(ell) + hat(Gamma)_(m, c)(ell)^top) ).
$ <eq:edge-cov-hac>
Tier C SMC enters @eq:edge-cov only on the diagonal, ignoring endpoint-induced cross-edge covariance on Tier C edges.

Let $B in RR^(|E| times M)$ be the directed incidence matrix ($B_(e, j) = +1$, $B_(e, i) = -1$ for $e = (i -> j)$), $Omega = Sigma_Delta^(-1)$, and $L_Omega = B^top Omega B$ the Generalized Graph Laplacian with spectral pseudoinverse $L_Omega^+$ (rank $M - 1$ checked via eigenvalue cutoff in Appendix B).

#proposition(title: "Oracle Generalized GLS Optimality and Asymptotic Equivalence (Aitken / Gauss-Markov)")[
  Let $G = (V, E)$ be connected with $hat(Delta) = B z_"true" + eta$, $EE[eta] = 0$, $Cov(eta) = Sigma_Delta succ 0$, $Omega = Sigma_Delta^(-1)$, and $L_Omega = B^top Omega B$. Then:
  1. $hat(z)_"rel"^"GLS" = L_Omega^+ B^top Omega hat(Delta)$ is the unique BLUE of every contrast $a^top z_"true"$ ($a^top bold(1) = 0$) and attains the Cramér-Rao bound $a^top L_Omega^+ a$ in the Gaussian edge-summary experiment $hat(Delta) tilde.op Normal(B z_"true", Sigma_Delta)$.
  2. For any diagonal precision $W_E = diag(1 / v_e)$, $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$ on $bold(1)^perp$, with strict inequality whenever $op("im")(Sigma_Delta W_E B) subset.eq.not op("im")(B)$.
  3. If $sqrt(N)(hat(Delta) - B z_"true") ->^d Normal(0, V_Delta)$ with $V_Delta succ 0$ and $N hat(Sigma)_Delta ->^p V_Delta$, then $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$.
]

Part 3 establishes the limiting normal law on Tier A/B graphs (not finite-sample moment convergence); finite Tier C replicates and variance floors remain working approximations tested empirically in Section 4.2. Under $eta tilde Normal(0, Sigma_Delta)$, residuals $r = hat(Delta) - B hat(z)_"rel"^"GLS"$ satisfy $Q_"cycle" = r^top Omega r tilde chi^2_(|E| - M + 1)$. Each fundamental cycle $C$ has signed _holonomy_ $c_C^top hat(Delta)$ and standardized holonomy $h_C = (|c_C^top hat(Delta)|) / sqrt(c_C^top hat(Sigma)_Delta c_C)$.

== Exact profile-GLS leave-one-edge-out blame localization

Define the residual precision $M_Omega := Omega - Omega B L_Omega^+ B^top Omega$, precision-weighted residuals $u := M_Omega hat(Delta) = Omega r$, and diagonal-GLS hat matrix $H := W_E^(1/2) B L_(W_E)^+ B^top W_E^(1/2)$.

#proposition(title: "Profile-GLS Leave-One-Edge-Out Blame Distribution (Mean-Shift Outlier Model)")[
  Let $G = (V, E)$ be connected with known $Sigma_Delta succ 0$ and $hat(Delta) = B z_"true" + delta e_k + eta$, $eta tilde Normal(0, Sigma_Delta)$, for a prespecified edge $k in E$. Then:
  1. $(M_Omega)_(k k) > 0$ iff $G without {k}$ is connected; hence $(M_Omega)_(k k) > 0$ for all $k in E$ iff $G$ is 2-edge-connected.
  2. Whenever $(M_Omega)_(k k) > 0$, profiling out $(z, delta)$ yields marginal precision $(Sigma_(-k, -k))^(-1)$ on $hat(Delta)_(-k)$, shift estimator $hat(delta)_k = (Omega r)_k / (M_Omega)_(k k)$, and reduction $Q_"cycle" - Q_"cycle"^((-k)) = ((Omega r)_k)^2 / (M_Omega)_(k k)$.
  3. Under $H_0: delta = 0$ for prespecified $k$, the studentized profile-GLS blame score
  $
    t_k^"blame" := (|hat(delta)_k|) / sqrt(Var(hat(delta)_k)) = (|(Omega r)_k|) / sqrt((M_Omega)_(k k))
  $
  follows $|Normal(0, 1)|$, reducing to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E$.
]

Because $M_Omega = C^top (C Sigma_Delta C^top)^(-1) C$ for any fundamental cycle matrix $C$, any two edges with $c_(:, e_1) = plus.minus c_(:, e_2)$ (a 2-edge cut) have identical $|t_(e_1)^"blame"| = |t_(e_2)^"blame"|$ for every $Sigma_Delta succ 0$. Full-covariance GLS cannot break structural ties; we compute equivalence classes from $C$ (tolerance $10^(-8)$), report unique-hit, tied-hit, and shortlist rates separately, and expand top-3 on-demand directional audits across boundary ties. Combined scores $z_k^"comb" = Phi^(-1)(1 - 1/2 exp(-((t_k^"blame")^2 + (z_k^"bi")^2) / 2))$ serve strictly as unadjusted ranking scores.

== Two-phase holonomy refinement and incremental online attachment

To prevent selective-inference bias @taylor2015statistical, Algorithm 1 separates Phase-1 planning ($kappa_"plan"$) from Phase-2 execution ($kappa_"exec" perp kappa_"plan"$), freezing topology, pseudo-priors, tiers, and SMC scales inside an immutable plan $Pi$. Incremental online attachment ($M -> M + 1$) connects each new model to its $k in {2, 3}$ closest Bhattacharyya neighbors, adding $k - 1 >= 1$ independent cycles while reading only cached Phase-1 pilot metadata (Appendix B).

#algorithm(title: "Two-Phase Generalized Cycle-Closure Perturbation Graph")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase-1 pilot draws ($kappa_"plan"$), independent Phase-2 execution draws ($kappa_"exec" perp kappa_"plan"$), $tau_"hol" = 3.0$, max rounds $K_"ref" = 3$, mixture count $C >= 1$.
  1. *Phase 1 (Planning, $kappa_"plan"$):* Build 2-edge-connected graph $G = (V, E)$ via @eq:edge-cost. Fit conditional Student-$t_5$ @eq:cond-student-t (or @eq:cond-mix-t) pseudo-priors and frozen SMC scales; route edges across Tiers A, B (optional Warp-III trial), and C.
  2. Solve Generalized GLS on pilot estimates. While $max_C h_C > tau_"hol"$ or $max_e z_e^"bi" > tau_"hol"$ (up to $K_"ref"$ rounds), upgrade $e^* = op("arg max")_e z_e^"comb"$, re-estimate on pilot draws, and re-solve. Freeze plan $Pi = (G, {q_e}, {"tier"_e})$ with pilot-only diagnostics.
  3. *Phase 2 (Execution, $kappa_"exec"$):* Execute every edge in $Pi$ once on fresh Phase-2 draws, assemble $hat(Sigma)_Delta$ (using @eq:edge-cov-hac when chain IDs are supplied), solve $L_(hat(Omega))^+ B^top hat(Omega) hat(Delta)$, and return $hat(z)_"rel"^"GLS"$, $hat(Sigma)_"sandwich"$, and execution diagnostics.
]

#theorem(title: "Consistency Under a Fixed Frozen Plan")[
  Let $Pi = cal(A)(kappa_"plan")$ be any static graph topology, pseudo-prior family, and tier assignment produced once from Phase-1 pilot draws and held fixed as Phase-2 budget $N -> infinity$. If Phase-2 draws and subkeys ($kappa_"exec"$) are independent of $kappa_"plan"$, each Phase-2 edge estimator is conditionally consistent ($hat(Delta)_e^((2)) ->^p Delta_e$), and $kappa(hat(Omega)^((2))) = O_p(1)$, then $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$.
]

Theorem 1 establishes consistency only (not post-selection interval validity after Phase-1 refinement or asymptotic calibration of Tier C pooling, Bartlett HAC, or $z_e^"bi"$); those properties are evaluated empirically below.

= Empirical evaluation

== Experimental setup

We evaluate our double-precision JAX implementation on a 16-model Bayesian hierarchical regression family ($M = 16$, $120$ pairwise log-BFs, $d_m in [11, 17]$) with analytical log-evidences. Every model combines a shared 10D curved non-Gaussian block $u in RR^10$ (five coupled Rosenbrock pairs, $b = 6.0$, $log Z_u = 0$) with $N_"obs" = 120$ linear regression observations ($sigma_y = 0.85$) across nested main effects, interactions, quadratic terms, and priors. Posterior model probabilities use $P(M_m) = 1 / M$ with $op("TVD")(hat(p), p) = 1/2 sum_m |hat(p)_m - p_m|$.

In the 16-model fixture, $u$ is independent of $(beta, y)$ and exact i.i.d. endpoint draws (pilot size $max(192, N/2)$, execution size $N$) are supplied without counting MCMC cost. To bracket both regimes, we include: (a) a _Factored Independent Bridge_ that analytically removes $u$, (b) a 6-model _Coupled-Rosenbrock Control_ where $u$ is conditionally shifted by $0.35 bar(beta)$ ($p(u | beta)$ integrates to $1$ at every $beta$), and (c) an 8-model _16D Coupled Funnel-and-Curved Control_ ($28$ pairs, 12 seeds, $N = 512$, matched $44,501$ evals) combining a log-scale hyperparameter $v | beta tilde Normal(0.25 bar(beta), 0.75^2)$, nine Neal-funnel effects $z_k | v tilde Normal(0, e^v)$, and three coupled Rosenbrock pairs (6D) shifted by $0.25 bar(beta)$.

Across $N in {256, 512, 1024}$ and 20 seeds (60 runs, 1,500 cyclic edge executions), we compare the seven methods in @tab:bench plus covariance-tuned BlackJAX Adaptive SMC at $N = 512$ (5 seeds, 512 particles, target ESS $0.75$, 8 RMH steps, $beta_"end" = 1.0$). All 1,500 cyclic edges routed cleanly: 224 to Tier A (100% equal-dimension and bidirectional-checked), 1,276 to Tier B (100% converged to $10^(-10)$), and 0 to Tier C.

== Multi-model accuracy, coupled-block controls, and calibration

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
  caption: [Multi-model Bayesian evidence benchmark on the 16-model family (120 pairwise log-BFs; mean $plus.minus$ cross-seed SD over 20 seeds). Diag. GLS reports its own Laplacian solve time (0.001 s) on the shared edge estimates; Gen. GLS at $N = 256$ includes first-call JAX JIT compilation on the initial seed.],
) <tab:bench>

On the 16-model family (@fig:rmse, @fig:tvd, @tab:bench), FEP Generalized GLS at $N = 1024$ cuts pairwise log-BF RMSE by 6.6× over Gaussian Independent Bridge ($0.0238$ vs. $0.1580$ nats) and 6.4× over Independent Warp-III ($0.1531$ nats; TVD $0.0020$ vs. $0.0253$ and $0.0321$). Mirror-whitening removes skewness but cannot flatten quadratic Rosenbrock curvature, whereas FEP edges cancel shared curvature directly. Against BlackJAX Adaptive SMC at $N = 512$ ($1.7903 plus.minus 0.5114$ nats, TVD $0.1352$, $2.13 times 10^6$ evals), FEP achieves 44.4× lower RMSE at 29.0× fewer evaluations. Adding 10 cycle chords lowers RMSE by 26% to 39% over the Spanning Tree at fixed $N$, but at matched evaluations ($N = 1024$ tree vs. $N = 512$ cyclic: $0.0341$ vs. $0.0403$ nats), cycles act primarily as a diagnostic investment rather than an accuracy gain per evaluation. Paired RMSE differences between Generalized GLS and Diagonal GLS are indistinguishable from zero ($+0.0005 plus.minus 0.0004$ at $N = 1024$, 9/20 wins), while Generalized GLS wins TVD on 17/20 seeds at $N = 256$ and shows conservative $Q / "df"$ ($0.78$ at $N = 1024$).

_Controls._ When the separable 10D block is factored out analytically, Factored Independent Bridge reaches $0.0039$ nats at $N = 1024$ (6× below FEP). When the block is coupled to $beta$ and cannot be factored out, FEP retains strong gains: on the 6-model Coupled-Rosenbrock Control (12 seeds, $N = 512$, $27,648$ evals), FEP reaches $0.0460 plus.minus 0.0196$ nats (TVD $0.0019$) vs. $0.2045$ (Gaussian Bridge, 4.44× worse), $0.1736$ (Warp-III, 3.77× worse), and $0.9337$ (BlackJAX Adaptive SMC, 20.3× worse at 27.9× more evals). On the harder 8-model 16D Coupled Funnel-and-Curved benchmark (12 seeds, $N = 512$, matched $44,501$ evals), FEP achieves $0.0446 plus.minus 0.0233$ nats RMSE (TVD $0.0025 plus.minus 0.0012$, $Q / "df" = 0.899$), beating Independent Warp-III ($0.1391 plus.minus 0.0388$ nats, TVD $0.0204$) by 3.12× in RMSE and 8.0× in TVD, and Gaussian Bridge ($0.1354$ nats, TVD $0.0171$) by 3.04× in RMSE.

_Uncertainty calibration (80 fixed-plan execution draws, 6-model graph, $N = 512$, $"df" = 4$)._ Under i.i.d. draws, decaying shrinkage @eq:edge-cov ($alpha_N = 0.0442$) with sandwich covariance @eq:sandwich-cov achieves 95.4% nominal 95% contrast coverage (vs. 94.8% at fixed $alpha = 0.08$), mean $Q / "df" = 0.854 plus.minus 0.659$, and empirical $alpha = 0.05$ cycle test size 3.75% (3/80). Under 4 stationary AR(1) chains ($rho = 0.70$, $L_c = 128$), lag-zero sandwich covariance collapses to 72.3% coverage ($Q / "df" = 4.12$, 66.25% rejection); enabling within-chain Bartlett HAC @eq:edge-cov-hac restores 87.5% coverage, lowers $Q / "df"$ to $1.44 plus.minus 0.98$, and cuts rejection to 13.75% (11/80, reflecting lag truncation on short 128-draw chains).

== Fault localization and sampler mode-drop detection

We test blame localization first on a 29-edge, 14-cycle graph ($N = 512$; 21 equivalence classes, 12 edges in 4 multi-edge tie classes) across 60 paired single-edge bias injections ($delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats), with an on-demand directional audit triggered on top-3 LOEO suspects (expanding across boundary ties) when $max_C h_C > 3.0$.

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 95%),
  caption: [Tie-aware Top-1 localization rates (tolerance $10^(-8)$) in the controlled single-edge injected-bias stress test on the 29-edge, 14-cycle graph (12 paired trials per bias level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Tie-aware single-edge injected-bias stress test on the 29-edge, 14-cycle graph (12 paired trials per bias level; spanning-tree alarm is 0% by construction). Audit Evals reports actual on-demand directional IS evaluations per trial.],
) <tab:fault>

In @fig:blame and @tab:fault, Diagonal-GLS and Generalized GLS LOEO achieve identical localization once ties are handled at $10^(-8)$: for $delta >= 1.0$ nat (36 trials), both reach 63.9% unique Top-1 (23/36) and 100.0% tied Top-1 (36/36). Auditing an average of $3.33$ suspect edges ($6,827$ calls vs. $59,392$ graph-wide) breaks every structural tie, reaching 100.0% unique Top-1 (36/36) on $delta >= 1.0$ nat and 97.9% (47/48) across all corruptions. On fresh blinded runs, clean executions trigger $max_C h_C > 3.0$ in 2/24 (8.3%) trials (unadjusted across 14 cycles); blinded single-edge intercept shifts ($+1.25$) alarm on 10/12 (83.3%) trials with 8/10 detected unique Top-1; and blinded shared-vertex slope shifts ($+0.65$) alarm on 12/12 (100%) trials via asymmetric edge responses (whereas coherent vertex shifts $B b$ remain structurally invisible).

_Configured sampler mode-drop localization._ Without additive bias injection, we evaluate an 8-model, 15-edge, 8-cycle graph (0 tied edges) in $RR^4$ pairing 4 unimodal models (mode $+$ at $+3.2 bold(e)_1$, $sigma = 0.45$) with 4 bimodal models ($plus.minus 3.2 bold(e)_1$, $> 14 sigma$ barrier, $w_+ in {0.20, 0.25, 0.30, 0.35}$, $N = 512$, 24 trials/condition, all-BAR plan with chain-ID HAC for NUTS). Pilot and non-corrupted draws are exact; corrupting one vertex at a time tests single-vertex trapping (if every bimodal vertex trapped identically, each edge would shift coherently by $B b$ with $b_m = log w_m$ and zero holonomy).

#figure(
  include "../results/tables/tab7_real_mode_drop.typ",
  caption: [Configured sampler mode-drop localization on the 8-model, 15-edge, 8-cycle bimodal graph ($N = 512$, 24 trials per condition; exact pilot and non-corrupted vertex draws, all-BAR plan with chain-ID Bartlett HAC on NUTS).],
) <tab:real-md>

In @tab:real-md, clean BAR runs yield 0/24 false alarms (median $max_C h_C = 1.56$), and the bidirectional Tier A pilot guard removes equal-dimension unimodal-to-bimodal mode-drop routing (cutting clean alarms from 6/24 to 0/24). Forcing one unimodal-bimodal edge to unidirectional Tier C SMC (16 temperatures, 3 moves) yields 0/12,288 negative-mode particles (mean $|"bias"| = 1.112$ nats); holonomy alarms on 24/24 trials, and both LOEO and on-demand BAR auditing achieve 24/24 (100.0%) unique Top-1 edge localization. When one bimodal vertex is sampled by BlackJAX NUTS with all 4 chains ($4 times 128$ draws) initialized in mode $+$, all chains trap with 0.0% negative-mode occupancy and 0 divergences. Split-$hat(R)$ cannot detect an unvisited mode (its 19/24 exceedances above $1.01$ reflect 128-draw noise; unsplit $hat(R)$ exceeds $1.01$ in 1/24 trials). Cycle-closure holonomy catches 24/24 (100.0%) single-vertex NUTS drops, puts an incident edge in the Top-3 shortlist in 24/24 trials, and degree-normalized mean incident LOEO blame localizes the failing vertex Top-1 in 17/24 (70.8%) trials overall and 17/18 (94.4%) on non-hub vertices (missing all 6 trials at the degree-5 hub due to degree dilution).

== Real-data validation and the Warp-III boundary

We evaluate three real-data non-conjugate benchmarks using batched BlackJAX NUTS (12 chains/model, 0 divergences, 3 replicates) against high-precision quadrature/Sobol references (max SE $<= 1.07 times 10^(-4)$).

_16-model `posteriordb` sblrc-blr lattice ($120$ pairs, $d in {3, 4, 5}$, $N_"obs" = 100$, $max hat(R) = 1.0027$)._ Crossing four predictor subsets, Gaussian vs. $t_4$ likelihoods, and two prior scales (@tab:sota), Standard FEP (Gen. GLS, HAC) achieves $0.0706 plus.minus 0.0487$ nats RMSE, beating BlackJAX Adaptive SMC ($0.6129$ nats) by 8.68× at 20.6× fewer bridge calls (7.01× fewer total calls including NUTS warmup/sampling) and beating the Spanning Tree ($0.1163$ nats) by 1.65×. Enabling adaptive Warp-III upgrades 2 edges/replicate (+9.8% calls) and halves FEP RMSE to $0.0341 plus.minus 0.0406$ nats (TVD $0.00037$). However, because these low-$d$ unimodal posteriors lack shared curved nuisance blocks, Independent Warp-III ($0.0093$ nats, $32,768$ calls) is 3.7× more accurate and 4.2× cheaper.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Non-conjugate 16-model lattice validation on `posteriordb` sblrc-blr (120 pairwise log-BFs, 3 replicates) against independent quadrature/Sobol references. Scalar Calls reports bridge density calls for FEP/bridge methods and logical target calls for SMC (2,573,824). Separately, batched 12-chain NUTS uses 150,719 warmup and 91,707 sampling gradient steps per replicate (14.58 s/rep). Steady (s) reports post-JIT steady-state graph/bridge/SMC wall time.],
) <tab:sota>

_20-model sblrc-blr 478.5-nat posterior chasm ($190$ pairs, 36 edges, 17 cycles, $max hat(R) = 1.0143$)._ Adding the 5-predictor models creates a 478.51-nat chasm (scale mode $sigma$ contracts 80.7-fold from $83.49$ to $1.0345$) joined to the 16-model island by a 2-edge cut (@tab:chasm). Linear Tier C suffers weight collapse ($188.02$ nats RMSE, worst error $356.96$ nats), yet $Q / "df"$ stays $2.29$ to $3.88$ because cycle closure is blind to offsets common to both cut edges. Frozen-Phase-1 ESS-adaptive Tier C ($K approx 90$ RMH steps or $K approx 128$ Precond-HMC steps, replicates partitioned across both execution chains) cuts RMSE to $0.7403$ nats (RMH) and $0.1055 plus.minus 0.0522$ nats (Precond-HMC, worst error $0.2604$ nats, $Q / "df" = 1.03$, at $15.90 times 10^6$ calls). Forward-reverse $z_e^"bi"$ still exceeds $3.0$ on all six adaptive runs ($10.21$ to $23.68$). Meanwhile, Independent Warp-III achieves $0.0144$ nats RMSE (worst $0.0624$) at 388× fewer calls ($40,960$).

#figure(
  include "../results/tables/tab8_sblrc_20model_chasm.typ",
  caption: [20-model `posteriordb` sblrc-blr chasm benchmark (190 pairwise log-BFs, 3 replicates) bridging the 478.51-nat 5-predictor posterior chasm. ESS-adaptive Tier C SMC discovers and freezes the temperature ladder and per-step Cholesky proposals on Phase-1 pilot draws (target ESS 0.85, 16 RMH steps; target ESS 0.92, 6 Precond-HMC steps of 4 leapfrogs; zero refinement rounds vs. 3 for the linear arm), with bidirectional replicates partitioned across both execution chains. Mean (Worst) Max Err reports the 3-replicate mean of per-run maxima alongside the worst observed error; Max Bi. z reports the range of maximum forward-reverse discrepancy scores.],
) <tab:chasm>

_Linespots Runtime 8-model case study ($28$ pairs, 14 edges, 7 cycles, $N = 486$, $d in [4, 10]$, $max hat(R) = 1.0053$)._ Crossing four nested fixed-effects specifications with lognormal vs. shifted lognormal (`brms`-style data-dependent shift $delta = y_min u$, $u tilde op("Beta")(1, 3)$; cross-family log-BFs compare empirical-Bayes normalizers rather than generative marginal likelihoods, with 1D/2D quadrature max SE $1.16 times 10^(-7)$) creates a $+247.8$-nat M1-to-M2 jump across a 2-edge cut (@tab:linespots). Adaptive Warp-III isolates only those two edges in Tier C, and ESS-adaptive Tier C (RMH) cuts RMSE from $48.11$ nats (linear) to $0.0960 plus.minus 0.0552$ nats ($Q / "df" = 1.59$, $p approx 0.04$), beating BlackJAX Adaptive SMC ($2.9284$ nats) by 30.5× in RMSE and 72.6× in TVD. Again, on this unimodal fixed-effects family, Independent Warp-III is 7.9× more accurate ($0.0122$ nats) and 262× cheaper ($16,384$ calls).

#figure(
  include "../results/tables/tab9_linespots_8model.typ",
  caption: [Real-world Linespots Runtime 8-model graph (28 pairwise log-BFs, $N = 486$, 3 replicates) against 1D/2D quadrature references for the implemented empirical-Bayes targets (max SE $1.16 times 10^(-7)$). Mean (Worst) Max Err reports the 3-replicate mean of per-run maxima alongside the worst observed error; BlackJAX Adaptive SMC starts from $Normal(0, 3^2 I)$ on unconstrained coordinates.],
) <tab:linespots>

_Secondary ablations (Appendix C)._ Three supporting studies in Appendix C verify that: (i) equal-weight bidirectional Tier C SMC cuts RMSE by 86% on a $-52.59$-nat edge ($5.57 -> 0.77$ nats) while outperforming estimated IVW ($3.23$ nats) and flagging 12/12 hard runs; (ii) $C = 2$ conditional mixture Student-$t$ pseudo-priors cut bimodal-edge RMSE by 3.25× to 4.53× when both modes appear in pilot draws, but cannot recover a mode absent from the pilot; and (iii) incremental online attachment ($M = 12 -> 16$) cuts cumulative evaluations by 8.09× over repeated full rebuilds while matching fresh 31-edge replay accuracy.

= Discussion and limitations

Five limitations bound the scope of FEP perturbation graphs:

1. _Pilot-dependent multimodal proposals._ The $C = 2$ conditional mixture Student-$t$ uses a user-selected component count and constant weights $pi_c$; it cannot discover modes missing from pilot draws (Appendix C), and strongly $theta_S$-dependent mode weights require richer conditional proposals or Tier C SMC.
2. _Finite-sample covariance approximations._ Decaying shrinkage @eq:edge-cov, sandwich covariance @eq:sandwich-cov, and Bartlett HAC @eq:edge-cov-hac restore calibration on Tier A/B graphs (95.4% i.i.d. coverage; $72.3\% -> 87.5\%$ AR(1) coverage), but short 128-draw chains suffer lag truncation (13.75% rejection) and finite Tier C replicate counts remain a working diagonal approximation.
3. _Structural diagnostic blind spots._ Coherent vertex-level bias $B b$ (e.g., all bimodal vertices trapped identically) has zero cycle sum ($c_C^top B b = 0$). Edges in the same structural equivalence class of $C$ tie identically under LOEO for any covariance, including 2-edge cuts across posterior chasms (blinding $Q / "df"$ to common cut offsets), requiring on-demand edge audits and graph-wise multiple-testing calibration beyond unadjusted $tau_"hol" = 3.0$.
4. _Clear BayesSort-style escalation boundary._ On all three unimodal low-$d$ real-data benchmarks (`posteriordb` 16-model, 20-model chasm, and Linespots), Independent Warp-III beats FEP graphs in both RMSE ($0.0093$ vs. $0.0341$, $0.0144$ vs. $0.1055$, $0.0122$ vs. $0.0960$ nats) and cost (4.2× to 388× fewer calls). FEP graphs should be reserved for model families sharing coupled non-Gaussian latent blocks (such as our 16D funnel-and-curved benchmark, 3.12× lower RMSE and 8.0× lower TVD). Future work should pair FEP graphs with escorted nonequilibrium bridges (Crooks work-BAR @crooks2000path @shirts2003equilibrium) to resolve chasm $z_e^"bi"$ alarms and per-vertex Stein discrepancies to catch coherent sampler traps.
5. _Memory footprint._ Incremental attachment caches per-node draws and influence vectors ($O(|E| N)$ floats), requiring pruning in long discovery loops.

= Conclusion

FEP-style cycle-closure perturbation graphs bring shared-structure variance cancellation and cycle-consistency diagnostics to trans-dimensional Bayesian model selection. Combining conditional Student-$t$ (and mixture) dimension-lifting bridges, a 3-tier edge router, chain-aware Bartlett HAC GLS with sandwich covariance, tie-aware LOEO blame scoring, and two-phase planning-execution separation, the framework cuts pairwise log-BF RMSE by 3.0× to 6.6× over independent bridges when models share coupled 10D Rosenbrock or 16D funnel-and-curved latent blocks, achieves 95.4% i.i.d. contrast coverage, and detects 24/24 unidirectional SMC edge drops and 24/24 single-vertex NUTS mode drops. Because Independent Warp-III remains faster and more accurate on unimodal low-dimensional real-data models, FEP cycle-closure graphs are best deployed as an escalation tier when competing models share high-dimensional coupled non-Gaussian latent blocks.

#heading(level: 1, numbering: none)[Appendix A: Proofs]

*Proof of Proposition 1.* Since $ptilde_i(theta_S, theta_(i without j)) >= 0$ and $q_(j without i)(theta_(j without i) | theta_S) >= 0$ are measurable non-negative functions on $Theta_i times RR^(d_(j without i))$, Tonelli's theorem gives
$
  integral_(Theta_(i j)) tilde(P)_i^((i j))(theta_(i j)) dif theta_(i j)
  = integral_(Theta_i) ptilde_i(theta_S, theta_(i without j)) ( integral_(RR^(d_(j without i))) q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i) ) dif theta_S dif theta_(i without j)
  = Z_i.
$
Integrating out $theta_(i without j)$ identically gives $integral_(Theta_(i j)) tilde(P)_j^((i j))(theta_(i j)) dif theta_(i j) = Z_j$, so the log-ratio equals $Delta_(i j)$ independently of $q_(j without i)$ and $q_(i without j)$. #h(1fr) $square$

*Proof of Proposition 2.* For any linear unbiased contrast estimator $c^top hat(Delta)$ of $a^top z_"true"$ ($a^top bold(1) = 0$), unbiasedness requires $B^top c = a$. Minimizing $Var(c^top hat(Delta)) = c^top Sigma_Delta c$ subject to $B^top c = a$ yields $Sigma_Delta c = B lambda$, hence $c = Omega B lambda$ and $L_Omega lambda = a$. Since $G$ is connected and $Omega succ 0$, $op("ker")(L_Omega) = op("span")(bold(1))$ and $a perp bold(1)$, giving $lambda = L_Omega^+ a$, $c_* = Omega B L_Omega^+ a$, and variance $a^top L_Omega^+ a$. Under $hat(Delta) tilde Normal(B z_"true", Sigma_Delta)$, the Fisher information on $bold(1)^perp$ is $L_Omega$, establishing the Cramér-Rao bound. For Part 2, $c_"diag" = W_E B L_(W_E)^+ a$ satisfies $B^top c_"diag" = a$, so Gauss-Markov optimality implies $c_*^top Sigma_Delta c_* <= c_"diag"^top Sigma_Delta c_"diag"$ for all $a perp bold(1)$, with equality for all $a$ iff $op("im")(Sigma_Delta W_E B) subset.eq op("im")(B)$. For Part 3, let $hat(V)_Delta = N hat(Sigma)_Delta ->^p V_Delta succ 0$. The factor $N$ cancels in $L_(hat(Omega))^+ B^top hat(Omega) = (B^top hat(V)_Delta^(-1) B)^+ B^top hat(V)_Delta^(-1)$, so continuous mapping and Slutsky's theorem yield $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$. #h(1fr) $square$

*Proof of Proposition 3.* Since $M_Omega B = 0$ and $M_Omega Sigma_Delta M_Omega = M_Omega$, $(M_Omega)_(k k) = 0$ iff $e_k in op("im")(B)$, i.e., iff $k$ is a cut-edge. Profiling out $z$ in $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ gives $(hat(Delta) - delta e_k)^top M_Omega (hat(Delta) - delta e_k) = Q_"cycle" - 2 delta u_k + delta^2 (M_Omega)_(k k)$, yielding $hat(delta)_k = u_k / (M_Omega)_(k k)$ and $Q_"cycle"^((-k)) = Q_"cycle" - u_k^2 / (M_Omega)_(k k)$ @cook1977detection @belsley1980regression; minimizing over $delta$ first yields the Schur-complement precision $(Sigma_(-k, -k))^(-1)$. Under $H_0$, $u = M_Omega eta$ has $Cov(u) = M_Omega$, giving $t_k^"blame" tilde |Normal(0, 1)|$, which simplifies to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E$. #h(1fr) $square$

*Proof of Theorem 1.* Because $Pi$ depends only on Phase-1 pilot draws and $kappa_"plan"$, independence of Phase-2 draws and $kappa_"exec"$ leaves the conditional distribution of Phase-2 estimates unchanged. By Proposition 1, every lifted edge in $Pi$ preserves $Delta_e = log(Z_j / Z_i)$. Conditional on $Pi$, $hat(Delta)^((2)) ->^p B z_"true"$ and $\|(B^top hat(Omega)^((2)) B)^+ B^top hat(Omega)^((2))\|_2 = O_p(1)$ (by bounded condition number of $hat(Omega)^((2))$ on connected $G$), so $hat(z)_"rel"^((2)) - P_(bold(1)^perp) z_"true" ->^p 0$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Implementation and Numerical Safeguards]

*Tier A PSIS and bidirectional check.* Our Pareto shape estimator centers log-weights before range checking, fits the Zhang-Stephens generalized Pareto profile likelihood at posterior-mean scale $hat(theta)$ with Vehtari-ArviZ shrinkage $(n khat + 5)/(n + 10)$ toward $0.5$, and returns $+infinity$ on failed fits so the edge escalates to Tier B. Phase-1 routing uses the same pilot draws that fit pseudo-priors, so pilot overlap estimates are optimistic; the reverse Direct IS check requires $ESS/N >= 0.25$, $khat < 0.5$, and $|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)| / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)) <= 3.0$.

*Tier B BAR and Warp-III.* The BAR solver runs up to 200 centered fixed-point iterations with a bracketed `brentq` fallback, requiring $|h(hat(r))| <= 10^(-10)$; unconverged solves escalate to Tier C in Phase 1 and raise an error before GLS in Phase 2. Two-Sample Warp-III uses $4(N_i + N_j)$ density calls via frozen pilot Cholesky whitening (with fallback-only scale-aware ridge) and symmetric mirror-whitening.

*Tier C SMC and adaptive ladders.* Each direction pools $R = 4$ replicates via log-mean-exp, with directional variance set to the max of ratio-scale delta-method variance and replicate log-variance divided by $R$ (floored at $10^(-6)$). With two equal-length execution chains (20-model chasm), replicates partition evenly across both chains; single-chain pools slice contiguous blocks of chain 1. Adaptive Tier C uses ESS-adaptive bisection (target ESS $0.85$ for RMH or $0.92$ for Precond-HMC in whitened coordinates $q = L_k^(-1) x$, capped at 350 steps). If the cap binds before $beta = 1$, the planner executes the final step to $beta = 1$, flags cap exhaustion, and keeps forward-only pilot estimates (falling back to variance $1.0$ if nonfinite) separate from Phase-2 bidirectional measurements (no reported run hit the 350-step cap).

*GLS Laplacian, HAC bandwidth, and incremental attachment.* For @eq:edge-cov-hac, Andrews' AR(1) plug-in bandwidth $B_c = floor(1.1447 (hat(alpha)(1) L_c)^(1/3))$ is clipped to $[max(1, floor(L_c^(1/3))), min(L_c - 1, max(1, floor(L_c / 3)))]$ on chain $c$ of length $L_c$, scaled by $1/(N_m (N_m - 1))$. The spectral pseudoinverse $L_Omega^+$ verifies numerical rank $M - 1$ using cutoff $tau_"eig" = max(10^(-12), 10^(-11) lambda_max(L_Omega))$. Point estimates pin $hat(z)_0 = 0$, while covariances are returned in the centered gauge (contrast variances $(e_j - e_i)^top L_(hat(Omega))^+ (e_j - e_i)$ are gauge-invariant). In incremental attachment ($M -> M + 1$), selecting $k in {2, 3}$ Bhattacharyya neighbors ($O(M log M)$) adds $k$ edges $e_r = (u_r -> M + 1)$ and $k - 1 >= 1$ independent cycles $C_r = P(u_1 -> u_r) + e_r - e_1$; new-edge routing reads only cached Phase-1 pilot estimates, preserving invariance to cached Phase-2 outputs (requiring the arrival rule to be independent of prior Phase-2 outputs).

#heading(level: 1, numbering: none)[Appendix C: Secondary Ablations]

#heading(level: 2, numbering: none)[C.1 Bidirectional Tier C SMC: RMSE reduction and discrepancy alarms]

At matched compute ($50,176$ evals, 12 seeds, pilot-tuned scales), we compare Unidirectional, Bidirectional Equal-Weight @eq:bi-smc, and Bidirectional Inverse-Variance Weighting (IVW) on a hard prior-shifted edge ($Delta = -52.59$ nats) and a clean overlapped edge (@fig:tierc, @tab:tierc). On the hard edge, equal-weight pooling cuts RMSE by 86% ($5.57 -> 0.77$ nats; bias $-5.38 -> +0.41$) and beats estimated IVW ($3.23$ nats, SD $2.09$), with $z_e^"bi"$ flagging 12/12 hard runs (median $9.13$). On the clean edge, equal-weight pooling gives $0.0388$ vs. $0.0347$ nats (median $z_e^"bi" = 0.44$, 0/12 false alarms; 95% Clopper-Pearson upper bound 22.1%).

#figure(
  image("../results/figures/fig4_bidirectional_tier_c.svg", width: 92%),
  caption: [Matched-budget ($50,176$ evals, 12 seeds, pilot-tuned proposal scales) absolute log-BF error of Unidirectional, Bidirectional IVW, and Bidirectional Equal-Weight Tier C SMC on the hard prior-shifted edge.],
) <fig:tierc>

#figure(
  include "../results/tables/tab3_tier_c_bidirectional.typ",
  caption: [Matched-budget comparison of Unidirectional, Bidirectional Equal-Weight, and Bidirectional IVW Tier C SMC (12 seeds per regime, pilot-tuned scales), reporting mean signed bias, cross-seed SD, and RMSE separately.],
) <tab:tierc>

#heading(level: 2, numbering: none)[C.2 Multimodal conditional pseudo-priors and single-mode pilot failure]

On an analytically exact pair extending the 13D two-predictor model with a 2D sign-unidentified private block $eta$ coupled linearly to $(b_(x_1), b_(x_2))$ ($sigma_eta = 0.28$, $Delta_"true" = +2.35$ nats, $s in {1.2, 2.0, 3.0}$, 8 seeds, $N = 512$, converged BAR), the $C = 2$ conditional mixture Student-$t$ @eq:cond-mix-t keeps overlap $> 0.91$ (1.95× to 3.66× above unimodal) and cuts RMSE by 3.25× to 4.53× (@fig:bimodal, @tab:bimodal). Repeating $s = 3.0$ ($30.3 sigma$, 8 seeds) with pilot draws restricted to $+s$ (forced Tier B BAR, both modes in execution), mean overlap remains $0.625$ (unimodal) and $0.609$ (mixture) with 0/8 executions below $0.05$; neither proposal recovers the missing mode (RMSE $0.0604$ unimodal, $0.0734$ mixture).

#figure(
  image("../results/figures/fig5_bimodal_ablation.svg", width: 96%),
  caption: [Bimodal private-parameter edge ablation (8 seeds per regime, $N = 512$, both modes present in pilot): BAR overlap $hat(I)_(i j)$ (left) and log-BF RMSE (right) for unimodal Student-$t$ vs. $C = 2$ conditional mixture Student-$t$.],
) <fig:bimodal>

#figure(
  include "../results/tables/tab4_bimodal_ablation.typ",
  caption: [Unimodal vs. $C = 2$ conditional mixture Student-$t$ pseudo-priors on a bimodal private-parameter edge ($Delta_"true" = +2.35$ nats, $N = 512$, 8 seeds per separation, both modes sampled in pilot).],
) <tab:bimodal>

#heading(level: 2, numbering: none)[C.3 Incremental online model attachment ($M = 12 -> 16$ hot-reload)]

Starting from a cached 12-model graph ($N = 512$, 3 seeds), sequentially attaching models 13 through 16 ($k = 3$ neighbors/step) uses $32,768$ cumulative attachment evaluations vs. $265,216$ for four full rebuilds (8.09× reduction; $0.20$ s vs. $1.40$ s per step), though final edge counts differ (31 vs. 25 edges; @fig:inc, @tab:inc). At $M = 16$, Incremental Hot-Reload achieves $0.0197 plus.minus 0.0087$ nats RMSE vs. $0.0232 plus.minus 0.0083$ nats for Matched-Topology Fresh Replay on the identical frozen 31-edge plan ($59,392$ fresh evals) and $0.0334 plus.minus 0.0194$ nats for Full Graph Rebuild (25 edges).

#figure(
  image("../results/figures/fig6_incremental_attachment.svg", width: 96%),
  caption: [Sequential online model attachment ($M = 12 -> 16$, $N = 512$, 3 seeds): cumulative attachment-step evaluations excluding the cached $M = 12$ base build (left) and pairwise log-BF RMSE (right).],
) <fig:inc>

#figure(
  include "../results/tables/tab5_incremental_attachment.typ",
  caption: [Sequential $M = 12 -> 16$ incremental hot-reload ($k = 3$) vs. full graph rebuild, matched-budget independent bridge sampling (excluded 12-model base fit: $4,096$ proposal and $512$ posterior draws per model), and $M = 16$ (31-edge) Matched-Topology Fresh Replay (same frozen 31-edge plan and endpoint draws with fresh edge randomness; $N = 512$, mean over 3 seeds; Cum. Evals excludes the cached $M = 12$ base graph).],
) <tab:inc>

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
