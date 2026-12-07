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

Bayesian model discovery compares competing probabilistic programs across covariates, interactions, priors, and structure @box1976science @blei2014build @gelman2020bayesian @gandhi2025boxinggym @murphy2026model @yuh2026bayesian. Given $M$ models ${M_1, dots, M_M}$ with unnormalized posteriors $ptilde_m(theta_m) = p(y | theta_m, M_m) p(theta_m | M_m)$ on $Theta_m tilde.equiv RR^(d_m)$, comparison requires all $binom(M, 2)$ pairwise log-Bayes factors $Delta_(i j) = log(Z_j / Z_i)$ ($Z_m = integral_(Theta_m) ptilde_m(theta_m) dif theta_m$) and posterior probabilities $P(M_m | y) prop Z_m P(M_m)$.

Standard workflows estimate each $log Z_m$ independently via bridge sampling @meng1996simulating @gronau2020bridgesampling, nested sampling @skilling2006nested, or tempered SMC @zhou2016toward. This integrates shared non-Gaussian nuisance blocks $M$ times unless analytically separable, and provides no cross-model consistency check for biased bridges or trapped samplers.

Computational chemistry solved an analogous problem with relative Free Energy Perturbation (FEP) networks @wang2013modeling @wang2015accurate @xu2019optimal @ding2024cbayesmbar: molecules form graph vertices, alchemical bridges estimate pairwise $Delta Delta G_(i j)$ (using hybrid topologies @ries2022relative), and closed cycles check thermodynamic consistency ($sum_(e in C) Delta Delta G_e = 0$). Adapting FEP graphs to Bayesian model selection requires solving five problems: (1) _varying dimensions_ ($d_i != d_j$) without hand-crafted RJMCMC bijections @green1995reversible or infinite importance-weight variance; (2) _heterogeneous edge difficulty_, routing mild equal-dimension shifts to Direct IS and harder edges to bridge sampling or SMC; (3) _shared-node covariance and MCMC autocorrelation_ across incident edges; (4) _structural ties_ where edges with identical-up-to-sign columns in the cycle matrix $C$ tie identically under leave-one-edge-out (LOEO) scoring; and (5) _post-selection bias_ from re-running flagged edges on the same draws @taylor2015statistical.

Our FEP cycle-closure perturbation graphs address all five. Along each edge of a sparse 2-edge-connected graph ($|E| in [1.5 M, 2 M]$ for $M >= 4$), frozen conditional Multivariate Student-$t$ (or mixture) pseudo-priors lift both endpoints onto a common product space while preserving normalizing-constant ratios by Tonelli's theorem. A 3-tier router assigns edges to Direct IS (Tier A), Meng-Wong BAR with optional Phase-1 Warp-III @meng2002warp (Tier B), or pilot-tuned bidirectional SMC (Tier C). A Generalized Least Squares (GLS) Laplacian solver reconciles edges using aligned influence functions, decaying shrinkage, sandwich covariance, and within-chain Bartlett HAC covariance, paired with tie-aware profile-GLS LOEO blame scores and a strict two-phase split ($kappa_"plan" perp kappa_"exec"$).

= Related work

Optimal bridge sampling @meng1996simulating, path sampling @gelman1998simulating, trans-dimensional ratio estimation @chen1997estimating, work-based BAR @crooks2000path @shirts2003equilibrium, AIS @neal2001ais, and MBAR @geyer1994estimating @kong2003theory @tan2004likelihood @shirts2008statistically underpin modern evidence estimation. Single-model `bridgesampling` @gronau2020bridgesampling and tempered SMC @zhou2016toward @mlikota2022sequential estimate evidences separately, while phylogenetic stepping-stone methods @lartillot2006computing @baele2013accurate temper between model pairs. Trans-dimensional bridges include RJMCMC @green1995reversible, `aisRJ` @karagiannis2013annealed, Carlin-Chib product spaces @carlin1995bayesian, Godsill's composite space @godsill2001relationship, and Barker-Link conditional pseudo-priors @barker2013bayesian. Single-model diagnostics like PSIS-LOO @vehtari2017practical and power-scaling @kallioinen2024detecting neither estimate global Bayes factors nor check cycle consistency.

In computational chemistry, BAR @bennett1976efficient, MBAR @shirts2008statistically, and hybrid-topology guidelines @klimovich2015guidelines @pitera2012use @ries2022relative drive automated FEP networks @wang2013modeling @wang2015accurate. DiffNet @xu2019optimal optimizes variance allocation @pukelsheim1993optimal @ghosh2006growing, Yang et al. @yang2020optimal showed cyclic WLS beats trees, and `CBayesMBAR` @ding2024bayesmbar @ding2024cbayesmbar couples free energies via cycles. Algebraically, reconciliation is combinatorial Hodge decomposition @jiang2011statistical and weighted Laplacian inversion @spielman2011graph. Relative to chemistry FEP, MBAR, DiffNet, and `CBayesMBAR`, we add: (i) local pairwise conditional Student-$t$ (and mixture) dimension-lifting avoiding a global product space; (ii) edge-level influence-function and within-chain Bartlett HAC covariance without global MBAR coupling; and (iii) tie-aware profile-GLS LOEO blame @cook1977detection @belsley1980regression, bidirectional Tier C discrepancy scores, and two-phase selective-inference separation @taylor2015statistical.

= Mathematical formulation

Let ${M_1, dots, M_M}$ have unnormalized log-densities $ell_m(theta_m) = log ptilde_m(theta_m)$ on unconstrained $Theta_m tilde.equiv RR^(d_m)$ (bijective log-Jacobians folded into $ptilde_m$) and $Z_m = integral_(Theta_m) exp(ell_m(theta_m)) dif theta_m$. Let $P_(bold(1)^perp) := I - M^(-1) bold(1) bold(1)^top$. Proofs and safeguards appear in Appendices A and B.

== Conditional Student-$t$ dimension-lifting edge bridges

For directed edge $e = (i -> j)$, partition parameters into shared $theta_S in RR^(d_S)$, $M_i$-private $theta_(i without j) in RR^(d_(i without j))$, and $M_j$-private $theta_(j without i) in RR^(d_(j without i))$, forming $Theta_(i j) = RR^(d_S) times RR^(d_(i without j)) times RR^(d_(j without i))$. Frozen normalized conditionals $q_(j without i)(theta_(j without i) | theta_S)$ and $q_(i without j)(theta_(i without j) | theta_S)$ define lifted densities:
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

From $n$ Phase-1 pilot draws ${(theta_(S, t), theta_(P, t))}_(t=1)^n$ of $M_j$, we fit a ridge-regularized conditional Student-$t_nu$ ($nu = 5$, $lambda = 10^(-3)$, $c_"inf" = 1.15$, $epsilon = 10^(-4)$):
$
  mu_(P | S)(theta_S) &= hat(mu)_P + hat(A)(theta_S - hat(mu)_S), quad
  hat(A) = hat(Sigma)_(P S)(hat(Sigma)_(S S) + lambda I)^(-1), \
  hat(S)_"resid" &= 1 / (n - 1) sum_(t=1)^n r_t r_t^top = hat(Sigma)_(P P) - hat(A) hat(Sigma)_(S P) - lambda hat(A) hat(A)^top, \
  hat(Sigma)_(P | S) &= (nu - 2) / nu c_"inf"^2 hat(S)_"resid" + epsilon I,
$ <eq:cond-student-t>
with $r_t = (theta_(P, t) - hat(mu)_P) - hat(A)(theta_(S, t) - hat(mu)_S)$. Sampling $P_i^((i j))$ appends $theta_(j without i) tilde q_(j without i)(dot | theta_S)$ to existing $p_i$ draws in closed form. Identical factors on $theta_S$ cancel identically in $log tilde(P)_j^((i j)) - log tilde(P)_i^((i j))$; coupled factors retain partial cancellation. For multimodal private blocks, we generalize @eq:cond-student-t to a $C$-component ($C = 2$) conditional Mixture of Student-$t_nu$ densities fitted deterministically via 1st-PC quantile initialization and EM:
$
  q_"mix"(theta_P | theta_S) = sum_(c=1)^C pi_c \, t_nu (theta_P | mu_(P, c) + A_c (theta_S - mu_(S, c)), Sigma_(P | S, c)),
  quad pi_c > 0, quad sum_(c=1)^C pi_c = 1.
$ <eq:cond-mix-t>
By linearity, $integral q_"mix"(theta_P | theta_S) dif theta_P = 1$. Here $C$ is user-selected (default $1$) with constant $pi_c$; EM cannot discover modes absent from pilot draws (Appendix C).

== Sparse 2-edge-connected topology and bidirectional 3-tier router

Following @khuller1994biconnectivity and @bhattacharyya1943measure, we score pairs $(i, j)$ via shared-coordinate Bhattacharyya distance plus a dimension-lift penalty ($gamma = 0.35$; $D_B = 5.0$ if $d_S = 0$):
$
  d_"edge"(i, j) = D_B (Normal(hat(mu)_(i, S), hat(Sigma)_(i, S)), Normal(hat(mu)_(j, S), hat(Sigma)_(j, S))) + gamma (d_(i without j) + d_(j without i)).
$ <eq:edge-cost>
We build the Kruskal MST $T$ and greedily add low-cost chords until every tree edge lies in a cycle (2-edge-connectivity for $M >= 3$), targeting $|E| in [1.5 M, 2 M]$ for $M >= 4$ ($M = 3$ forms a triangle). Each chord defines a fundamental cycle $C$ with signed indicator $c_C in {-1, 0, +1}^(|E|)$.

Phase 1 routes each edge across three tiers (Appendix B):
- _Tier A (Direct IS / PSIS)._ Equal-dimension edges ($d_(i without j) = d_(j without i) = 0$) passing forward and reverse pilot checks ($ESS / N >= 0.25$, $khat < 0.5$ @vehtari2017practical, forward-reverse agreement $<= 3.0$), blocking infinite lifted variance and unimodal-to-bimodal mode-drop routing.
- _Tier B (Meng-Wong BAR and optional Phase-1 Warp-III)._ Default for lifted edges and Tier A failures. Solves log-space BAR @meng1996simulating @bennett1976efficient to $|h(hat(r))| <= 10^(-10)$ with overlap $hat(I)_(i j) := 1/2 (bar(f)_1 + bar(f)_2)$. When adaptive Warp-III is enabled, edges with $hat(I)_(i j) < 0.50$ trial Two-Sample Warp-III @meng2002warp in Phase 1 and upgrade if overlap and variance-per-eval improve (unconditional Warp-III breaks shared curved-manifold cancellation).
- _Tier C (Pilot-tuned equal-weight bidirectional SMC)._ Triggered when $hat(I)_(i j) < 0.05$, BAR fails, or Phase-1 holonomy escalates. Splits compute 50/50 between forward ($i -> j$) and reverse ($j -> i$) replicated geometric SMC ($R = 4$/direction, frozen pilot scales), combining directional log-mean-exp estimates with equal weights and discrepancy score:
$
  hat(Delta)_e = 1 / 2 (hat(Delta)_(i -> j) - hat(Delta)_(j -> i)), quad
  hat(v)_e = 1 / 4 (hat(v)_(i -> j) + hat(v)_(j -> i)), quad
  z_e^"bi" = (|hat(Delta)_(i -> j) + hat(Delta)_(j -> i)|) / sqrt(hat(v)_(i -> j) + hat(v)_(j -> i)).
$ <eq:bi-smc>
For severe chasms, ESS-adaptive Tier C freezes a temperature ladder $0 = beta_0 < dots < beta_K = 1$, Cholesky covariances $L_k$, and (for Precond-HMC) step sizes $epsilon_k$ in Phase 1, running the frozen ladder forward and backward on Phase-2 draws without adaptation.

== Generalized DiffNet GLS with influence-function covariance

For Tier A/B edge $e = (i -> j)$ with i.i.d. draws of sizes $N_i, N_j$,
$
  hat(Delta)_e - Delta_e = 1 / N_i sum_(n=1)^(N_i) psi^*_(e, i)(theta_(i, n)) + 1 / N_j sum_(n=1)^(N_j) psi^*_(e, j)(theta_(j, n)) + o_p(N^(-1/2)).
$ <eq:if-expansion>
Tier A uses $hat(psi)_(e, i, n) = N_i tilde(w)_(e, n) - 1$, $hat(psi)_(e, j, n) equiv 0$. Tier B BAR ($s_1 = N_i / (N_i + N_j)$, $s_2 = 1 - s_1$, $f_1(l; r) = (s_1 e^(r - l) + s_2)^(-1)$, $f_2(l; r) = (s_1 + s_2 e^(l - r))^(-1)$) uses
$
  hat(psi)_(e, i, n) = +(f_1(l_(1, n); hat(r)) - bar(f)_1) / bar(f)_1, quad
  hat(psi)_(e, j, n) = -(f_2(l_(2, n); hat(r)) - bar(f)_2) / bar(f)_2.
$ <eq:bar-if>
Stacking centered vectors incident to vertex $m$ into $hat(Psi)_m in RR^(|E| times N_m)$ gives
$
  hat(Sigma)_(Delta, "IF") = sum_(m=1)^M 1 / (N_m (N_m - 1)) hat(Psi)_m hat(Psi)_m^top.
$ <eq:edge-cov-iid>
Taking the elementwise diagonal max against reported edge variances $hat(v)_e$ ($hat(Sigma)_(Delta, "diag-max")$, including Tier C variances and $10^(-6)$ floors), then applying decaying shrinkage $alpha_N = min(0.08, N_"eff"^(-1/2))$ and jitter $epsilon_N = 10^(-8) / N_"eff"$ gives
$
  hat(Sigma)_Delta = (1 - alpha_N) hat(Sigma)_(Delta, "diag-max") + alpha_N diag(hat(Sigma)_(Delta, "diag-max")) + epsilon_N I.
$ <eq:edge-cov>
Thus Tier A/B graphs satisfy $N hat(Sigma)_Delta ->^p V_Delta$ without asymptotic shrinkage bias. For finite $N$, we report the sandwich covariance of $hat(z)_"rel"^"GLS" = A hat(Delta)$ ($A := L_(hat(Omega))^+ B^top hat(Omega)$, $hat(Omega) = hat(Sigma)_Delta^(-1)$):
$
  hat(Sigma)_"sandwich" = A hat(Sigma)_(Delta, "diag-max") A^top = L_(hat(Omega))^+ B^top hat(Omega) hat(Sigma)_(Delta, "diag-max") hat(Omega) B L_(hat(Omega))^+.
$ <eq:sandwich-cov>
For $C_m$ MCMC chains at vertex $m$, we replace $hat(Psi)_m hat(Psi)_m^top$ with within-chain multivariate Bartlett HAC covariance using Andrews' AR(1) bandwidth $B_c$ (Appendix B):
$
  hat(S)_(m, "HAC") = sum_(c=1)^(C_m) ( hat(Psi)_(m, c) hat(Psi)_(m, c)^top + sum_(ell=1)^(B_c) (1 - ell / (B_c + 1)) (hat(Gamma)_(m, c)(ell) + hat(Gamma)_(m, c)(ell)^top) ).
$ <eq:edge-cov-hac>
Tier C enters @eq:edge-cov diagonally only. Let $B in RR^(|E| times M)$ be the incidence matrix ($B_(e, j) = +1$, $B_(e, i) = -1$), $Omega = Sigma_Delta^(-1)$, and $L_Omega = B^top Omega B$ with spectral pseudoinverse $L_Omega^+$.

#proposition(title: "Oracle Generalized GLS Optimality and Asymptotic Equivalence (Aitken / Gauss-Markov)")[
  Let $G = (V, E)$ be connected with $hat(Delta) = B z_"true" + eta$, $EE[eta] = 0$, $Cov(eta) = Sigma_Delta succ 0$, $Omega = Sigma_Delta^(-1)$, and $L_Omega = B^top Omega B$. Then:
  1. $hat(z)_"rel"^"GLS" = L_Omega^+ B^top Omega hat(Delta)$ is the unique BLUE of every contrast $a^top z_"true"$ ($a^top bold(1) = 0$) and attains the Cramér-Rao bound $a^top L_Omega^+ a$ in the Gaussian edge-summary experiment $hat(Delta) tilde.op Normal(B z_"true", Sigma_Delta)$.
  2. For any diagonal precision $W_E = diag(1 / v_e)$, $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$ on $bold(1)^perp$, with strict inequality whenever $op("im")(Sigma_Delta W_E B) subset.eq.not op("im")(B)$.
  3. If $sqrt(N)(hat(Delta) - B z_"true") ->^d Normal(0, V_Delta)$ with $V_Delta succ 0$ and $N hat(Sigma)_Delta ->^p V_Delta$, then $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$.
]

Part 3 gives the limiting law on Tier A/B graphs; finite Tier C replicates are tested in Section 4.2. Under $eta tilde Normal(0, Sigma_Delta)$, residuals $r = hat(Delta) - B hat(z)_"rel"^"GLS"$ satisfy $Q_"cycle" = r^top Omega r tilde chi^2_(|E| - M + 1)$, and cycle $C$ has standardized holonomy $h_C = (|c_C^top hat(Delta)|) / sqrt(c_C^top hat(Sigma)_Delta c_C)$.

== Exact profile-GLS leave-one-edge-out blame localization

Define $M_Omega := Omega - Omega B L_Omega^+ B^top Omega$, $u := M_Omega hat(Delta) = Omega r$, and $H := W_E^(1/2) B L_(W_E)^+ B^top W_E^(1/2)$.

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

Since $M_Omega = C^top (C Sigma_Delta C^top)^(-1) C$, edges with $c_(:, e_1) = plus.minus c_(:, e_2)$ (a 2-edge cut) have identical $|t_(e_1)^"blame"| = |t_(e_2)^"blame"|$ for every $Sigma_Delta succ 0$. We compute equivalence classes from $C$ ($10^(-8)$ tolerance), report unique-hit, tied-hit, and shortlist rates separately, and expand top-3 audits across boundary ties. Combined scores $z_k^"comb" = Phi^(-1)(1 - 1/2 exp(-((t_k^"blame")^2 + (z_k^"bi")^2) / 2))$ serve strictly as unadjusted rankings.

== Two-phase holonomy refinement and incremental online attachment

Algorithm 1 separates Phase-1 planning ($kappa_"plan"$) from Phase-2 execution ($kappa_"exec" perp kappa_"plan"$), freezing topology, pseudo-priors, tiers, and SMC scales in an immutable plan $Pi$ to prevent selective-inference bias @taylor2015statistical. Incremental attachment ($M -> M + 1$) connects each new model to its $k in {2, 3}$ closest Bhattacharyya neighbors using only cached Phase-1 metadata (Appendix B).

#algorithm(title: "Two-Phase Generalized Cycle-Closure Perturbation Graph")[
  *Inputs:* Models ${M_1, dots, M_M}$, Phase-1 pilot draws ($kappa_"plan"$), independent Phase-2 draws ($kappa_"exec" perp kappa_"plan"$), $tau_"hol" = 3.0$, $K_"ref" = 3$, mixture count $C >= 1$.
  1. *Phase 1 ($kappa_"plan"$):* Build 2-edge-connected $G$ via @eq:edge-cost; fit Student-$t_5$ @eq:cond-student-t (or @eq:cond-mix-t) pseudo-priors and frozen SMC scales; route across Tiers A, B (optional Warp-III), and C.
  2. Solve GLS on pilot estimates. While $max_C h_C > tau_"hol"$ or $max_e z_e^"bi" > tau_"hol"$ (up to $K_"ref"$ rounds), upgrade $e^* = op("arg max")_e z_e^"comb"$, re-estimate on pilot draws, and re-solve. Freeze $Pi = (G, {q_e}, {"tier"_e})$.
  3. *Phase 2 ($kappa_"exec"$):* Execute every edge in $Pi$ once on Phase-2 draws, assemble $hat(Sigma)_Delta$ (@eq:edge-cov-hac with chain IDs), solve $L_(hat(Omega))^+ B^top hat(Omega) hat(Delta)$, and return $hat(z)_"rel"^"GLS"$, $hat(Sigma)_"sandwich"$, and diagnostics.
]

#theorem(title: "Consistency Under a Fixed Frozen Plan")[
  Let $Pi = cal(A)(kappa_"plan")$ be any static graph topology, pseudo-prior family, and tier assignment produced once from Phase-1 pilot draws and held fixed as Phase-2 budget $N -> infinity$. If Phase-2 draws and subkeys ($kappa_"exec"$) are independent of $kappa_"plan"$, each Phase-2 edge estimator is conditionally consistent ($hat(Delta)_e^((2)) ->^p Delta_e$), and $kappa(hat(Omega)^((2))) = O_p(1)$, then $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$.
]

Theorem 1 establishes consistency only; interval coverage and calibration of Tier C, Bartlett HAC, and $z_e^"bi"$ are evaluated empirically below.

= Empirical evaluation

== Experimental setup

We evaluate our double-precision JAX implementation on a 16-model hierarchical regression family ($M = 16$, $120$ pairs, $d_m in [11, 17]$) with analytical log-evidences, combining a shared 10D curved block $u in RR^10$ (five Rosenbrock pairs, $b = 6.0$, $log Z_u = 0$) with $N_"obs" = 120$ linear regression observations ($sigma_y = 0.85$) across nested effects, interactions, quadratics, and priors, using $P(M_m) = 1 / M$ and $op("TVD")(hat(p), p) = 1/2 sum_m |hat(p)_m - p_m|$.

In this fixture, $u$ is independent of $(beta, y)$ and exact i.i.d. draws (pilot $max(192, N/2)$, execution $N$) are supplied without MCMC cost. We add three controls: (a) _Factored Independent Bridge_ analytically removing $u$; (b) a 6-model _Coupled-Rosenbrock Control_ shifting $u$ by $0.35 bar(beta)$ ($p(u | beta)$ integrates to $1$); and (c) an 8-model _16D Coupled Funnel-and-Curved Control_ ($28$ pairs, 12 seeds, $N = 512$, matched $44,501$ evals) combining $v | beta tilde Normal(0.25 bar(beta), 0.75^2)$, nine Neal-funnel effects $z_k | v tilde Normal(0, e^v)$, and three shifted Rosenbrock pairs (6D). Across $N in {256, 512, 1024}$ and 20 seeds (60 runs, 1,500 cyclic edges), all edges routed cleanly (224 Tier A, 1,276 Tier B converged to $10^(-10)$, 0 Tier C); we also compare BlackJAX Adaptive SMC at $N = 512$ (5 seeds, 512 particles, target ESS $0.75$, 8 RMH steps).

== Multi-model accuracy, coupled-block controls, and calibration

#figure(
  image("../results/figures/fig1_rmse_vs_budget.svg", width: 80%),
  caption: [Pairwise log-BF RMSE vs. log-density evaluations across 120 pairs of the 16-model family (mean $plus.minus$ SD, 20 seeds; lower bars clipped at $10^(-4)$).],
) <fig:rmse>

#figure(
  image("../results/figures/fig2_posterior_tvd.svg", width: 80%),
  caption: [Posterior model probability TVD under a uniform prior across $N in {256, 512, 1024}$ (mean $plus.minus$ SD, 20 seeds; lower bars clipped at $3 times 10^(-4)$).],
) <fig:tvd>

#figure(
  include "../results/tables/tab1_benchmark.typ",
  caption: [16-model benchmark (120 pairs; mean $plus.minus$ SD, 20 seeds). Diag. GLS reports its solve time (0.001 s) on shared edges; Gen. GLS at $N = 256$ includes first-call JAX JIT compilation.],
) <tab:bench>

On the 16-model family (@fig:rmse, @fig:tvd, @tab:bench), FEP Generalized GLS at $N = 1024$ cuts RMSE by 6.6× over Gaussian Bridge ($0.0238$ vs. $0.1580$ nats) and 6.4× over Warp-III ($0.1531$ nats; TVD $0.0020$ vs. $0.0253, 0.0321$), because mirror-whitening cannot flatten Rosenbrock curvature whereas FEP cancels it directly. Against BlackJAX Adaptive SMC at $N = 512$ ($1.7903 plus.minus 0.5114$ nats, TVD $0.1352$, $2.13 times 10^6$ evals), FEP gives 44.4× lower RMSE at 29.0× fewer evals. Ten cycle chords cut RMSE by 26% to 39% over Spanning Tree at fixed $N$, but at matched evals ($N = 1024$ tree $0.0341$ vs. $N = 512$ cyclic $0.0403$) cycles act mainly as a diagnostic investment. Paired Generalized vs. Diagonal GLS RMSE is indistinguishable ($+0.0005 plus.minus 0.0004$ at $N = 1024$, 9/20 wins), while Generalized GLS wins TVD on 17/20 seeds at $N = 256$ ($Q / "df" = 0.78$ at $N = 1024$).

_Controls._ Factoring out $u$ analytically lets Factored Bridge reach $0.0039$ nats at $N = 1024$ (6× below FEP). When $u$ is coupled to $beta$, FEP retains strong gains: on Coupled-Rosenbrock (6 models, 12 seeds, $N = 512$, $27,648$ evals), FEP reaches $0.0460 plus.minus 0.0196$ nats (TVD $0.0019$) vs. $0.2045$ (Gaussian, 4.44×), $0.1736$ (Warp-III, 3.77×), and $0.9337$ (BlackJAX SMC, 20.3× at 27.9× more evals). On the 16D Coupled Funnel-and-Curved benchmark (8 models, 12 seeds, $N = 512$, $44,501$ evals), FEP achieves $0.0446 plus.minus 0.0233$ nats (TVD $0.0025 plus.minus 0.0012$, $Q / "df" = 0.899$), beating Warp-III ($0.1391 plus.minus 0.0388$, TVD $0.0204$) by 3.12× in RMSE and 8.0× in TVD, and Gaussian Bridge ($0.1354$, TVD $0.0171$) by 3.04×.

_Calibration (80 fixed-plan draws, 6-model graph, $N = 512$, $"df" = 4$)._ Under i.i.d. draws, decaying shrinkage @eq:edge-cov ($alpha_N = 0.0442$) with sandwich covariance @eq:sandwich-cov reaches 95.4% nominal 95% coverage (vs. 94.8% at fixed $alpha = 0.08$), $Q / "df" = 0.854 plus.minus 0.659$, and 3.75% (3/80) $alpha = 0.05$ rejection. Under 4 AR(1) chains ($rho = 0.70$, $L_c = 128$), lag-zero covariance drops to 72.3% ($Q / "df" = 4.12$, 66.25% rejection); Bartlett HAC @eq:edge-cov-hac restores 87.5% coverage, $Q / "df" = 1.44 plus.minus 0.98$, and 13.75% (11/80) rejection (reflecting lag truncation on 128-draw chains).

== Fault localization and sampler mode-drop detection

On a 29-edge, 14-cycle graph ($N = 512$; 21 equivalence classes, 12 edges in 4 tie classes), we run 60 paired single-edge bias injections ($delta in {0.0, 0.5, 1.0, 2.0, 4.0}$ nats), auditing top-3 LOEO suspects (expanding across ties) when $max_C h_C > 3.0$.

#figure(
  image("../results/figures/fig3_blame_localization.svg", width: 80%),
  caption: [Tie-aware Top-1 localization ($10^(-8)$ tolerance) under single-edge bias injection on the 29-edge, 14-cycle graph (12 trials/level).],
) <fig:blame>

#figure(
  include "../results/tables/tab2_fault_localization.typ",
  caption: [Tie-aware bias injection on the 29-edge, 14-cycle graph (12 trials/level; spanning-tree alarm is 0%). Audit Evals reports on-demand directional IS calls/trial.],
) <tab:fault>

In @fig:blame and @tab:fault, Diagonal and Generalized GLS LOEO tie identically at $10^(-8)$: for $delta >= 1.0$ nat (36 trials), both hit 63.9% unique Top-1 (23/36) and 100.0% tied Top-1 (36/36). Auditing an average of $3.33$ suspects ($6,827$ calls vs. $59,392$ graph-wide) breaks every tie, reaching 100.0% unique Top-1 (36/36) on $delta >= 1.0$ nat and 97.9% (47/48) overall. On blinded runs, clean graphs alarm ($max_C h_C > 3.0$) in 2/24 (8.3%) trials (unadjusted across 14 cycles); single-edge intercept shifts ($+1.25$) alarm on 10/12 (83.3%, 8/10 unique Top-1); and shared-vertex slope shifts ($+0.65$) alarm on 12/12 (100%) via asymmetric edge responses (coherent $B b$ shifts remain invisible).

_Configured sampler mode-drop localization._ On an 8-model, 15-edge, 8-cycle graph (0 ties) in $RR^4$ pairing 4 unimodal models ($+3.2 bold(e)_1$, $sigma = 0.45$) with 4 bimodal models ($plus.minus 3.2 bold(e)_1$, $> 14 sigma$ barrier, $w_+ in {0.20, 0.25, 0.30, 0.35}$, $N = 512$, 24 trials/condition, all-BAR plan with NUTS chain-ID HAC), we corrupt one edge or vertex at a time (uniform trapping across all bimodal vertices shifts edges coherently by $B b$ with zero holonomy).

#figure(
  include "../results/tables/tab7_real_mode_drop.typ",
  caption: [Configured sampler mode-drop localization on the 8-model, 15-edge, 8-cycle bimodal graph ($N = 512$, 24 trials/condition; exact pilot and clean draws, all-BAR plan with NUTS HAC).],
) <tab:real-md>

In @tab:real-md, clean BAR gives 0/24 false alarms (median $max_C h_C = 1.56$), and the bidirectional Tier A guard cuts clean alarms from 6/24 to 0/24. Unidirectional Tier C SMC on one unimodal-bimodal edge (16 temperatures, 3 moves) yields 0/12,288 negative-mode particles ($|"bias"| = 1.112$ nats); holonomy alarms on 24/24 trials, and both LOEO and BAR auditing achieve 24/24 (100.0%) unique Top-1 edge localization. Single-vertex BlackJAX NUTS (4 chains $times$ 128 draws initialized in mode $+$) traps all chains (0.0% negative-mode occupancy, 0 divergences); split-$hat(R)$ misses the unvisited mode (19/24 $> 1.01$ reflects 128-draw noise; unsplit $hat(R) > 1.01$ in 1/24). Holonomy catches 24/24 (100.0%) single-vertex NUTS drops, puts an incident edge in Top-3 in 24/24 trials, and degree-normalized incident LOEO blame localizes the vertex Top-1 in 17/24 (70.8%) overall and 17/18 (94.4%) on non-hub vertices (missing all 6 degree-5 hub trials via degree dilution).

== Real-data validation and the Warp-III boundary

We evaluate three real-data non-conjugate benchmarks using batched BlackJAX NUTS (12 chains/model, 0 divergences, 3 replicates) against quadrature/Sobol references (max SE $<= 1.07 times 10^(-4)$).

_16-model `posteriordb` sblrc-blr lattice ($120$ pairs, $d in {3, 4, 5}$, $N_"obs" = 100$, $max hat(R) = 1.0027$)._ Crossing four predictor subsets, Gaussian vs. $t_4$ likelihoods, and two prior scales (@tab:sota), Standard FEP (Gen. GLS, HAC) reaches $0.0706 plus.minus 0.0487$ nats, beating BlackJAX SMC ($0.6129$) by 8.68× at 20.6× fewer bridge calls (7.01× fewer total calls) and Spanning Tree ($0.1163$) by 1.65×. Adaptive Warp-III upgrades 2 edges/rep (+9.8% calls) and halves RMSE to $0.0341 plus.minus 0.0406$ nats (TVD $0.00037$). However, on these low-$d$ unimodal posteriors, Independent Warp-III ($0.0093$ nats, $32,768$ calls) is 3.7× more accurate and 4.2× cheaper.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [16-model `posteriordb` sblrc-blr lattice (120 pairs, 3 reps) vs. quadrature/Sobol references. Scalar Calls reports bridge calls for FEP/bridges and logical target calls for SMC (2,573,824). Batched 12-chain NUTS uses 150,719 warmup and 91,707 sampling gradient steps/rep (14.58 s/rep).],
) <tab:sota>

_20-model sblrc-blr 478.5-nat chasm ($190$ pairs, 36 edges, 17 cycles, $max hat(R) = 1.0143$)._ Adding 5-predictor models creates a 478.51-nat chasm ($sigma$ contracts 80.7× from $83.49$ to $1.0345$) across a 2-edge cut (@tab:chasm). Linear Tier C collapses ($188.02$ nats, worst $356.96$), while $Q / "df"$ stays $2.29$ to $3.88$ because cycles miss common cut offsets. Frozen-Phase-1 ESS-adaptive Tier C ($K approx 90$ RMH or $K approx 128$ Precond-HMC steps, replicates split across both chains) cuts RMSE to $0.7403$ (RMH) and $0.1055 plus.minus 0.0522$ nats (Precond-HMC, worst $0.2604$, $Q / "df" = 1.03$, $15.90 times 10^6$ calls), though $z_e^"bi"$ still exceeds $3.0$ ($10.21$ to $23.68$). Independent Warp-III gets $0.0144$ nats (worst $0.0624$) at 388× fewer calls ($40,960$).

#figure(
  include "../results/tables/tab8_sblrc_20model_chasm.typ",
  caption: [20-model `posteriordb` sblrc-blr chasm (190 pairs, 3 reps) bridging the 478.51-nat jump. ESS-adaptive Tier C freezes ladders and Cholesky proposals on Phase-1 draws (target ESS 0.85, 16 RMH steps; or 0.92, 6 Precond-HMC steps of 4 leapfrogs; 0 refinement rounds vs. 3 linear), splitting replicates across both chains.],
) <tab:chasm>

_Linespots Runtime 8-model case study ($28$ pairs, 14 edges, 7 cycles, $N = 486$, $d in [4, 10]$, $max hat(R) = 1.0053$)._ Crossing four nested fixed-effects models with lognormal vs. shifted lognormal (`brms`-style data-dependent shift $delta = y_min u$, $u tilde op("Beta")(1, 3)$; empirical-Bayes normalizers, quadrature max SE $1.16 times 10^(-7)$) creates a $+247.8$-nat M1-to-M2 jump across a 2-edge cut (@tab:linespots). Adaptive Warp-III isolates those two edges in Tier C, and ESS-adaptive Tier C (RMH) cuts RMSE from $48.11$ to $0.0960 plus.minus 0.0552$ nats ($Q / "df" = 1.59$, $p approx 0.04$), beating BlackJAX SMC ($2.9284$) by 30.5× in RMSE and 72.6× in TVD. Independent Warp-III remains 7.9× more accurate ($0.0122$ nats) and 262× cheaper ($16,384$ calls).

#figure(
  include "../results/tables/tab9_linespots_8model.typ",
  caption: [Linespots Runtime 8-model graph (28 pairs, $N = 486$, 3 reps) vs. 1D/2D quadrature references (max SE $1.16 times 10^(-7)$). BlackJAX SMC initializes from $Normal(0, 3^2 I)$ on unconstrained coordinates.],
) <tab:linespots>

_Secondary ablations (Appendix C)._ Equal-weight bidirectional Tier C SMC cuts RMSE by 86% on a $-52.59$-nat edge ($5.57 -> 0.77$ nats); $C = 2$ mixture Student-$t$ cuts bimodal-edge RMSE by 3.25× to 4.53× when both modes appear in pilot draws; and incremental attachment ($M = 12 -> 16$) cuts cumulative evals by 8.09× while matching fresh replay accuracy.

= Discussion and limitations

Five limitations bound FEP perturbation graphs: (1) _Pilot-dependent multimodal proposals:_ $C = 2$ mixture Student-$t$ uses fixed $C$ and constant $pi_c$; it cannot discover modes absent from pilot draws (Appendix C). (2) _Finite-sample covariance approximations:_ decaying shrinkage @eq:edge-cov, sandwich covariance @eq:sandwich-cov, and Bartlett HAC @eq:edge-cov-hac restore Tier A/B calibration (95.4% i.i.d.; $72.3\% -> 87.5\%$ AR(1)), but 128-draw chains suffer lag truncation (13.75% rejection) and Tier C replicates remain diagonal. (3) _Structural blind spots:_ coherent vertex bias $B b$ gives zero holonomy, and edges in the same cycle-matrix equivalence class (including 2-edge chasm cuts) tie identically under LOEO, requiring audits and graph-wise multiple-testing calibration beyond $tau_"hol" = 3.0$. (4) _Escalation boundary:_ on all three unimodal low-$d$ real-data benchmarks, Independent Warp-III beats FEP in RMSE ($0.0093$ vs. $0.0341$, $0.0144$ vs. $0.1055$, $0.0122$ vs. $0.0960$ nats) and cost (4.2× to 388× fewer calls); reserve FEP graphs for families sharing coupled non-Gaussian latent blocks (16D funnel-and-curved: 3.12× lower RMSE, 8.0× lower TVD). Future work should pair FEP graphs with escorted work-BAR @crooks2000path @shirts2003equilibrium and per-vertex Stein discrepancies. (5) _Memory footprint:_ incremental attachment caches $O(|E| N)$ floats, requiring pruning in long loops.

= Conclusion

FEP cycle-closure perturbation graphs bring shared-structure variance cancellation and cycle-consistency diagnostics to trans-dimensional Bayesian model selection. Combining conditional Student-$t$ (and mixture) lifting, a 3-tier router, Bartlett HAC GLS with sandwich covariance, tie-aware LOEO blame, and two-phase separation cuts pairwise log-BF RMSE by 3.0× to 6.6× over independent bridges on coupled 10D Rosenbrock and 16D funnel-and-curved blocks, achieves 95.4% i.i.d. coverage, and detects 24/24 unidirectional SMC edge drops and 24/24 single-vertex NUTS mode drops. Because Independent Warp-III remains faster and more accurate on unimodal low-dimensional real-data models, FEP graphs are best deployed as an escalation tier when models share coupled non-Gaussian latent blocks.

#heading(level: 1, numbering: none)[Appendix A: Proofs]

*Proposition 1.* By Tonelli's theorem on non-negative measurable $ptilde_i, q_(j without i)$, $integral_(Theta_(i j)) tilde(P)_i^((i j)) dif theta_(i j) = integral_(Theta_i) ptilde_i (integral q_(j without i)(theta_(j without i) | theta_S) dif theta_(j without i)) dif theta_S dif theta_(i without j) = Z_i$. Symmetrically $integral tilde(P)_j^((i j)) = Z_j$, so the log-ratio is $Delta_(i j)$ regardless of $q$. #h(1fr) $square$

*Proposition 2.* Unbiasedness for $a^top z_"true"$ ($a perp bold(1)$) requires $B^top c = a$. Minimizing $c^top Sigma_Delta c$ gives $c = Omega B lambda$ with $L_Omega lambda = a$; connectedness and $Omega succ 0$ yield $lambda = L_Omega^+ a$, $c_* = Omega B L_Omega^+ a$, and variance $a^top L_Omega^+ a$ (the Gaussian Cramér-Rao bound with Fisher information $L_Omega$ on $bold(1)^perp$). For Part 2, $B^top (W_E B L_(W_E)^+ a) = a$, so Gauss-Markov gives $Cov(hat(z)_"rel"^"GLS") prec.eq Cov(hat(z)_"rel"^"diag")$, with equality iff $op("im")(Sigma_Delta W_E B) subset.eq op("im")(B)$. For Part 3, $N$ cancels in $L_(hat(Omega))^+ B^top hat(Omega)$, so continuous mapping and Slutsky give $sqrt(N)(hat(z)_"rel"^"GLS" - P_(bold(1)^perp) z_"true") ->^d Normal(0, (B^top V_Delta^(-1) B)^+)$. #h(1fr) $square$

*Proposition 3.* Since $M_Omega B = 0$ and $M_Omega Sigma_Delta M_Omega = M_Omega$, $(M_Omega)_(k k) = 0$ iff $e_k in op("im")(B)$ (cut-edge). Profiling out $z$ in $(hat(Delta) - B z - delta e_k)^top Omega (hat(Delta) - B z - delta e_k)$ yields $Q_"cycle" - 2 delta u_k + delta^2 (M_Omega)_(k k)$, giving $hat(delta)_k = u_k / (M_Omega)_(k k)$ and $Q_"cycle"^((-k)) = Q_"cycle" - u_k^2 / (M_Omega)_(k k)$ @cook1977detection @belsley1980regression; minimizing over $delta$ first gives Schur precision $(Sigma_(-k, -k))^(-1)$. Under $H_0$, $Cov(u) = M_Omega$, so $t_k^"blame" tilde |Normal(0, 1)|$, reducing to $(|r_k|) / sqrt(hat(v)_k (1 - H_(k k)))$ when $Omega = W_E$. #h(1fr) $square$

*Theorem 1.* Since $Pi$ depends only on $kappa_"plan" perp kappa_"exec"$, conditional Phase-2 distributions are preserved. By Proposition 1, every edge preserves $Delta_e$; conditional on $Pi$, $hat(Delta)^((2)) ->^p B z_"true"$ and $\|(B^top hat(Omega)^((2)) B)^+ B^top hat(Omega)^((2))\|_2 = O_p(1)$, yielding $hat(z)_"rel"^((2)) ->^p P_(bold(1)^perp) z_"true"$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B: Implementation and Numerical Safeguards]

*Tier A & B.* Tier A centers log-weights, fits Zhang-Stephens GPD with Vehtari-ArviZ shrinkage $(n khat + 5)/(n + 10)$ toward $0.5$ (returning $+infinity$ on failure), and requires reverse $ESS/N >= 0.25$, $khat < 0.5$, and agreement $<= 3.0$. BAR runs up to 200 fixed-point steps plus `brentq` fallback to $|h(hat(r))| <= 10^(-10)$. Two-Sample Warp-III uses $4(N_i + N_j)$ calls via frozen pilot Cholesky and mirror-whitening.

*Tier C, GLS & attachment.* Each direction pools $R = 4$ replicates via log-mean-exp (variance max of delta-method and replicate log-variance / $R$, floor $10^(-6)$; split evenly across two chains on the 20-model chasm). Adaptive Tier C uses ESS-adaptive bisection (target ESS $0.85$ RMH or $0.92$ Precond-HMC in whitened $q = L_k^(-1) x$, cap 350 steps; never hit). In @eq:edge-cov-hac, Andrews' bandwidth $B_c = floor(1.1447 (hat(alpha)(1) L_c)^(1/3))$ is clipped to $[max(1, floor(L_c^(1/3))), min(L_c - 1, max(1, floor(L_c / 3)))]$. $L_Omega^+$ checks rank $M - 1$ with $tau_"eig" = max(10^(-12), 10^(-11) lambda_max(L_Omega))$ (pinning $hat(z)_0 = 0$; covariances centered). Incremental attachment ($M -> M + 1$) selects $k in {2, 3}$ neighbors ($O(M log M)$), adding $k - 1 >= 1$ cycles from cached Phase-1 metadata only.

#heading(level: 1, numbering: none)[Appendix C: Secondary Ablations]

*C.1 Bidirectional Tier C SMC.* At matched compute ($50,176$ evals, 12 seeds), equal-weight bidirectional pooling @eq:bi-smc on a hard edge ($Delta = -52.59$ nats) cuts RMSE by 86% vs. unidirectional SMC ($5.57 -> 0.77$ nats; bias $-5.38 -> +0.41$) and beats IVW ($3.23$, SD $2.09$), with $z_e^"bi"$ flagging 12/12 hard runs (median $9.13$). On a clean edge, it gives $0.0388$ vs. $0.0347$ nats (median $z_e^"bi" = 0.44$, 0/12 false alarms; 95% Clopper-Pearson upper bound 22.1%).

*C.2 Multimodal pseudo-priors.* Adding a 2D sign-unidentified private block $eta$ coupled to $(b_(x_1), b_(x_2))$ ($sigma_eta = 0.28$, $Delta_"true" = +2.35$ nats, $s in {1.2, 2.0, 3.0}$, 8 seeds, $N = 512$, BAR), $C = 2$ mixture Student-$t$ @eq:cond-mix-t keeps overlap $> 0.91$ (1.95× to 3.66× above unimodal) and cuts RMSE by 3.25× to 4.53× when both modes appear in pilot draws. Restricting $s = 3.0$ ($30.3 sigma$) pilot draws to $+s$ leaves mean overlap $0.625$ (unimodal) and $0.609$ (mixture) with 0/8 runs below $0.05$; neither recovers the missing mode (RMSE $0.0604$ vs. $0.0734$).

*C.3 Incremental attachment ($M = 12 -> 16$).* Sequentially attaching models 13 to 16 ($k = 3$, $N = 512$, 3 seeds) uses $32,768$ cumulative evals vs. $265,216$ for four full rebuilds (8.09× reduction; $0.20$ vs. $1.40$ s/step; 31 vs. 25 edges), reaching $0.0197 plus.minus 0.0087$ nats RMSE vs. $0.0232 plus.minus 0.0083$ for Matched-Topology Fresh Replay ($59,392$ evals) and $0.0334 plus.minus 0.0194$ for Full Rebuild.

#heading(level: 1, numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
