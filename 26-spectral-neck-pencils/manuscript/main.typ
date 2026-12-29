#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Spectral Neck Pencils and Neck-Mass Discrimination",
  subtitle: "Affine-Invariant Black-Box Discovery of Scale Funnels without Prior–Likelihood Confusion",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Hierarchical Bayesian posteriors often contain scale-coupled funnels whose curvature varies by orders of magnitude across the typical set. When a sampler accesses the target only through an unsplit log-density and gradient oracle, or after an unknown invertible affine mixing of parameters, global Euclidean Hamiltonian Monte Carlo stalls in the narrow neck. White-box program reparameterizers cannot inspect the model graph in this setting, and learned normalizing flows pay high variational fitting costs while risking neck under-coverage. We introduce *NeckPencil*, a black-box, affine-invariant algebraic discovery method for rotated multi-driver scale funnels of the form $log p(z) = F(z) - 1/2 sum_(k=1)^K exp(-2 a_k^top z) norm(C_k z - d_k)_2^2 + "linear"(z)$. For an isolated $m_k$-dimensional scale-coupled quadratic block, the two-point Hessian pencil $H(x_1)^(-1) H(x_2)$ yields exact affine-invariant eigenvalues $r_k = exp(-2 a_k^top Delta z)$ of geometric multiplicity at least $m_k - 1$. Symmetric second differences inside each repeated eigenspace recover the exact driver covectors $a_k$ with all positive scale leakage canceled under the collinear-probe hypothesis $T = c a_k$. Under general nonzero smooth background curvature $F$, spectral and driver recovery are approximate in the high-curvature neck regime, still supporting a unimodular complement shear and a $C^2$ flat-top bounded non-centering diffeomorphism. Local Hessian geometry alone, however, faces an identifiability obstruction: it cannot distinguish a true hierarchical scale prior (which carries a $-n a_k^top z$ log-normalizer and retains unit fiber scaling factor as $a_k^top z -> -infinity$) from a scale-coupled likelihood block (whose fiber scaling factor vanishes exponentially in the neck and which non-centering distorts). We resolve this obstruction with an affine-invariant *neck-mass rate* $kappa / n = 1 + (v_"neck"^top nabla log p(x_"proj")) / n = (1 - alpha) + (g'(t)) / n$. We prove that the one-sided gate $kappa / n < 1/2$ strictly separates scale priors ($alpha = 1$) from likelihood blocks ($alpha = 0$) whenever $abs(g'(t)) / n < 1/2$, admits strongly regularized priors, and pairs with an analytic separability consistency check at zero extra gradient evaluations. All theorems are proved in full in the manuscript, and 37 core algebraic, measure-theoretic, and linear-invariance lemmas are machine-checked in Lean 4 under standard axioms alone (zero unproved admissions). Integrated into our black-box Cascade sampler alongside complementary transports, an SPD Cholesky-congruence fast path, parallel block-tournament BLAS-3 joint diagonalization, and a $d <= 512$ dense transport guard, the pipeline reaches 89.1% Standard+ and 79.7% Precision across a 32-model, 9-method CPU benchmark (100.0% Standard+ and 94.4% Precision on a 9-model holdout split) with zero silent failures.
  ],
  keywords: (
    "Bayesian computation",
    "Hamiltonian Monte Carlo",
    "hierarchical funnels",
    "generalized eigenvalue pencils",
    "black-box reparameterization",
    "affine invariance",
    "prior–likelihood identifiability",
  ),
  bib-path: "/26-spectral-neck-pencils/manuscript/references.bib",
)

#let RR = math.bb("R")
#let NN = math.bb("N")
#let EE = math.bb("E")
#let GL = math.op("GL")
#let SO = math.op("SO")
#let Orth = math.op("O")
#let diag = math.op("diag")
#let tr = math.op("tr")
#let ker = math.op("ker")
#let span = math.op("span")
#let rank = math.op("rank")
#let sgn = math.op("sgn")
#let med = math.op("median")

#let tab(body) = {
  set text(size: 8.2pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 3.8pt, y: 3.4pt))
  body
}

= Introduction

Hierarchical Bayesian models couple group-level latent effects to shared variance hyperparameters. In centered coordinates, a shrinking variance contracts the conditional distribution of every child effect into a narrow neck, while a larger variance opens a broad mouth @neal2003slice @betancourt2015hamiltonian. Global Euclidean Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) @hoffman2014nuts @betancourt2017conceptual use a single position-independent mass matrix and step size. A step size tuned to the mouth produces divergent transitions in the neck @betancourt2017divergences, whereas a step size small enough to survive the neck crawls across the mouth.

Practitioners typically resolve scale funnels by rewriting the model in non-centered coordinates @papaspiliopoulos2003noncentred @papaspiliopoulos2007general, or by letting a probabilistic programming compiler automate that rewrite from the model graph @gorinova2020automatic. Both routes fail when the sampler receives only a single unsplit black-box oracle returning $(ell(z), nabla ell(z))$, or when an unknown invertible affine map $z = A u + b$ mixes the parameters. Existing black-box remedies each carry a steep cost. Global linear preconditioners @zhang2022pathfinder @seyboldt2026fisher cannot remove position-dependent curvature. Learned nonlinear transport maps @marzouk2016introduction @parno2018transport @hoffman2019neutra require expensive variational or stochastic optimization and often under-cover deep necks @nabergoj2025empirical. Riemannian and adaptive-step integrators @girolami2011rmhmc @betancourt2013general @modi2024delayed @bourabee2026walnuts navigate multiscale geometry without reparameterizing, but they pay recurring per-step overhead (implicit solves, spectral factorizations, rejected proposals, or micro-step subdivisions) throughout the entire sampling run.

This paper asks whether rotated multi-driver scale funnels can be recovered *algebraically* from a single unsplit black-box oracle, flattened once by a frozen global diffeomorphism, and checked against a failure mode that every curvature-based detector faces.

That failure mode is prior--likelihood confusion. Consider a multilevel model whose group effects are already written in non-centered coordinates $b_"raw" ~ cal(N)(0, I_n)$ and enter a Gaussian likelihood with ratio precision $(sigma_b / sigma_y)^2 = exp(-2 (log sigma_y - log sigma_b))$. The log-likelihood contains the exponential-quadratic term $-1/2 exp(-2 t) norm(C b_"raw" - d)_2^2$ with $t = log sigma_y - log sigma_b$. Its local Hessian matches that of a centered scale prior up to a constant shift, because the prior log-normalizer $-n t$ is linear in $t$ and vanishes under second differentiation. Yet its fiber scaling factor behaves oppositely. Integrating out the $n$-dimensional child fiber contributes a volume factor $exp(n t)$. For a true scale prior, this factor cancels $-n t$ and leaves a unit fiber scaling factor as $t -> -infinity$ (while the full marginal also includes $exp(g(t))$). For a likelihood block without $-n t$, the fiber scaling factor vanishes exponentially as $exp(n t)$. Applying a non-centering transform to such a likelihood block adds an uncanceled Jacobian $+n t$, undoes the non-centering, and severely degrades sampling.

We develop *NeckPencil* and the *neck-mass discrimination criterion* to solve both halves of this problem in a unified, affine-invariant framework:

+ *Affine-invariant multi-driver spectral discovery (Theorems 1 and 2).* The two-point Hessian pencil $H(x_1)^(-1) H(x_2)$ transforms by exact matrix similarity under any invertible affine map $z = A u + b$. For an isolated $m_k$-dimensional scale-coupled quadratic block, it produces an exact real positive generalized eigenvalue $r_k = exp(-2 a_k^top Delta z)$ of geometric multiplicity at least $m_k - 1$. Under the collinear-probe hypothesis $T = c a_k$ ($c > 0$), symmetric second differences inside each repeated eigenspace recover $a_k$ exactly with arbitrary positive leakage scalars canceled. Under general nonzero smooth background curvature $F$, spectral and driver recovery are approximate in the high-curvature neck regime where $exp(-2 a_k^top x_1) >> norm(nabla^2 F)$.
+ *Unimodular complement shear and $C^2$ flat-top diffeomorphism (Theorem 3).* A lower block-unitriangular complement shear of exact determinant $1$ decouples leftover non-child, non-driver coordinates from the non-centered blocks. We fit this shear on stored warmup gradients at zero extra oracle evaluations. Composing the sheared frame with a $C^2$ flat-top log-scale saturation $phi_B$ (exact identity on $|t| <= 3/4 B$, strictly bounded by $|phi_B (t)| < B$) yields a global $C^2$ diffeomorphism with exact Lebesgue pullback, block-orthogonal gauge invariance, and zero extra oracle calls per sampling step.
+ *Prior--likelihood identifiability obstruction and neck-mass gate (Theorems 4--6 and Proposition 7).* We prove that the fiber scaling factor $exp((1 - alpha) n t)$ retains unit mass as $t -> -infinity$ if and only if $alpha = 1$, and vanishes exponentially for every $alpha < 1$ (with the full marginal over $t$ weighted by $exp(g(t))$). Projecting onto the neck $C x_0 = d$ annihilates the directional derivative of the quadratic energy along every direction, exposing the exact affine-invariant neck-mass rate $kappa / n = 1 + (v_"neck"^top nabla ell(x_0)) / n = (1 - alpha) + (g'(t)) / n$. Under the remainder-slope hypothesis $abs(g'(t)) / n < 1/2$, the one-sided gate $kappa / n < 1/2$ strictly separates scale priors ($alpha = 1$) from likelihood blocks ($alpha = 0$). It also admits strongly regularized priors with $(g'(t)) / n <= -1/2$ that a two-sided test falsely rejects, and pairs with an analytic separability consistency check at zero extra gradient calls.
+ *Self-contained proofs, mechanized verification, and empirical validation.* Every theorem is proved in full in this manuscript. Thirty-seven core algebraic, measure-theoretic, and linear-invariance lemmas are also machine-checked in Lean 4 under standard axioms alone (zero unproved admissions), with the exact mechanization boundary stated in Section 6. We present the complete discovery and verification algorithm, including an exact SPD Cholesky-congruence fast path, parallel block-tournament BLAS-3 joint diagonalization for complementary local-scale funnels, and a $d <= 512$ dense transport guard. We analyze its oracle complexity and perturbation boundaries, and evaluate the integrated Cascade sampler across a 32-model, 9-method CPU benchmark suite with a 9-model holdout split.

The paper is organized as follows. Section 2 formulates the target class and black-box oracle contract. Section 3 reviews related work and contrasts our pencil against prior--likelihood generalized eigenproblems and transport maps. Section 4 proves the spectral discovery and frozen transport theorems (Theorems 1--3). Section 5 proves the fiber-marginal obstruction, affine-invariant neck-mass rate, midpoint separation, and analytic separability check (Theorems 4--6 and Proposition 7). Section 6 presents Algorithm 1, its SPD congruence and blocked-BLAS-3 scaling accelerations, the $d <= 512$ dense transport guard, and its complexity analysis. Section 7 analyzes perturbation theory, limitations, and failure boundaries. Section 8 presents the empirical evaluation across 32 benchmark models and 9 sampling methods, and Section 9 concludes. Measure-theoretic proofs, pullback gradient formulas, perturbation bounds, and default thresholds appear in Appendices A and B.

= Problem Formulation and Geometric Setting

Let $tilde(p)(z) = exp(ell(z))$ be an unnormalized posterior density on $RR^d$ with finite positive normalizing constant $Z = integral_(RR^d) exp(ell(z)) dif z$ and normalized target $p(z) = (tilde(p)(z)) / Z$. The sampler interacts with $p$ strictly through a *single unsplit black-box oracle* returning $(ell(z), nabla ell(z)) in RR times RR^d$ at any query $z in RR^d$. Optionally, the oracle may supply exact Hessian-vector products $v |-> nabla^2 ell(z) v$ via forward-over-reverse automatic differentiation @pearlmutter1994fast; when only first derivatives are exposed, Algorithm 1 uses central finite differences of $nabla ell$. The oracle exposes no probabilistic program graph, no parameter names, and no split between prior and likelihood log-densities.

== Rotated multi-driver scale-coupled posteriors

We study targets whose log-density decomposes, in some unknown coordinate system, into $K >= 1$ scale-coupled quadratic blocks embedded inside a smooth remainder:
$ ell(z) = F(z) - 1/2 sum_(k=1)^K exp(-2 a_k^top z) norm(C_k z - d_k)_2^2 + c^top z + c_0, $ <eq:target_family>
where:
- $a_1, dots, a_K in RR^d without {0}$ are linearly independent *driver covectors* controlling the log-scales $t_k = a_k^top z$;
- each *child covector matrix* $C_k in RR^(n_k times d)$ has full row rank $n_k >= 2$ (also written $m_k = n_k$ for subspace dimension), symmetric positive-semidefinite precision factor $P_k = C_k^top C_k$, and *center offset* $d_k in RR^(n_k)$ (so $norm(C_k z - d_k)_2^2 = (z - mu_k)^top P_k (z - mu_k)$ for any neck point $mu_k$ with $C_k mu_k = d_k$);
- the stacked $n_Q times d$ block matrix $Q = [C_1^top, dots, C_K^top, a_1, dots, a_K]^top$, with total child count $n_c = sum_(k=1)^K n_k$ and $n_Q = n_c + K <= d$, has full row rank $n_Q$, leaving $r = d - n_Q >= 0$ *leftover complement* coordinates (such as regression intercepts, network biases, or uncoupled parameters);
- $F : RR^d -> RR$ is twice continuously differentiable and collects driver hyperpriors, likelihood terms, and priors on leftover coordinates;
- $c^top z + c_0$ collects linear normalizer and offset terms, including $-alpha_k n_k a_k^top z$ for each block, with $alpha_k = 1$ for a Gaussian scale prior and $alpha_k = 0$ for a scale-coupled quadratic likelihood block.

This family captures centered funnels @neal2003slice, multilevel varying-intercept and varying-slope regressions @rubin1981estimation @gelman2007data @gelman2020ros, multi-layer Bayesian neural networks with per-layer weight scales, and *any* invertible affine transformation $z = A u + b$ ($A in GL(d, RR)$, $b in RR^d$) of those models. Under $z = A u + b$, @eq:target_family keeps the exact same algebraic form for the pulled-back log-density $tilde(ell)(u) = ell(A u + b) + log |det A|$ with transformed parameters
$ tilde(a)_k = A^top a_k, quad tilde(C)_k = exp(-a_k^top b) C_k A, quad tilde(d)_k = exp(-a_k^top b) (d_k - C_k b), quad tilde(F)(u) = F(A u + b), $ <eq:affine_transform>
plus the additive constant $+log |det A|$ from the affine Jacobian (with $c^top b$ absorbed into $c_0$). Neither $A$ nor $b$ is known to the algorithm.

== Why global linear maps fail and why black-box detection needs a gate

Suppose $K = 1$ with a true scale prior ($alpha_1 = 1$, $c = -n_1 a_1$). Along the driver coordinate $t = a_1^top z$, the Hessian precision on the child subspace scales as $exp(-2 t) P_1$. Across a typical range $t in [-4, 4]$, local eigenvalues span a factor of $e^(16) approx 8.9 times 10^6$. No constant mass matrix $M in RR^(d times d)$ can equalize curvature across both ends of that range: preconditioning to the mouth ($t > 0$) causes leapfrog instability in the neck ($t < 0$), whereas preconditioning to the neck forces tiny steps across the mouth.

Conversely, suppose a block in @eq:target_family has $alpha_k = 0$. For example, consider an already non-centered hierarchical model in which standardized random effects $b_"raw" ~ cal(N)(0, I_(n_k))$ appear in a Gaussian likelihood with ratio precision $(sigma_b / sigma_y)^2 = exp(-2 (log sigma_y - log sigma_b))$. Because $-alpha_k n_k a_k^top z$ is linear in $z$, its Hessian is identically zero:
$ nabla^2 ell(z) = nabla^2 F(z) - sum_(k=1)^K nabla^2 [ 1/2 exp(-2 a_k^top z) norm(C_k z - d_k)_2^2 ] $ <eq:hess_blind>
does not depend on $(alpha_1, dots, alpha_K)$. Any black-box method that builds a non-centering map solely from second derivatives therefore mistakes likelihood blocks ($alpha_k = 0$) for scale priors ($alpha_k = 1$). Resolving @eq:target_family through an unsplit black-box oracle requires two coupled ingredients: an affine-invariant spectral extractor for $(a_k, C_k, d_k)$ (Section 4), and a first-order measure-theoretic gate that separates $alpha_k = 1$ from $alpha_k = 0$ using only $nabla ell$ (Section 5).

= Related Work and Positioning

Five lines of research address hierarchical funnels, black-box geometry, generalized Hessian pencils, and prior--likelihood diagnostics. We review each area and summarize the methodological boundaries in @tab:comparison.

== Hierarchical funnels and white-box reparameterization

Neal @neal2003slice introduced the ten-dimensional funnel to show how contracting necks defeat fixed-scale samplers without tripping naive diagnostics. Papaspiliopoulos, Roberts, and Sköld @papaspiliopoulos2003noncentred @papaspiliopoulos2007general formalized centered (CP) versus non-centered (NCP) parameterizations and partial non-centering: NCP decouples weak-data hierarchies from the neck singularity, whereas CP outperforms NCP when data tightly pin group effects. Yu and Meng @yu2011center combined both views in Gibbs sampling via the Ancillarity--Sufficiency Interweaving Strategy (ASIS).

For gradient-based samplers, Betancourt and Girolami @betancourt2015hamiltonian analyzed the differential-geometric obstruction funnels pose to Euclidean HMC, recommending non-centering as a structural repair. Prior specification strongly influences neck geometry: Gelman @gelman2006prior established half-$t$ and half-Cauchy scale priors for hierarchical variance components, while Eight Schools @rubin1981estimation and multilevel Radon regressions @gelman2007data @gelman2020ros remain standard testbeds. Gorinova, Moore, and Hoffman @gorinova2020automatic automated partial non-centering through Variationally Inferred Parameterisation (VIP), interpolating continuously between CP and NCP on a probabilistic program graph. Yao, Vehtari, and Gelman @yao2022stacking showed how stacking combines non-mixing runs, though stacking does not repair the local geometry of an unnavigable neck.

Both VIP and manual non-centering are *white-box* and *axis-aligned*: they read prior sites directly from program syntax (which also separates priors from likelihoods) and cannot discover funnels hidden behind an unknown invertible affine mixing $z = A u + b$.

== Black-box transport maps, neural flows, and global preconditioning

Measure transport flattens target geometry directly from a black-box oracle by pushing a standard reference through an invertible map @marzouk2016introduction. Parno and Marzouk @parno2018transport adaptively fit polynomial triangular maps inside MCMC, and Baptista, Marzouk, and Zahm @baptista2024monotone established representation and learning theory for monotone triangular maps. Using neural parameterizations, Hoffman et al. @hoffman2019neutra (presented at AABI 2018) introduced NeuTra HMC, training an inverse autoregressive flow via variational inference before sampling in latent space. Gabrié, Rotskoff, and Vanden-Eijnden @gabrie2022adaptive coupled normalizing flows with adaptive MCMC proposals. A systematic empirical evaluation by Nabergoj and Štrumbelj @nabergoj2025empirical documented the practical sensitivity of flow-augmented MCMC to architecture choices, optimization cost, and reverse-KL under-coverage of narrow necks.

A lighter black-box family fits *global linear* preconditioners or trajectory-length schedules. ChEES @hoffman2021chees and MEADS @hoffman2022meads adapt HMC trajectories across parallel chains, Pathfinder @zhang2022pathfinder builds low-rank-plus-diagonal Gaussian approximations along quasi-Newton optimization paths, and Fisher-divergence preconditioning @seyboldt2026fisher (implemented in `nutpie` @seyboldt2025nutpie) fits mass matrices directly from gradients. Global linear preconditioners handle arbitrary rotations, but no constant mass matrix removes exponential curvature variation along a funnel. NeckPencil recovers the nonlinear non-centering diffeomorphism algebraically, freezes it without an optimization loop, and composes underneath Fisher preconditioning or NUTS.

== Riemannian, position-dependent, and variable-step HMC

Riemannian and variable-step methods keep the original coordinates and adapt the metric or step size along every trajectory. Girolami and Calderhead @girolami2011rmhmc introduced Riemann Manifold HMC (RMHMC) using a position-dependent Fisher metric and implicit generalized leapfrog integrators. Because the negative Hessian is indefinite in non-log-concave funnel regions, Betancourt @betancourt2013general proposed the SoftAbs metric, smoothly taking absolute values of Hessian eigenvalues via spectral decomposition at $O(d^3)$ cost per implicit step. Livingstone et al. @livingstone2019geometric characterized geometric ergodicity for HMC, and Livingstone, Faulkner, and Roberts @livingstone2019kinetic analyzed non-Gaussian kinetic energies for varying scales. Kleppe @kleppe2019dynamically developed dynamically rescaled HMC for hierarchical models and later studied numerical randomized HMC with state-dependent event rates @kleppe2022connecting.

More recently, reversible variable-step integrators have achieved strong multiscale performance without full Riemannian metrics. Modi, Barnett, and Carpenter @modi2024delayed introduced Delayed Rejection HMC (DR-HMC), Turok, Modi, and Carpenter @turok2025drghmc extended delayed rejection to generalized single-step HMC (DR-G-HMC), and Bou-Rabee, Carpenter, Kleppe, and Liu @bourabee2026walnuts introduced WALNUTS, using reversible dyadic micro-step adaptation within each NUTS orbit. All of these methods pay recurring per-step overhead during production sampling because they adapt to the funnel at every step without flattening it. A frozen NeckPencil transport flattens the funnel before production begins and composes orthogonally with NUTS, DR-HMC, DR-G-HMC, and WALNUTS alike.

== Generalized Hessian pencils, likelihood-informed subspaces, and affine invariance

The closest mathematical neighbors to NeckPencil are generalized-eigenproblem dimension-reduction methods for Bayesian inverse problems. Martin et al. @martin2012stochastic used prior-preconditioned low-rank Hessians for Stochastic Newton MCMC. Cui et al. @cui2014likelihood formalized Likelihood-Informed Subspaces (LIS) via the generalized eigenproblem
$ H_"lik" v = lambda Gamma_"pr"^(-1) v, $ <eq:lis>
identifying directions where likelihood curvature dominates prior precision. Spantini et al. @spantini2015optimal proved optimality of these low-rank updates in linear inverse problems, Cui, Law, and Marzouk @cui2016dimension embedded LIS in dimension-independent MCMC, and Zahm et al. @zahm2022certified extended the theory to nonlinear targets via certified dimension reduction (CDR) using logarithmic Sobolev inequalities and expected gradient outer products against the prior covariance. Constantine @constantine2015active developed Active Subspaces from gradient outer products for scalar quantities of interest.

NeckPencil differs from LIS, CDR, and Active Subspaces in three structural ways:
+ *Unsplit vs. split oracle.* LIS and CDR require separate prior and likelihood oracles ($Gamma_"pr"$ and $H_"lik"$ or $nabla log cal(L)$). NeckPencil accesses only a single unsplit black-box $ell(z)$ oracle.
+ *Two-point total-Hessian pencil vs. prior--likelihood pencil.* LIS and CDR compare likelihood curvature to prior precision. NeckPencil forms $H(x_1)^(-1) H(x_2)$ across two parameter points $x_1, x_2$. Under any invertible affine map $z = A u$, this pencil transforms by exact similarity and exposes repeated scale-coupled eigenvalues $r_k = exp(-2 a_k^top Delta z)$ regardless of any prior--likelihood split. That same indifference to the split creates the prior--likelihood identifiability obstruction solved in Section 5.
+ *Nonlinear diffeomorphism vs. linear subspace.* LIS, CDR, and Active Subspaces construct linear subspaces for dimension reduction. NeckPencil extracts exact driver covectors via eigenspace second differences and builds a global nonlinear $C^2$ diffeomorphism.

In affine-invariant sampling, ensemble methods such as stretch moves @goodman2010ensemble @foremanmackey2013emcee, ensemble preconditioning @leimkuhler2018ensemble, and affine-invariant interacting Langevin dynamics @garbunoinigo2020affine preserve invariance under linear maps $z = A u$ but still slow down in exponentially contracting nonlinear necks. Our spectral and perturbation analysis draws on standard symmetric and generalized matrix-pencil theory @stewart1990matrix @parlett1998symmetric @golub2013matrix and exact forward-over-reverse Hessian-vector products @pearlmutter1994fast.

== Prior--likelihood diagnostics and shrinkage funnels

Diagnostics for HMC failure in funnels center on divergent transitions @betancourt2017divergences, energy-Bayesian fraction of missing information (E-BFMI) @betancourt2016diagnosing, and rank-normalized folded split-$hat(R)$ alongside bulk and tail ESS @vehtari2021rank. Shrinkage priors such as the regularized horseshoe @piironen2017sparsity induce heavy-tailed multi-scale funnels that test both white-box and black-box transforms.

For diagnosing prior versus likelihood influence, Kallioinen et al. @kallioinen2024detecting introduced power-scaling sensitivity (`priorsense`), perturbing $log p_(alpha, delta)(theta | y) = alpha log p(theta) + delta log p(y | theta)$ post-hoc via importance sampling. Unlike `priorsense`, which requires separate prior and likelihood log-densities and runs after sampling, our neck-mass rate $kappa / n$ discriminates true scale priors from scale-coupled likelihood blocks *before* production sampling using only the unsplit black-box gradient $nabla ell$.

#figure(
  tab(table(
    columns: (1.45fr, 1.1fr, 0.72fr, 0.78fr, 0.82fr, 0.92fr, 0.72fr, 0.78fr),
    align: (left, left, center, center, center, left, center, center),
    table.hline(),
    table.header(
      [*Method Family*],
      [*Oracle Required*],
      [*Affine Invariant?*],
      [*Rotated Multi-Driver?*],
      [*Prior--Lik Safe?*],
      [*Per-Step Cost*],
      [*Drop-In Wrapper?*],
      [*Global $C^2$ Map?*],
    ),
    table.hline(stroke: 0.5pt),
    [White-box / VIP @gorinova2020automatic @yu2011center],
    [Split PPL AST],
    [No],
    [No],
    [By syntax],
    [Zero],
    [No (PPL)],
    [Yes],
    [Neural / poly flows @hoffman2019neutra @parno2018transport @baptista2024monotone],
    [Unsplit $ell, nabla ell$],
    [Weak],
    [Approx.],
    [Implicit],
    [Flow eval + Jac],
    [Yes],
    [Learned],
    [Linear precond. @zhang2022pathfinder @seyboldt2026fisher],
    [Unsplit $ell, nabla ell$],
    [Yes],
    [No],
    [N/A],
    [Zero (const $M$)],
    [Yes],
    [Linear],
    [LIS / CDR @cui2014likelihood @zahm2022certified],
    [Split $Gamma_"pr", H_"lik"$],
    [Prior-wh.],
    [Linear only],
    [Split oracle],
    [Subspace proj.],
    [Partial],
    [No],
    [Affine ensembles @goodman2010ensemble @garbunoinigo2020affine],
    [Unsplit $ell$ (or $nabla ell$)],
    [Yes],
    [No],
    [N/A],
    [Ensemble $K >> d$],
    [No],
    [No],
    [RMHMC / WALNUTS @girolami2011rmhmc @betancourt2013general @modi2024delayed @bourabee2026walnuts],
    [Unsplit $ell, nabla ell$ (+$H$)],
    [Metric-dep.],
    [Dynamic],
    [N/A],
    [High / recurring],
    [No],
    [No],
    [Power-scaling @kallioinen2024detecting],
    [Split prior + lik],
    [N/A],
    [No],
    [Post-hoc],
    [Post-hoc IS],
    [Diag.],
    [No],
    [*NeckPencil + $kappa/n$ (this work)*],
    [*Unsplit $ell, nabla ell$ (+2 $H$)*],
    [*Exact*],
    [*Algebraic*],
    [*$kappa/n < 1/2$ + sep.*],
    [*Zero (frozen)*],
    [*Yes*],
    [*Exact $C^2$*],
    table.hline(),
  )),
  caption: [Comparison of NeckPencil and the $kappa/n$ neck-mass gate against white-box reparameterization, learned transport maps, global linear preconditioners, prior--likelihood generalized eigenproblems (LIS/CDR), affine-invariant ensembles, Riemannian/adaptive-step HMC, and post-hoc sensitivity diagnostics.],
) <tab:comparison>

= Affine-Invariant Spectral Neck Pencils and Frozen Transport

We now derive the algebraic machinery that recovers all drivers $a_k$, child blocks $(C_k, d_k)$, and complement coordinates from two-point Hessian evaluations, and constructs a global $C^2$ diffeomorphism with exact volume accounting.

== Two-point Hessian pencil and generalized eigenspace multiplicity

Consider a single scale-coupled quadratic block $q(z) = -1/2 exp(-2 a^top z) (z - mu)^top P (z - mu)$ with driver covector $a in RR^d without {0}$, center $mu in RR^d$, and symmetric matrix $P in RR^(d times d)$ (in @eq:target_family, $P = C^top C$). Differentiating twice gives the negative Hessian action $M(z) e := -nabla^2 q(z) e$ on any vector $e in RR^d$:
$ M(z) e = exp(-2 a^top z) [ P e - 2 (a^top e) P (z - mu) - 2 ((z - mu)^top P e) a + 2 ((z - mu)^top P (z - mu)) (a^top e) a ]. $ <eq:group_hess_action>
The rank-1 cross terms involving $(z - mu)^top P e$ depend on position $z$ and do not scale by $exp(-2 a^top z)$ on all of $RR^d$. On a codimension-1 hyperplane inside the child subspace, however, those cross terms cancel identically between any two points $z_1, z_2 in RR^d$.

#theorem(title: "Affine similarity and generalized eigenspace multiplicity")[
  Let $H_1, H_2 in RR^(d times d)$ and let $A in GL(d, RR)$ define an invertible linear coordinate map $z = A u$ with transformed Hessians $tilde(H)_i = A^top H_i A$ ($i = 1, 2$).
  (a) *Affine similarity:* If $H_1$ is invertible, then $tilde(H)_1^(-1) tilde(H)_2 = A^(-1) (H_1^(-1) H_2) A$. More generally, for any $lambda in RR$ and $e in RR^d$, $H_2 e = lambda H_1 e$ implies $tilde(H)_2 (A^(-1) e) = lambda tilde(H)_1 (A^(-1) e)$, so all generalized eigenvalues and geometric multiplicities are invariant under invertible affine maps $z = A u + b$.
  (b) *Exact $(m - 1)$ multiplicity lower bound:* Let $P in RR^(d times d)$ be symmetric, let $a, mu, z_1, z_2 in RR^d$ with $Delta z = z_2 - z_1$, and let $V subset.eq ker(a^top)$ be an $m$-dimensional subspace. Define the hyperplane $W := { e in V : (P Delta z)^top e = 0 }$. Then:
  (i) for every $e in W$, $M(z_2) e = r M(z_1) e$ identically with $r := exp(-2 a^top Delta z)$;
  (ii) $dim(W) >= m - 1$; and
  (iii) under any $A in GL(d, RR)$, the pulled-back subspace $W_A := A^(-1) W$ satisfies $dim(W_A) = dim(W) >= m - 1$, and every $tilde(e) in W_A$ satisfies $tilde(M)(u_2) tilde(e) = r tilde(M)(u_1) tilde(e)$ with the identical eigenvalue $r = exp(-2 (A^top a)^top (A^(-1) Delta z))$.
]

#proof[
  For (a), $(A^(-1) H_1^(-1) A^(-top)) (A^top H_1 A) = A^(-1) H_1^(-1) (A^(-top) A^top) H_1 A = I_d$, so $tilde(H)_1^(-1) = A^(-1) H_1^(-1) A^(-top)$ and $tilde(H)_1^(-1) tilde(H)_2 = A^(-1) (H_1^(-1) H_2) A$. For a generalized eigenpair $H_2 e = lambda H_1 e$,
  $ tilde(H)_2 (A^(-1) e) = A^top H_2 (A A^(-1) e) = A^top (lambda H_1 e) = lambda A^top H_1 (A A^(-1) e) = lambda tilde(H)_1 (A^(-1) e). $
  Translation $b$ leaves Hessians unchanged, establishing affine invariance.

  For (b)(i), take $e in W$. Since $e in V subset.eq ker(a^top)$, we have $a^top e = 0$. Using symmetry $P = P^top$ and $(P Delta z)^top e = 0$,
  $ (z_2 - mu)^top P e - (z_1 - mu)^top P e = (z_2 - z_1)^top P e = (P Delta z)^top e = 0, $
  so $(z_2 - mu)^top P e = (z_1 - mu)^top P e$. Substituting $a^top e = 0$ and this equality into @eq:group_hess_action gives
  $ M(z_2) e = exp(-2 a^top z_2) [ P e - 2 ((z_1 - mu)^top P e) a ] = exp(-2 a^top Delta z) M(z_1) e = r M(z_1) e, $
  because $exp(-2 a^top Delta z) exp(-2 a^top z_1) = exp(-2 a^top z_2)$.

  For (b)(ii), consider the linear functional $phi.alt : V -> RR$ defined by $phi.alt(e) = (P Delta z)^top e$. By rank--nullity, $dim(ker phi.alt) + dim("im" phi.alt) = dim(V) = m$. Since $"im" phi.alt subset.eq RR$ has dimension at most $1$, $dim(W) = dim(ker phi.alt) >= m - 1$.

  For (b)(iii), left multiplication by $A^(-1)$ is a linear isomorphism on $RR^d$, so $dim(W_A) = dim(W) >= m - 1$. The transformed driver and step satisfy $(A^top a)^top (A^(-1) Delta z) = a^top (A A^(-1) Delta z) = a^top Delta z$, and part (a) yields $tilde(M)(u_2) tilde(e) = r tilde(M)(u_1) tilde(e)$.
]

Theorem 1's exact eigenvalue identity holds for an isolated scale-coupled quadratic block ($nabla^2 F equiv 0$). Under general nonzero smooth background curvature $F$, spectral recovery is *approximate*. For example, even with isotropic quadratic background curvature $F(t, s) = -1/2 (t^2 + norm(s)_2^2)$, the child-block pencil eigenvalues become $(1 + exp(-2 t_2)) / (1 + exp(-2 t_1))$ instead of $exp(-2 (t_2 - t_1))$, converging to $r_k = exp(-2 a_k^top Delta z)$ in the high-curvature neck regime where $exp(-2 a_k^top x_1) >> norm(nabla^2 F)$. Appendix A.3 analyzes the generalized-pencil residual induced by $nabla^2 F(z)$ on the child hyperplane $W$. Stepping into the neck suppresses relative residuals as $O(norm(nabla^2 F) exp(2 a_k^top x_1))$, subject to the conditioning and spectral-separation hypotheses needed for nonnormal pencil eigenvalue bounds.

== Exact leakage-canceling driver recovery

Once $H_1^(-1) H_2$ yields a repeated real positive eigenvalue $r_k$ and a basis for its eigenspace $W_k$, we recover the driver covector $a_k$ from gradient second differences. Differentiating an isolated block $q(z) = -1/2 exp(-2 a^top z) (z - mu)^top P (z - mu)$ once gives
$ nabla q(z) = exp(-2 a^top z) [ ((z - mu)^top P (z - mu)) a - P (z - mu) ]. $
For any vector $e in ker(a^top)$ (in particular any $e in W_k$), we have $a^top (x_1 plus.minus e) = a^top x_1$. The symmetric second difference of the gradient at $x_1$ therefore cancels both the linear term $-P(z - mu)$ and the cross term $2 (x_1 - mu)^top P e$ identically:
$ T(x_1, e) := 1/2 [ nabla q(x_1 + e) + nabla q(x_1 - e) - 2 nabla q(x_1) ] = [ exp(-2 a^top x_1) (e^top P e) ] a. $ <eq:second_diff>
Whenever $e^top P e > 0$, $T(x_1, e)$ satisfies the *collinear-probe hypothesis* $T = c a$ for an unknown positive scalar $c > 0$. Under nonzero smooth background curvature $F$, third-order derivatives of $F$ perturb $T$ away from exact collinearity with $a$, making recovery approximate in the high-curvature neck regime where the quadratic block dominates. Whenever the collinear-probe hypothesis $T = c a$ holds, the pencil eigenvalue $r = exp(-2 a^top Delta z)$ removes *any* positive scalar factor $c > 0$ exactly.

#theorem(title: "Exact leakage-canceling driver covector recovery")[
  Let $a, Delta z in RR^d$ satisfy $a^top Delta z != 0$, and let $r := exp(-2 a^top Delta z)$. Suppose a probe vector $T in RR^d$ satisfies $T = c a$ for an unknown positive scalar $c > 0$. Then
  $ (-ln r) / (2 (T^top Delta z)) T = a. $ <eq:driver_recovery>
]

#proof[
  Since $ln r = -2 a^top Delta z$ and $T^top Delta z = c (a^top Delta z)$ with $c > 0$ and $a^top Delta z != 0$, the denominator $2 (T^top Delta z)$ is nonzero and
  $ (-ln r) / (2 (T^top Delta z)) T = (2 (a^top Delta z)) / (2 c (a^top Delta z)) (c a) = c^(-1) (c a) = a. $
]

Theorem 2 supplies two built-in verification screens for Algorithm 1. First, writing $hat(T) = T / norm(T)_2$, the rescaling factor $s = (-ln r) / (2 (hat(T)^top Delta z))$ must be strictly *positive*, because $c > 0$ ensures $T$ already points in the exact sign of $a$. A negative $s$ signals a spurious non-funnel eigenvalue cluster. Second, since $a$ is orthogonal to the child subspace $V$, a true quadratic child block satisfies $norm(Pi_(W_k) T)_2 / norm(T)_2 approx 0$, catching non-Gaussian third-order curvature inside $W_k$. Repeating the second difference along two independent random unit vectors $e_1, e_2 in W_k$ verifies directional and magnitude agreement before admitting $a_k$.

== Isolated deep-neck block recovery, unimodular complement shear, and $C^2$ flat-top transport

After recovering $K$ linearly independent driver covectors stacked as rows of $A_s in RR^(K times d)$, we extract each child block $(C_k, d_k)$ without cross-driver interference, decouple the leftover complement coordinates, and assemble the frozen transport.

*Isolated dual stepping and exact $(C_k, d_k)$ extraction.* Build a symmetric positive-definite reference metric $M_b = 1/2 (|H(z_0)| + |H(z_1)|)$ from two separated warmup anchors with eigenvalue floor $10^(-2)$, and factor $M_b^(-1) = R R^top$. For each driver $k in {1, dots, K}$, the minimum-$M_b$-norm isolated dual direction
$ v_k = M_b^(-1) A_s^top (A_s M_b^(-1) A_s^top)^(-1) e_k $ <eq:isolated_dual>
satisfies $a_k^top v_k = 1$ and $a_j^top v_k = 0$ for all $j != k$. Stepping along $x = z_0 + s v_k$ with $s < 0$ enters *only* driver $k$'s neck while holding every other driver's log-scale constant. Using the oblique projector $K_k = I_d - v_k a_k^top$ (so $K_k^top a_k = 0$ and $K_k v_k = 0$), the rescaled projected negative Hessian
$ P_k = K_k^top ( -H(x) / exp(-2 a_k^top x) ) K_k $ <eq:pk_extract>
annihilates all rank-1 driver cross terms in @eq:group_hess_action and converges as $s -> -infinity$ to $tilde(C)_k^top tilde(C)_k$, where $tilde(C)_k = C_k K_k$ is the component of $C_k$ orthogonal to $v_k$. Its rank $n_k$ is detected in affine-invariant coordinates via the spectral gap of $R^top P_k R$, yielding $tilde(C)_k in RR^(n_k times d)$ with orthogonal rows and right pseudoinverse $C_(w,k)^top$.

Note that $C_k$ may also have a nonzero component along $a_k^top$ (for example, when the child center depends linearly on the driver or after an affine shear): $C_k = tilde(C)_k + t_k a_k^top$ for a vector $t_k in RR^(n_k)$. At the deep-neck point $x$, let $w_0 = exp(-2 a_k^top x)$, $M_"sc" = -H(x) / w_0$, and $g_w = -(K_k^top nabla ell(x)) / w_0$. From @eq:group_hess_action, the residual vector $y(x) := C_k x - d_k$ and the driver-component vector $t_k$ satisfy the closed-form linear identities
$ y(x) = C_(w,k)^top g_w, quad t_k = C_(w,k)^top ( K_k^top M_"sc" v_k + 2 g_w ), quad C_k = tilde(C)_k + t_k a_k^top, quad d_k = C_k x - y(x). $ <eq:ck_dk_recovery>
Recovering $t_k$ captures rotated or sheared dependencies between child coordinates and drivers exactly.

*Median centering and unimodular complement shear.* For each admitted block $k$, we compute the warmup median $ell_(0,k) = med(a_k^top z)$ and absorb $exp(-ell_(0,k))$ into $(C_k, d_k)$. The shifted driver coordinate $t_k = a_k^top z - ell_(0,k)$ is then centered at $0$ in the typical set. Stacking the rescaled child rows and driver rows yields $Q in RR^(n_Q times d)$ ($n_Q = n_c + K$).

When leftover complement coordinates exist ($r = d - n_Q > 0$), an arbitrary basis $K_0 in RR^(r times d)$ for the complement (such as an orthonormal basis $D_b^top$ for $ker(Q)$) can shear child weights into leftover parameters inside $B = F^(-1)$, creating artificial exponential driver stiffness in the pulled-back gradient. Replacing $K_0$ by $K_0 - S Q$ for a shear matrix $S in RR^(r times n_Q)$ left-multiplies the frame $F_0 = [Q; K_0]$ by a lower block-unitriangular matrix $L_S$ of determinant $1$. In Algorithm 1, we estimate $S$ from stored warmup draws and gradients (zero extra oracle evaluations) by regressing likelihood-residual child and driver scores onto the leftover score modes $G_b = G D_b$ with mode-wise positive-part James--Stein shrinkage. We accept $S$ when it does not increase driver-score variance beyond a $0.1\%$ tolerance, then row-orthonormalize $K_0$ via thin QR.

*Block-orthogonal gauge alignment and $C^2$ flat-top saturation.* Within each child block $k$, replacing $(C_k, d_k) |-> (Q_k^top C_k, Q_k^top d_k)$ by an orthogonal matrix $Q_k in Orth(n_k)$ leaves the standard normal child prior $exp(-1/2 norm(q_k)_2^2)$ unchanged. Choosing $Q_k$ to diagonalize within-block data curvature under $M_b$ (or empirical Fisher gradients) improves downstream diagonal preconditioning at zero extra oracle calls. To prevent floating-point overflow during extreme driver-tail excursions, we wrap each driver log-scale $t_k$ in the smooth $C^2$ flat-top saturation $phi_B : RR -> RR$ with cap $B > 0$ (default $B = 13 ln 2$, spanning scale factors up to $2^(13)$ and precision ratios up to $2^(26)$):
$ phi_B (t) := cases(
  t \, & |t| <= 3/4 B \,,
  sgn(t) ( 3/4 B + 1/4 B tanh( (|t| - 3/4 B) / (1/4 B) ) ) \, & |t| > 3/4 B .
) $ <eq:flat_top>
Because $t_k$ is median-centered around $0$, the bulk of posterior mass sits near the center of the linear identity core $|t_k| <= 3/4 B$ ($approx plus.minus 6.76$ nats). Inside that core, $phi_B (t_k) = t_k$ equals the exact unbounded non-centering map; outside it ($|t_k| > 3/4 B$), extreme excursions saturate smoothly.

Partition transported coordinates as $u = (q, t, b) in RR^(n_c) times RR^K times RR^r$, let $g : {1, dots, n_c} -> {1, dots, K}$ map each child index to its driver group, define the multi-driver core map
$ Psi(q, t, b) := ( ( exp(phi_B (t_(g(j)))) q_j )_(j=1)^(n_c), t, b ), $ <eq:core_map>
and set $T(u) := z_"off" + B Psi(u)$, where $B = F^(-1)$ and $z_"off" = B d_"off"$ with $d_"off" = [d_1; dots; d_K; ell_0; d_b]$.

#theorem(title: [Unimodular complement shear, $C^2$ flat-top saturation, gauge invariance, and global diffeomorphism])[
  Assume $F_0 = [Q; K_0] in GL(d, RR)$ has full rank, $B_0 > 0$ is the saturation cap (written $B_"cap"$ here to avoid clash with $B = F^(-1)$), and $Q_k in Orth(n_k)$ for each $k = 1, dots, K$.
  (a) *Unimodular complement shear:* For any $S in RR^(r times n_Q)$, the lower block-unitriangular matrix $L_S := mat(I_(n_Q), 0; -S, I_r)$ satisfies $det(L_S) = 1$, $L_S^(-1) = L_(-S)$, $det(L_S F_0) = det(F_0)$, and defines a global bijection on $RR^d$.
  (b) *$C^2$ flat-top saturation:* The function $phi_(B_"cap")$ in @eq:flat_top satisfies $phi_(B_"cap")(t) = t$ on $|t| <= 3/4 B_"cap"$, $|phi_(B_"cap")(t)| < B_"cap"$ for all $t in RR$, and is twice continuously differentiable on all of $RR$ with $phi'_(B_"cap")(t) = 1$ on $|t| <= 3/4 B_"cap"$, $phi'_(B_"cap")(t) = 1 - tanh^2((|t| - 3/4 B_"cap") / (1/4 B_"cap")) in (0, 1]$ on $|t| > 3/4 B_"cap"$, and $phi''_(B_"cap")(plus.minus 3/4 B_"cap") = 0$ from both sides.
  (c) *Global diffeomorphism and exact pullback:* Setting $F = L_S F_0$ (optionally block-rotated by $Q_k$) and $B = F^(-1)$, the transport $T(u) = z_"off" + B Psi(u)$ is a global $C^2$ diffeomorphism on $RR^d$ with explicit inverse $T^(-1)(x) = Psi^(-1)(F x - d_"off")$. For every measurable $f : RR^d -> [0, infinity]$,
  $ integral_(RR^d) f(T(u)) |det B| exp( sum_(k=1)^K n_k phi_(B_"cap")(t_k) ) dif u = integral_(RR^d) f(x) dif x, $ <eq:pullback_lintegral>
  so the exact pulled-back log-density is
  $ log tilde(p)_u (u) = ell(T(u)) + log |det B| + sum_(k=1)^K n_k phi_(B_"cap")(t_k). $ <eq:pullback_logp>
  (d) *Block-orthogonal gauge invariance:* For every $Q_k in Orth(n_k)$ ($Q_k^top Q_k = Q_k Q_k^top = I_(n_k)$), $norm(Q_k^top v)_2^2 = norm(v)_2^2$, $|det Q_k| = 1$, and $Q_k^top (exp(s) q_k) = exp(s) (Q_k^top q_k)$ for all $s in RR$ and $q_k in RR^(n_k)$.
]

Appendix A gives a complete proof of Theorem 3, including the Fubini--Tonelli Lebesgue change-of-variables argument, the $C^2$ junction verification for $phi_(B_"cap")$, and the exact reverse-mode pullback gradient formula requiring zero extra oracle evaluations per leapfrog step.

= The Prior--Likelihood Identifiability Obstruction and Neck-Mass Discrimination

Section 4 shows how to extract $(a_k, C_k, d_k)$ from two Hessians. We now prove why Hessian extraction *alone* is unsafe on an unsplit black-box oracle, and derive an exact first-order criterion that removes the obstruction.

== Why local Hessian curvature cannot separate priors from likelihoods

Consider a rank-$n$ ($n >= 1$) scale-coupled quadratic block with normalizer coefficient $alpha in RR$ and smooth remainder $g : RR -> RR$:
$ ell_alpha (t, s) := -alpha n t - 1/2 exp(-2 t) norm(s - d)_2^2 + g(t), quad (t, s) in RR times RR^n. $ <eq:block_model_1d>
Two standard statistical structures instantiate @eq:block_model_1d:
- *True hierarchical scale prior ($alpha = 1$):* A centered Gaussian prior $s | t ~ cal(N)(d, e^(2 t) I_n)$ contributes $-n t - 1/2 e^(-2 t) norm(s - d)_2^2$ to the log-density, while $g(t)$ collects the driver hyperprior (and any likelihood terms independent of $s$ at the neck).
- *Scale-coupled likelihood block ($alpha = 0$):* Consider an already non-centered multilevel regression with standardized group effects $s ~ cal(N)(0, I_n)$ and observations $y_i ~ cal(N)(mu + sigma_b s_(g(i)), sigma_y^2)$. The likelihood quadratic in $s$ carries precision $(sigma_b / sigma_y)^2 = exp(-2 t)$ with $t = log sigma_y - log sigma_b$. The prior on $s$ does not depend on $t$, and the observation normalizer $-N log sigma_y$ does not cancel the fiber volume along the driver direction $t$ (in particular, as $log sigma_b$ varies with $log sigma_y$ pinned by data, the block carries no $-n t$ normalizer).

Because $-alpha n t$ is linear in $t$, the Hessian $nabla^2 ell_alpha (t, s)$ is *identical* for all $alpha in RR$. Yet the marginal posterior measure over $t$ depends critically on $alpha$.

#theorem(title: "Fiber-marginal mass retention obstruction")[
  Let $n >= 1$, $d in RR^n$, $alpha in RR$, and $g : RR -> RR$. Let $Z_n := integral_(RR^n) exp(-1/2 norm(y)_2^2) dif y = (2 pi)^(n/2)$. Then:
  (a) *Exact fiber marginal:* For every $t in RR$,
  $ integral_(RR^n) exp(ell_alpha (t, s)) dif s = exp((1 - alpha) n t) exp(g(t)) Z_n. $ <eq:fiber_marginal>
  In particular, for a true scale prior ($alpha = 1$) the fiber scaling factor $exp((1 - alpha) n t)$ is identically $1$ (giving $exp(g(t)) Z_n$), whereas for a likelihood block ($alpha = 0$) the marginal equals $exp(n t) exp(g(t)) Z_n$.
  (b) *Exponential vanishing for $alpha < 1$:* Whenever $alpha < 1$ (including $alpha = 0$), the fiber scaling factor satisfies $lim_(t -> -infinity) exp((1 - alpha) n t) = 0$ exponentially fast.
  (c) *Exact mass-retention characterization:* For every $n >= 1$ and $alpha in RR$,
  $ lim_(t -> -infinity) exp((1 - alpha) n t) = 1 quad <==> quad alpha = 1. $ <eq:mass_retention_iff>
]

#proof[
  For (a), apply the affine change of variables $s = d + e^t y$ on $RR^n$, which has constant Jacobian determinant $e^(n t) > 0$. Since $e^(-2 t) norm(s - d)_2^2 = e^(-2 t) e^(2 t) norm(y)_2^2 = norm(y)_2^2$,
  $ integral_(RR^n) exp(-alpha n t - 1/2 e^(-2 t) norm(s - d)_2^2 + g(t)) dif s
    &= integral_(RR^n) exp(-alpha n t - 1/2 norm(y)_2^2 + g(t)) e^(n t) dif y \
    &= exp((1 - alpha) n t) exp(g(t)) Z_n. $
  Setting $alpha = 1$ and $alpha = 0$ yields the two special cases immediately.

  For (b), if $alpha < 1$ and $n >= 1$, then $c := (1 - alpha) n > 0$, so $c t -> -infinity$ as $t -> -infinity$ and $exp(c t) -> 0$.

  For (c), if $alpha = 1$, then $exp((1 - alpha) n t) = exp(0) = 1$ for all $t$, so the limit is $1$. Conversely, suppose $lim_(t -> -infinity) exp((1 - alpha) n t) = 1$. By trichotomy on $alpha$ relative to $1$: if $alpha < 1$, part (b) forces $1 = 0$, a contradiction; if $alpha > 1$, then $(1 - alpha) n < 0$, so $(1 - alpha) n t -> +infinity$ and $exp((1 - alpha) n t) -> +infinity$ as $t -> -infinity$, contradicting convergence to $1$. Hence $alpha = 1$.
]

Theorem 4 governs the *fiber scaling factor* $exp((1 - alpha) n t)$ (while the full marginal over $t$ also includes $exp(g(t))$), explaining *why* non-centering a likelihood block ($alpha = 0$) harms sampling. For a true scale prior ($alpha = 1$), the fiber scaling factor stays identically $1$ as $t -> -infinity$; non-centering $s = d + e^t q$ adds the log-Jacobian $+n t$ to cancel $-n t$ exactly, producing a flat standard-normal fiber. On a likelihood block ($alpha = 0$), the fiber scaling factor vanishes exponentially as $exp(n t)$ when $t -> -infinity$. Applying $s = d + e^t q$ then adds an unmatched $+n t$ Jacobian, distorting the target geometry and turning well-conditioned coordinates into an artificial funnel.

== Coordinate-free vanishing on the neck and affine-invariant neck-mass rate

To detect $alpha$ without a prior--likelihood split, consider the coordinate-free $d$-dimensional block log-density
$ ell_alpha (z) := -alpha n (a^top z) - Q(z) + g(z), quad Q(z) := 1/2 exp(-2 a^top z) norm(C z - d)_2^2, $ <eq:block_model_vec>
where $a in RR^d without {0}$, $C in RR^(n times d)$ has rank $n >= 1$, and $d in RR^n$. Away from the neck $C z = d$, the gradient $nabla Q(z)$ contains the exponential term $-exp(-2 a^top z) norm(C z - d)_2^2 a$, which dominates $nabla ell_alpha (z)$ and masks the linear term $-alpha n a$. Evaluating at *any* point on the neck $C x_0 = d$, however, annihilates the directional derivative of $Q$ in *every* direction simultaneously.

#definition(title: "Normalized neck-mass scaling rate")[
  For a rank-$n$ ($n >= 1$) block, a neck point $x_0 in RR^d$ with $C x_0 = d$, and a dual driver direction $v_"neck" in RR^d$ satisfying $a^top v_"neck" = 1$, define the normalized *neck-mass rate*
  $ kappa / n := 1 + (v_"neck"^top nabla ell(x_0)) / n. $ <eq:kappa_def>
]

#theorem(title: [Vanishing quadratic neck derivative and exact linear/affine invariance of $kappa / n$])[
  Let $a in RR^d$, $C in RR^(n times d)$ ($n >= 1$), $d in RR^n$, $alpha in RR$, and $g : RR^d -> RR$.
  (a) *Universal vanishing on the neck:* At any $x_0 in RR^d$ satisfying $C x_0 = d$ and for *every* direction $v in RR^d$ (even if $C v != 0$),
  $ lr((dif) / (dif tau) Q(x_0 + tau v) |)_(tau = 0) = 0. $ <eq:quad_vanish>
  (b) *Exact rate formula:* If $a^top v_"neck" = 1$ and $tau |-> g(x_0 + tau v_"neck")$ is differentiable at $tau = 0$ with derivative $g'$, then $tau |-> ell_alpha (x_0 + tau v_"neck")$ has derivative $-alpha n + g'$ at $tau = 0$, and
  $ kappa / n = (1 - alpha) + g' / n. $ <eq:kappa_exact>
  (c) *Exact linear and affine coordinate invariance:* Under any invertible affine map $z = A u + b_0$ ($A in GL(d, RR)$, $b_0 in RR^d$), let $a' := A^top a$, $v' := A^(-1) v$, $C' := exp(-a^top b_0) C A$, $d' := exp(-a^top b_0) (d - C b_0)$, $x'_0 := A^(-1) (x_0 - b_0)$, and $tilde(ell)_alpha (u) := ell_alpha (A u + b_0) + log |det A|$. Then
  $ (a')^top v' = a^top v, quad C' x'_0 - d' = exp(-a^top b_0) (C x_0 - d), $
  so $C' x'_0 = d'$ if and only if $C x_0 = d$, and for all $tau in RR$, $tilde(ell)_alpha (x'_0 + tau v') = ell_alpha (x_0 + tau v) + log |det A|$. Consequently, the directional derivative at $tau = 0$ and the neck-mass rate $kappa / n$ are strictly invariant under arbitrary invertible affine reparameterizations.
]

#proof[
  For (a), since $C x_0 = d$, we have $C(x_0 + tau v) - d = tau (C v)$ and hence
  $ Q(x_0 + tau v) = [ 1/2 exp(-2 a^top x_0 - 2 (a^top v) tau) ] dot [ norm(C v)_2^2 tau^2 ]. $
  By the product rule at $tau = 0$, both $tau^2$ and $(dif / (dif tau))(tau^2) = 2 tau$ vanish at $tau = 0$, giving $(dif / (dif tau)) Q(x_0 + tau v)|_(tau = 0) = 0$.

  For (b), $-alpha n a^top (x_0 + tau v_"neck") = -alpha n (a^top x_0) - alpha n tau$ has derivative $-alpha n$ at $tau = 0$. Combining this with part (a) and the derivative $g'$ of $tau |-> g(x_0 + tau v_"neck")$ yields $v_"neck"^top nabla ell_alpha (x_0) = -alpha n + g'$. Substituting into @eq:kappa_def gives
  $ kappa / n = 1 + (-alpha n + g') / n = (1 - alpha) + g' / n. $

  For (c), compute $(a')^top v' = (A^top a)^top (A^(-1) v) = a^top (A A^(-1) v) = a^top v$ and $C' x'_0 - d' = exp(-a^top b_0) [ C A A^(-1)(x_0 - b_0) - (d - C b_0) ] = exp(-a^top b_0) (C x_0 - d)$. Since $exp(-a^top b_0) > 0$, $C' x'_0 = d'$ holds if and only if $C x_0 = d$. Furthermore, $A(x'_0 + tau v') + b_0 = (x_0 - b_0) + tau v + b_0 = x_0 + tau v$ for every $tau in RR$, so $tilde(ell)_alpha (x'_0 + tau v') = ell_alpha (x_0 + tau v) + log |det A|$ identically in $tau$. Differentiating at $tau = 0$ annihilates the constant $+log |det A|$, leaving $kappa / n$ unchanged.
]

Notice the exact scope of part (c). Invariance holds for *any* supplied direction $v$ transforming contravariantly as $v' = A^(-1) v$; our mechanized Lean 4 proof covers the linear map $z = A u$, and the proof above extends it to affine translations $z = A u + b_0$. When Algorithm 1 constructs the canonical neck-tangent direction $v_"neck"$ using the regularized reference metric $M_b = 1/2 (|H(z_0)| + |H(z_1)|)$ with eigenvalue floor $10^(-2)$, metric covariance is *approximate* for indefinite Hessians. Because the spectral absolute value $|H|$ and the absolute floor do not commute with general non-orthogonal congruences $A^top H A$, $v_"neck"$ is strictly covariant under orthogonal maps (or when $-H$ is positive definite above the floor) and approximately covariant under general affine shear.

== Midpoint separation, one-sided shrinkage preservation, and analytic separability

@eq:kappa_exact centers true scale priors ($alpha = 1$) at $kappa / n = 0$ and likelihood blocks ($alpha = 0$) at $kappa / n = 1$, placing their exact midpoint at $1/2$.

#theorem(title: "Midpoint separation and one-sided shrinkage preservation")[
  Let $n >= 1$ and $g' in RR$.
  (a) *Midpoint separation:* Whenever $abs(g') / n < 1/2$, every true scale prior ($alpha = 1$) satisfies $abs(kappa / n) < 1/2$ (and in particular $kappa / n < 1/2$), while every likelihood block ($alpha = 0$) satisfies $kappa / n > 1/2$.
  (b) *One-sided preservation of strongly regularized priors:* If a true scale prior ($alpha = 1$) has a strongly negative remainder slope $g' / n <= -1/2$, then $kappa / n = g' / n <= -1/2$ still satisfies the one-sided gate $kappa / n < 1/2$, whereas the two-sided gate $abs(kappa / n) < 1/2$ falsely rejects it.
]

#proof[
  For (a), by Theorem 5(b), $kappa \/ n = g' \/ n$ when $alpha = 1$ and $kappa \/ n = 1 + g' \/ n$ when $alpha = 0$. The hypothesis $abs(g') \/ n < 1/2$ is equivalent to $-1/2 < g' \/ n < 1/2$, which gives $abs(kappa \/ n) < 1/2$ for $alpha = 1$ and $kappa \/ n = 1 + g' \/ n > 1 - 1/2 = 1/2$ for $alpha = 0$.
  For (b), when $alpha = 1$ and $g' \/ n <= -1/2$, we have $kappa \/ n = g' \/ n <= -1/2 < 1/2$ (passing the one-sided gate), whereas $abs(kappa \/ n) = -g' \/ n >= 1/2$ (failing the two-sided gate).
]

Part (b) is not a corner case. Consider a genuine small-rank ($n = 6$) centered funnel with a standard half-normal prior $sigma ~ cal(N)^+(0, 1)$ on $sigma = e^t$, where wide data spread pushes typical posterior draws to $sigma approx 2.7$ ($t approx 1.0$). Including the log-Jacobian $+t$ of $sigma = e^t$, the driver prior term is $g(t) = t - 1/2 e^(2 t)$, so $g'(t) = 1 - e^(2 t) approx -6.4$ and $kappa / n = (g'(t)) / 6 approx -1.06 < -1/2$. A two-sided gate $abs(kappa / n) < 1/2$ rejects this valid funnel; the one-sided gate $kappa / n < 1/2$ admits it.

A non-separable likelihood coupling can still push $kappa / n$ below $1/2$ when projected onto $C x_"proj" = d$. If non-block data residuals depend on both the driver and the child coordinates (for example, a non-centered intercept coupled to group means), projecting a typical draw $z$ onto $C x_"proj" = d$ can drive $v_"neck"^top nabla g(x_"proj")$ sharply negative. Choosing $v_"neck"$ tangent to the neck ($C v_"neck" = 0$) gives an exact zero-cost algebraic consistency test for separability.

#proposition-counter.update(6)
#proposition(title: "Analytic separability consistency")[
  Suppose $ell = ell_alpha$ has the form @eq:block_model_vec with differentiable $g$, and let $v_"neck" in RR^d$ satisfy both $a^top v_"neck" = 1$ and $C v_"neck" = 0$. For any point $z in RR^d$, define the unprojected analytic neck-mass rate
  $ (kappa_"analytic" (z)) / n := 1 + ( v_"neck"^top nabla ell(z) - exp(-2 a^top z) norm(C z - d)_2^2 ) / n. $ <eq:kappa_analytic>
  Then:
  (a) at every $z in RR^d$, $(kappa_"analytic" (z)) / n = (1 - alpha) + (v_"neck"^top nabla g(z)) / n$;
  (b) for any projected neck point $x_"proj"$ satisfying $C x_"proj" = d$, the discrepancy between the projected rate @eq:kappa_def and the unprojected analytic rate @eq:kappa_analytic satisfies
  $ (kappa_"proj" (x_"proj")) / n - (kappa_"analytic" (z)) / n = (v_"neck"^top (nabla g(x_"proj") - nabla g(z))) / n; $ <eq:sep_discrepancy>
  (c) whenever $g$ is separable along the projection displacement (meaning $v_"neck"^top nabla g(x_"proj") = v_"neck"^top nabla g(z)$, in particular whenever $g(z) = tilde(g)(a^top z) + h(z)$ with $a^top x_"proj" = a^top z$ and $v_"neck"^top nabla h equiv 0$), the discrepancy @eq:sep_discrepancy vanishes *identically*, regardless of $alpha$ or the magnitude of $g' / n$.
]

#proof[
  Differentiating @eq:block_model_vec at an arbitrary $z in RR^d$ gives
  $ nabla ell_alpha (z) = -alpha n a + exp(-2 a^top z) norm(C z - d)_2^2 a - exp(-2 a^top z) C^top (C z - d) + nabla g(z). $
  Taking the inner product with $v_"neck"$ and using $a^top v_"neck" = 1$ and $(C^top (C z - d))^top v_"neck" = (C z - d)^top (C v_"neck") = 0$ yields
  $ v_"neck"^top nabla ell_alpha (z) = -alpha n + exp(-2 a^top z) norm(C z - d)_2^2 + v_"neck"^top nabla g(z). $
  Subtracting $exp(-2 a^top z) norm(C z - d)_2^2$, dividing by $n$, and adding $1$ proves (a). Subtracting (a) from Theorem 5(b) at $x_"proj"$ gives (b), and (c) follows immediately when $v_"neck"^top nabla g(x_"proj") = v_"neck"^top nabla g(z)$.
]

Proposition 7 provides a zero-cost *consistency check* when warmup anchor gradients $nabla ell(z)$ are already stored. It complements the remainder-slope condition $abs(g'(t)) \/ n < 1/2$ of Theorem 6 and does not give an unconditional guarantee for arbitrary smooth remainders $g$. First, it flags non-separable likelihood couplings whose projection onto $C x = d$ creates artificial negative gradients in $g$. Second, if numerical ill-conditioning degrades the projection $C x_"proj" = d$ so that the quadratic energy fails to vanish at $x_"proj"$, the two estimators diverge and the gate fails closed. A separable likelihood block whose remainder $g$ itself violates $abs(g'(t)) \/ n < 1/2$ with $g'(t) \/ n < -1/2$ has zero separability discrepancy (Section 7.5).

= The NeckPencil Algorithm and Complexity Analysis

Algorithm 1 combines the spectral discovery of Section 4 with the neck-mass and separability gates of Section 5 into a self-contained warmup preprocessor. It takes early warmup draws (with stored gradients when available) and the unsplit oracle $(ell, nabla ell)$, then returns either a verified frozen transport $T$ or an abstention that leaves the target untouched.

#algorithm(title: "Black-Box Spectral Neck-Pencil Discovery, Verification, and Transport")[
  *Input:* Unsplit oracle $(ell, nabla ell)$ on $RR^d$ (with optional HVP oracle), warmup draws ${z^((i))}_(i=1)^N$ and stored gradients ${g^((i))}_(i=1)^N$, configuration thresholds (Appendix B).
  *Output:* Frozen $C^2$ diffeomorphism $T : RR^d -> RR^d$ (and initial diagonal inverse mass), or *abstain*.

  + *Stage 0 (Anchor pairs and covariance directions).* Select up to 8 well-separated warmup anchors spanning the chain history, form cross-chain differences $v = z_b - z_a$, and add two affine-covariant empirical-covariance draws $v ~ cal(N)(0, hat(Sigma)_z)$ computed in $O(N d)$ without forming $hat(Sigma)_z$.
  + *Stage 1 (Deflated exponential-growth pre-screen).* While fewer than $R_"max"$ rays have been evaluated and fewer than $K_"max"$ drivers found: project each candidate direction $v$ into $ker(A_"found")$ under $hat(Sigma)_z$:
    $ v_perp = v - hat(Sigma)_z A_"found"^top (A_"found" hat(Sigma)_z A_"found"^top)^(-1) (A_"found" v). $
    Probe $z_a plus.minus s v_perp$ over geometric steps $s in {1, 2, 4, 8, 12, 16, 24, 32}$ (bisecting on overflow or gradient cap $norm(g)_2 > 10^(11)$) and compute the super-linear growth ratio $norm(g(z_a + s v_perp) - g(z_a))_2 / (s norm(g(z_a + v_perp) - g(z_a))_2)$. If no ray exceeds $tau_"grow" = 20$, stop; if no drivers were found, *abstain* with zero Hessians computed.
  + *Stage 2 (Two-point Hessian pencil and driver extraction).* On the top sweet-spot ray $(x_1, x_2 = x_1 + delta v_perp)$, form $H_1 = nabla^2 ell(x_1)$ and $H_2 = nabla^2 ell(x_2)$ via exact HVPs or central differences. When $d >= 16$, first attempt an *SPD Cholesky-congruence fast path*: factor $-H_1 = L L^top$ (symmetrized lower triangle), check conditioning $min_i L_(i i) > 10^(-6) max_i L_(i i)$, solve $L X = -H_2$ and $L Y = X^top$, and form the symmetric congruence $S = 1/2 (Y + Y^top) = L^(-1) (-H_2) L^(-top)$. Compute its symmetric eigendecomposition $S u = r u$, cluster real positive log-eigenvalues within the adaptive tolerance $max(0.002, 0.01 |ln lambda_1|)$ with $|ln r| >= 0.02$ and multiplicity $>= m_"min"$ (default $3$), and back-transform $v = L^(-top) u$ only for qualifying clusters. When $d < 16$ or $-H_1$ is indefinite or ill-conditioned, fall back to partial-pivoting LU of $H_1$ and general nonsymmetric eigendecomposition of $H_1^(-1) H_2$, keeping real positive eigenvalues ($|"Im"(lambda)| <= 10^(-3) |lambda|$). For each cluster, orthonormalize its eigenspace $Q_B$ and draw two random unit vectors $e_1, e_2 in span(Q_B)$ scaled by $(-e^top H_1 e)^(-1/2)$. Evaluate @eq:second_diff, verify child-space orthogonality ($norm(Q_B^top T)_2 \/ norm(T)_2 <= 0.08$), and rescale via @eq:driver_recovery requiring $s > 0$ and leakage ratio in $[0.05, 200]$. Admit $a_k$ if both probes agree in angle ($cos >= 0.99$) and norm (relative error $<= 0.08$), merge duplicate candidates when $|cos(a_i, a_j)| > 0.97$, and require Gram--Schmidt linear-independence residual $>= 0.1 norm(a_k)_2$. Repeat Stages 1--2 until a deflated round finds no new independent driver.
  + *Stage 3 (Reference metric and isolated deep-neck blocks).* Compute $M_b = 1/2 (|H(z_0)| + |H(z_1)|)$ at two typical warmup anchors with eigenvalue floor $10^(-2)$, factor $M_b^(-1) = R R^top$, and form isolated dual directions $v_k$ via @eq:isolated_dual. For each driver $k$, step along $z_0 + s v_k$ ($s in {-3, -5, dots, -13}$) until $P_k$ in @eq:pk_extract converges within $5 times 10^(-3)$, retaining the last valid finite depth if the sweep stops early. Detect rank $n_k$ from the spectral gap ($>= 15$) of $R^top P_k R$, and recover $(C_k, d_k)$ via @eq:ck_dk_recovery.
  + *Stage 4 (Verification, neck-mass gate, and separability check).* For each candidate block $k$:
    - *Unseen depth and cross-anchor parity:* Compare observed directional curvature against predicted $exp(-2 a_k^top z) norm(C_k "dir")_2^2$ at an unseen depth $s_"neck" plus.minus 0.5$ and at the second anchor $z_1$ matched to equal neck depth (requiring ratio in $[0.75, 1.35]$ on random child directions and $[0.70, 1.45]$ on the weakest row of $C_k$). Require typical-set prior curvature fraction $(w_(0, M_b) / n_k) norm(C_k R)_F^2 in [0.01, 1.35]$.
    - *Neck-mass and separability gate:* Build the minimum-$M_b$-norm projector onto ${C_k x = d_k, A_s x = A_s z}$ and neck-tangent vector $v_"neck"$ ($C_k v_"neck" = 0$, $A_s v_"neck" = e_k$). If the multi-driver projector fails conditioning checks, retry with the single-driver projector ($C_k x = d_k$, $a_k^top x = a_k^top z$). Fail closed if scale-aware residual checks still fail or fewer than half of the anchors evaluate finitely. Compute median $kappa / n$ via @eq:kappa_def and median $Delta_"sep" = abs(kappa_"proj" - kappa_"analytic") / n$ via @eq:sep_discrepancy, admitting block $k$ only if $kappa / n < 1/2$ and $Delta_"sep" < tau_"sep"$ (default $4.0$).
  + *Stage 5 (Unimodular complement shear and block-orthogonal alignment).* Center each admitted driver at its warmup median $ell_(0,k)$ and verify full row rank of $Q$ (singular-value ratio $> 10^(-5)$). When $r = d - n_Q > 0$, estimate $S$ by mode-wise positive-part James--Stein score regression on stored warmup $(z, g)$ pairs (zero extra oracle calls), accepting $S$ when it does not raise driver-score variance beyond $0.1\%$. Form $F = [Q; K_0]$ and rotate each child block $C_k <- Q_k^top C_k$ and complement block $K_0 <- Q_b^top K_0$ to diagonalize $M_b$ (with optional zero-cost refinement on transported warmup histories via empirical Fisher gradients).
  + *Stage 6 (Numerical self-audit and freeze).* Verify floating-point round-trip invertibility ($<= 10^(-7)$) and directional finite-difference pullback VJP parity ($<= 10^(-5)$) across typical, junction ($plus.minus 3/4 B$), and saturated ($plus.minus 1.3 B$) points. Check that transformed child RMS lies in $[0.05, 20]$, and when $K >= 2$ verify joint multi-driver curvature independence (ratio in $[0.70, 1.45]$) at $z_"all" = z_0 + sum_k s_k v_k$. If all checks pass, freeze and return $T$; otherwise *abstain*.
]

== Complexity and oracle-cost analysis

@tab:complexity breaks down oracle evaluations and dense linear-algebra cost across the stages of Algorithm 1, comparing an exact forward-over-reverse HVP oracle @pearlmutter1994fast against a gradient-only central-difference oracle.

#figure(
  tab(table(
    columns: (1.5fr, 1.3fr, 1.3fr, 1.0fr),
    align: (left, left, left, left),
    table.hline(),
    table.header(
      [*Stage*],
      [*Gradient-Only (Black-Box)*],
      [*Optional Exact-HVP (Asympt.)*],
      [*Linear Algebra*],
    ),
    table.hline(stroke: 0.5pt),
    [Stage 0--1 (Pre-screen)],
    [$96$ grad calls per non-funnel pre-screen ($6 times 2 times 8$)],
    [$96$ grad calls per non-funnel pre-screen ($6 times 2 times 8$)],
    [$O(N d)$],
    [Stage 2 (Pencil per ray)],
    [$4 d + 1 + 4 c$ grad calls],
    [$2 d$ HVPs + $1 + 4 c$ grads],
    [$O(d^3)$],
    [Stage 3 (Ref. + $K$ blocks)],
    [typical $(4 + 4 K) d + 6 K$ grad calls],
    [typical $(2 + 2 K) d$ HVPs + $6 K$ grads],
    [$O(K d^3)$],
    [Stage 4 (Gates + $kappa/n$)],
    [$approx 16 K$ grad calls],
    [$approx 16 K$ grad calls],
    [$O(K n_k^3 + sum_k (n_k + K) d^2)$],
    [Stage 5 (Shear + gauge)],
    [$0$ calls (cached warmup)],
    [$0$ calls (cached warmup)],
    [$O(T d^2 + d^3)$],
    [Stage 6 (Self-audit)],
    [$2 K$ ($K >= 2$) + $1$--$3$ depth probes],
    [$2 K$ ($K >= 2$) + $1$--$3$ depth probes],
    [$O(N d^2)$],
    [*Production (per leapfrog step)*],
    [*$0$ extra oracle calls*],
    [*$0$ extra oracle calls*],
    [*$O(d^2)$ matvec*],
    table.hline(),
  )),
  caption: [Oracle evaluation and dense linear-algebra cost by stage for dimension $d$, $K$ recovered drivers, $c$ fully probed eigenvalue clusters per ray, and $N$ warmup draws ($T <= 512$ subsampled for shear regression). The finite-difference gradient-only column is the black-box path used in our evaluation; the exact-HVP column gives the optional asymptotic cost when forward-over-reverse AD HVPs are exposed. Non-funnel targets exit after Stage 1 at $O(1)$ gradient cost with zero Hessians. Production sampling incurs zero extra oracle calls per leapfrog step.],
) <tab:complexity>

Four practical consequences and scaling mechanisms follow from @tab:complexity:
+ *Fast rejection on non-funnels.* Under default settings, linear, Gaussian, and bounded-curvature targets fail Stage 1 after 96 scalar gradient evaluations (6 directions $times$ 2 signs $times$ 8 depths) and never compute a single Hessian.
+ *Amortized one-time discovery vs. recurring per-step cost.* For $K$ drivers, total warmup discovery costs roughly $(4 R + 4 + 4 K) d$ gradient evaluations with finite differences (half as many HVPs with exact AD) plus $O((R + K) d^3)$ dense linear algebra, paid *once*. Total runtime over $N_"step"$ leapfrog steps is $T_"discover" + N_"step" (c_"oracle" + c_"matvec")$. By contrast, RMHMC and SoftAbs @girolami2011rmhmc @betancourt2013general pay $O(d^3)$ eigendecompositions and implicit solves on *every* leapfrog step.
+ *SPD Cholesky-congruence fast path and blocked BLAS-3 joint diagonalization.* Inside the dense regime, two algebraic accelerations keep $O(d^3)$ warmup times small. First, whenever $-H_1$ is well-conditioned symmetric positive definite ($d >= 16$, $min_i L_(i i) > 10^(-6) max_i L_(i i)$), Stage 2 reduces $H_1^(-1) H_2 v = r v$ via Cholesky congruence to the exact symmetric eigenproblem $(L^(-1) (-H_2) L^(-top)) u = r u$. Back-transforming $v = L^(-top) u$ only on qualifying clusters runs $5$--$10 times$ faster than general nonsymmetric eigendecomposition, with partial-pivoting LU as fallback when $-H_1$ is indefinite. Second, NeckPencil operates alongside complementary local-scale child-funnel discovery, which jointly diagonalizes $24$ warmup Hessians of size $p times p$ to isolate per-child scale laws. For $p >= 32$, replacing scalar Jacobi sweeps with an exact in-place parallel Brent--Luk block-tournament BLAS-3 Cardoso--Souloumiac schedule (block size $B_"blk" = 16$, L2-resident Structure-of-Arrays Givens updates, upper-block symmetry at $4 p^3$ flops per sweep, bit-deterministic across thread counts) removes dense warmup bottlenecks in moderate dimensions ($d approx 100$--$300$).
+ *Explicit high-dimension dense transport guard ($d <= 512$).* Dense $d times d$ Hessians, $O(d^3)$ factorizations, and $O(d^2)$-per-step matvecs are fast for $d <= 512$ (tens to hundreds of milliseconds in compiled code for $d approx 50$--$250$), but prohibitive for $d >> 10^3$. We therefore enforce an explicit dimension guard $d <= 512$ across all $O(d^3)$ dense funnel-discovery transports (NeckPencil, local-scale child-funnel discovery, and subspace funnel flattening). Targets with $d > 512$ skip dense transport discovery immediately with zero Hessian or target evaluations and fall through to diagonal or low-rank preconditioning. In very high dimensions, randomized subspace iteration or Krylov generalized eigensolvers could query $H_1^(-1) H_2$ matrix-free (as in @martin2012stochastic @cui2014likelihood); we enforce the $d <= 512$ dense boundary explicitly and leave matrix-free discovery to future work.

#remark(title: "Formal verification correspondence and self-contained proofs")[
  Every theorem and proposition in this manuscript is proved completely in text and stands on its own. In addition, 37 core lemmas are machine-checked in Lean 4 under standard mathematical axioms alone (zero `sorry` admissions, zero custom axioms). The exact boundary between mechanized lemmas and analytic manuscript proofs is as follows:
  - *Mechanized in Lean 4 (37 theorems):*
    isolated-block pencil algebra (Theorem 1 affine similarity and $(m - 1)$ eigenspace multiplicity; Theorem 2 leakage-canceling rescaling under $T = c a$);
    unimodular complement shear (Theorem 3(a));
    core-map Lebesgue integration for $Psi$, full-map bijectivity of $T$, strict saturation bound $|phi_B (t)| < B$, first derivatives of $phi_B$ on the open linear core $|t| < 3/4 B$ and positive wing $t > 3/4 B$, and block-orthogonal gauge invariance (Theorem 3(d));
    fiber-marginal integration and mass retention iff $alpha = 1$ (Theorem 4);
    universal vanishing on the neck $C x_0 = d$, exact rate $kappa \/ n = (1 - alpha) + g' \/ n$, midpoint separation under $abs(g') \/ n < 1/2$ (Theorem 6(a)), and exact contravariant linear invariance under $z = A u$ for a supplied direction $v' = A^(-1) v$.
  - *Analytic manuscript proofs:*
    the full affine-composed Lebesgue pullback integral @eq:pullback_lintegral and reverse-mode pullback gradients (Appendix A.1--A.2);
    junction matching at $plus.minus 3/4 B$, negative-wing derivatives, and global $C^2$ regularity of $phi_B$ (Appendix A.1);
    the translated affine case $z = A u + b_0$ (Theorem 5(c));
    the strong-negative-slope one-sided preservation corollary (Theorem 6(b));
    the analytic separability consistency check (Proposition 7);
    and the background-curvature residual analysis (Appendix A.3).
]

= Limitations, Perturbation Theory, and Failure Boundaries

Exact algebraic theorems for @eq:target_family do not cover every posterior encountered in applied statistics. Because NeckPencil runs as an automatic black-box preprocessor, its failure mode when assumptions break matters as much as its exactness when assumptions hold. We analyze five concrete boundaries.

== Non-Gaussian fibers and heavy-tailed scale priors

The target family @eq:target_family assumes quadratic child fibers $-1/2 exp(-2 a_k^top z) norm(C_k z - d_k)_2^2$, while leaving the driver hyperprior $g(t)$ general. Those two forms of non-Gaussianity behave differently:
- *Heavy-tailed scale priors in $g(t)$ (half-Cauchy, half-Student-$t$, regularized horseshoe scales):* Because the hyperprior enters solely through $g(t)$ and not the child quadratic form, Theorems 1--5 hold intact. The $C^2$ flat-top saturation $phi_B (t)$ bounds scale distortion even far into Cauchy tails, and the one-sided gate $kappa / n < 1/2$ admits steep negative tail slopes $(g'(t)) / n <= -1/2$.
- *Non-quadratic child fibers (Student-$t$ children, Laplace priors, non-Gaussian GLM likelihood fibers):* When the child density is non-Gaussian, its Hessian depends nonlinearly on $C_k z - d_k$. This dependence tends to split the repeated eigenvalue cluster $r_k$ in Stage 2, violate the cross-anchor constant-$P_k$ check in Stage 4, and produce nonzero separability residuals in Proposition 7. Because these finite probes fail closed, NeckPencil typically abstains and leaves the target untouched instead of installing a distorted map. Finite-point checks test local quadratic consistency; they do not prove global Gaussianity of every fiber.

== Probe-pair choice, background curvature, indefinite Hessians, and eigenvalue collisions

For a two-point Hessian pencil formed from $H(x_1)$ and $H(x_2)$, the choice of probe pair $(x_1, x_2)$ matters in three ways:
+ *Measure-zero degeneracy and driver collisions.* Exact degeneracy ($a_k^top Delta z = 0$) or exact multi-driver eigenvalue collision ($r_1 = r_2$, i.e. $(a_1 - a_2)^top Delta z = 0$) lies on a finite union of proper hyperplanes in $RR^d$, which has Lebesgue measure zero under continuous warmup-pair or covariance-sampled directions $v$. Even near-collisions along one ray are resolved by Stage 1--2 covariance deflation: once one driver is extracted, later rays are projected into $ker(A_"found")$ to separate the remaining drivers.
+ *Background curvature perturbation $F(z)$.* When $nabla^2 F(z) != 0$, write $H(x_i) = -M(x_i) + E_i$ with $E_i = nabla^2 F(x_i)$. Appendix A.3 shows that the normalized generalized residual on the child hyperplane $W$ scales as $O(norm(E_i) exp(2 a_k^top x_1))$. Stepping into the Stage-1 growth sweet spot (gradient growth ratio $200$--$10^6$ while keeping $norm(g)_2 <= 10^(11)$) makes $exp(-2 a_k^top x_1) >> norm(nabla^2 F)$. That typically pushes cluster splitting well below the adaptive $max(0.002, 0.01 |ln lambda_1|)$ tolerance without floating-point cancellation, subject to the conditioning and spectral-separation caveats in Appendix A.3. At small child rank ($m_k <= 3$), $m_k - 1 <= 2$ falls below the default cluster size $m_"min" = 3$, trading low-rank recall for near-zero false-positive spectral collisions.
+ *Indefinite Hessians.* Hierarchical funnels are non-log-concave, so $H(x_1)$ is often indefinite. When $-H(x_1)$ is well-conditioned SPD ($d >= 16$, $min_i L_(i i) > 10^(-6) max_i L_(i i)$), Stage 2 solves the exact symmetric Cholesky-congruence eigenproblem $L^(-1) (-H_2) L^(-top)$. When $-H(x_1)$ is indefinite or ill-conditioned, Stage 2 falls back to partial-pivoting LU and general nonsymmetric eigendecomposition (keeping real positive eigenvalues). The symmetric positive-definite auxiliary metric $M_b = 1/2 (|H(z_0)| + |H(z_1)|)$ uses spectral absolute values with a $10^(-2)$ floor.

== High-dimensional scaling

As quantified in @tab:complexity, dense Hessian construction ($O(d)$ HVPs or $O(d)$ central differences) and $O(d^3)$ generalized eigendecomposition fit $d <= 512$, where a one-time warmup cost of milliseconds to a few seconds amortizes over thousands of NUTS leapfrog steps. Above the explicit $d <= 512$ dense transport guard, Algorithm 1 and its companion dense funnel transports abstain immediately with zero Hessian evaluations, preventing $O(d^3)$ warmup slowdowns on multi-thousand-dimensional targets (as shown on a $d = 3,845$ spatial BYM2 posterior in Section 8). Pushing black-box spectral discovery past $d = 512$ requires matrix-free Krylov or randomized subspace generalized eigensolvers @martin2012stochastic @cui2014likelihood, which remains open future work.

== Overlapping, nested, and crossed multi-driver blocks

Theorem 3 assumes full row rank of the stacked constraint matrix $Q$ formed from the rows of $C_1, dots, C_K$ and $a_1, dots, a_K$. That condition holds for independent multi-driver blocks and for crossed random-effects models once shared observation-noise likelihood blocks are rejected by the $kappa / n < 1/2$ gate, leaving only disjoint hierarchical prior blocks. Two richer structures lie outside a single pass of Algorithm 1:
- *Deeply nested hierarchies* (such as three-level $tau_1 -> tau_2 -> theta$, where $log tau_2$ is both a child of $tau_1$ and a driver of $theta$): the global map remains a lower-triangular composition with a closed-form (non-unit) Jacobian if applied recursively one level per pass, peeling outer drivers before inner ones.
- *Shared-child or correlated multi-driver precisions* (such as LKJ-correlated scale-coupled precision matrices where two scale parameters couple onto the same child coordinates): these violate single-exponential block independence and are caught by the cross-anchor constant-$P_k$ check (Stage 4) and the joint multi-driver curvature independence check (Stage 6).

== Sharp failure boundaries of the neck-mass gate

Theorem 6 establishes $abs(g'(t)) \/ n < 1/2$ as a sharp sufficient condition for exact separation at $kappa \/ n = 1/2$. Its asymmetry favors safety on priors while exposing one falsifiable failure mode on likelihoods:
- *Priors with strong shrinkage ($g'(t) \/ n <= -1/2$):* Always admitted by the one-sided gate $kappa \/ n < 1/2$.
- *Priors with strong positive driver slope ($g'(t) \/ n >= +1/2$):* Can exceed $1/2$ and be conservatively abstained (safe failure: the target stays untransformed).
- *Likelihood blocks ($alpha = 0$) with extreme negative remainder slope ($g'(t) \/ n < -1/2$):* A likelihood block can fool the one-sided gate *only* if the non-block gradient along $v_"neck"$ pushes toward the neck faster than $-1/2$ per child degree of freedom (for instance, a tightly concentrated hyperprior pulling observation noise $sigma_y -> 0$ at very small $n$).
- *Imperfect projections or ill-conditioned $[C_k; A_s]$:* Algorithm 1 checks scale-aware residuals on $C_k v_"neck" = 0$, $A_s v_"neck" = e_k$, and $C_k x_"proj" = d_k$, requires at least half of warmup anchors to evaluate finitely, and checks $Delta_"sep" = abs(kappa_"proj" - kappa_"analytic") \/ n < tau_"sep"$ via Proposition 7, failing closed on any breakdown.

= Empirical Evaluation

We evaluate the integrated *Cascade* sampler across a 32-model, 9-method CPU benchmark suite. Its black-box pipeline combines `NeckPencil` (gated to $64 < d <= 512$) and the $kappa / n$ neck-mass and separability gates with complementary black-box transports (conditional Gaussian transport for $d <= 64$, `SubspaceFunnel`, local-scale child-funnel discovery with parallel block-tournament BLAS-3 joint diagonalization, and `RowMHMC` / linear preconditioning), the SPD Cholesky-congruence fast path, and the $d <= 512$ dense transport guard. Tables 3 and 4 report integrated Cascade sampler performance rather than `NeckPencil` in isolation. Across the 128-run Black-Box sweep, `NeckPencil` itself activated on 10 runs spanning 3 models (including all 4 seeds of `friends_breast_cancer_bnn`).

== Benchmark design and evaluation metrics

*Suite and holdout split.* The benchmark comprises 32 hierarchical, multimodal, neural-network, spatial, and synthetic posteriors spanning $d = 4$ to $d = 3,845$. Nine of the 32 models (2 PosteriorDB holdout models and 7 orthogonal applied models, 36 runs per method) form a strict *holdout/canary split* kept outside method development and tuning. Each model--method pair runs across 4 independent seeds (128 cells per method; 1,152 total runs across 9 methods) with 4 chains of 1,000 warmup and 1,000 sampling draws (4,000 post-warmup draws per cell) on a dedicated 4-thread CPU slice (AMD Ryzen 9 5900X). The 1,800 s per-cell timeout applied to the high-dimensional BYM2 (`v08_posteriordb`) and BNN (`v08_bnn`) splits and all refreshed runs; the five initial baseline plans ran uncapped (`peer_timeout_seconds: 0.0`), allowing all four BlackJAX SMC runs on `friends_mrp_crossed_logistic` to finish in 1,826--2,093 s. For provenance, the descriptive 32-model summary combines drift-quarantined shards with separately refreshed Cascade plans and a separately refreshed 2-model `nutpie` plan.

*Methods and metrics.* We evaluate Cascade in *Black-Box* mode (unsplit log-density and gradient oracle running the integrated black-box transport stack) and *White-Box* mode (graph-assisted reparameterization with the same sampling backend), alongside seven external baselines: NumPyro NUTS, Stanli NUTS, CmdStan diagonal-metric NUTS, `nutpie` (Fisher-divergence preconditioning @seyboldt2026fisher @seyboldt2025nutpie), CmdStan dense-metric NUTS, `walnutpie` (WALNUTS @bourabee2026walnuts), and BlackJAX SMC. For each cell we measure posterior accuracy against verified reference moments at *Standard+* and *Precision* tiers, reliability (*Rel. OK*: runs neither flagged by diagnostics nor silent failures), flagged diagnostic failures, silent failures, median one-time model compilation time (*Compile (s)*), median sampling wall-clock time (*Wall (s)*), and split-reference bias-adjusted effective sample size per second (*Bias-ESS/s*, per-model bias-adjusted ESS divided by median sampling wall-clock time). Both *Wall (s)* and *Bias-ESS/s* include transport discovery and warmup while excluding one-time model compilation (32-model medians: 17.15 s BridgeStan C++ for Cascade, 17.16--17.17 s BridgeStan C++ for `walnutpie`/`nutpie`, 14.67--14.71 s CmdStan C++, 3.19 s NumPyro, 1.79 s BlackJAX SMC, and 0.013 s Stanli; @tab:exp_aggregate reports both columns so the compile-vs-sampling trade-off is explicit).

== Aggregate accuracy, reliability, and holdout generalization

@tab:exp_aggregate reports the aggregate integrated Cascade scoreboard across all 32 models (128 cells/method) and on the 9-model holdout split (36 cells/method). On the full 32-model suite, Black-Box reaches 89.1% Standard+ and 79.7% Precision with 96.1% reliability and *zero* silent failures (median sampling wall time 1.03 s, median 287.8 Bias-ESS/s). It outperforms every external baseline by 19.5 to 62.5 percentage points in Precision (next best: NumPyro at 60.2% Precision and 186.6 Bias-ESS/s; CmdStan diagonal at 59.4% Precision and 88.6 Bias-ESS/s; `nutpie` at 58.6% Precision and 78.7 Bias-ESS/s; lowest: `walnutpie` at 17.2% Precision) while avoiding silent failures altogether. On the 9-model holdout split, Black-Box matches White-Box at 100.0% Standard+, 94.4% Precision, 100.0% reliability, 0 flagged runs, and 0 silent failures (median sampling wall time 0.93 s, 193.2 Bias-ESS/s).

#figure(
  tab({
    set text(size: 7.8pt)
    set table(inset: (x: 3.0pt, y: 3.2pt))
    table(
      columns: (2.05fr, 0.72fr, 0.58fr, 0.56fr, 0.68fr, 0.44fr, 0.56fr, 0.86fr, 0.68fr, 0.88fr),
      align: (left, right, right, right, right, right, right, right, right, right),
      table.hline(),
      table.header(
        [*Method*],
        [*OK*],
        [*Std+*],
        [*Prec.*],
        [*Rel. OK*],
        [*Flag*],
        [*Sil. F.*],
        [*Compile (s)*],
        [*Wall (s)*],
        [*Bias-ESS/s*],
      ),
      table.hline(stroke: 0.5pt),
      table.cell(colspan: 10, align: left)[_All 32 models (128 cells / method)_],
      [White-Box (Cascade graph)], [128/128], [90.6%], [85.9%], [100.0%], [0], [0], [17.15], [0.37], [848.7],
      [*Black-Box (Cascade stack)*], [*128/128*], [*89.1%*], [*79.7%*], [*96.1%*], [*5*], [*0*], [*17.15*], [*1.03*], [*287.8*],
      [NumPyro NUTS], [128/128], [72.7%], [60.2%], [80.5%], [23], [2], [3.19], [0.89], [186.6],
      [CmdStan diag-$e$ NUTS], [127/128], [74.2%], [59.4%], [81.2%], [22], [2], [14.67], [2.66], [88.6],
      [`nutpie` (Fisher precond.)], [128/128], [68.0%], [58.6%], [70.3%], [38], [0], [17.17], [2.37], [78.7],
      [Stanli NUTS], [127/128], [71.9%], [53.1%], [79.7%], [24], [2], [0.013], [0.99], [211.9],
      [CmdStan dense-$e$ NUTS], [123/128], [67.2%], [53.9%], [76.6%], [25], [5], [14.71], [6.05], [57.0],
      [BlackJAX SMC], [116/128], [50.0%], [40.6%], [59.4%], [27], [25], [1.79], [54.86], [3.1],
      [`walnutpie` (WALNUTS)], [128/128], [28.9%], [17.2%], [27.3%], [92], [1], [17.16], [1.25], [3.5],
      table.hline(stroke: 0.4pt),
      table.cell(colspan: 10, align: left)[_9-model holdout / canary split (36 cells / method)_],
      [White-Box (Cascade graph)], [36/36], [100.0%], [94.4%], [100.0%], [0], [0], [22.35], [0.50], [272.3],
      [*Black-Box (Cascade stack)*], [*36/36*], [*100.0%*], [*94.4%*], [*100.0%*], [*0*], [*0*], [*22.35*], [*0.93*], [*193.2*],
      [NumPyro NUTS], [36/36], [97.2%], [94.4%], [97.2%], [1], [0], [3.35], [0.68], [287.2],
      [CmdStan diag-$e$ NUTS], [35/36], [97.2%], [91.7%], [97.2%], [0], [1], [15.41], [1.66], [121.5],
      [CmdStan dense-$e$ NUTS], [35/36], [94.4%], [91.7%], [91.7%], [2], [1], [15.41], [11.84], [8.1],
      [Stanli NUTS], [35/36], [94.4%], [88.9%], [94.4%], [1], [1], [0.013], [0.65], [307.9],
      [`nutpie` (Fisher precond.)], [36/36], [86.1%], [83.3%], [86.1%], [5], [0], [22.35], [1.46], [117.7],
      [BlackJAX SMC], [28/36], [69.4%], [63.9%], [77.8%], [0], [8], [1.82], [101.55], [3.1],
      [`walnutpie` (WALNUTS)], [36/36], [47.2%], [30.6%], [41.7%], [21], [0], [22.35], [1.36], [4.9],
      table.hline(),
    )
  }),
  caption: [Aggregate CPU benchmark results for the integrated Cascade sampler across all 32 models (128 cells/method) and the 9-model holdout/canary split (36 cells/method). `Wall (s)` and `Bias-ESS/s` include transport discovery and warmup but exclude one-time model compilation, which is shown separately in `Compile (s)`. Medians span models with at least one completed seed: `CmdStan dense-e` medians cover 31/32 models (all 4 seeds of `pdb_bym2_offset_only` timed out) and 9/9 holdout models, while `BlackJAX SMC` medians cover 29/32 models and 7/9 holdout models (failing on all seeds of `pdb_bym2_offset_only`, `pdb_lotka_volterra`, and `pdb_gdsem_heteroscedastic`). Black-Box uses only the unsplit log-density and gradient oracle; `Rel. OK` excludes both flagged runs and silent failures.],
) <tab:exp_aggregate>

== Per-model mechanism attribution and high-dimensional scaling

@tab:exp_models isolates eight representative targets from the 32-model suite, reporting *median* per-seed divergences and *median* per-seed max $hat(R)$ across 4 seeds and attributing each Black-Box run to the exact transport logged in the benchmark shards:
+ *Low-dimensional and GP scale funnels (`exact_funnel_10d`, `pdb_eight_schools_centered`, `friends_gp_lengthscale_funnel`).* Because the integrated engine gates `NeckPencil` to $64 < d <= 512$, the $d <= 64$ targets `exact_funnel_10d` and `pdb_eight_schools_centered` bypass `NeckPencil` and use Cascade's conditional Gaussian transport. Both reach 4/4 Precision with 0 divergences across all seeds and median max $hat(R) <= 1.0014$ (worst per-seed max $hat(R)$ is `1.0017` on `exact_funnel_10d` and `1.0027` on `pdb_eight_schools_centered`), delivering 11,067.3 and 29,285.0 Bias-ESS/s in 0.060 s and 0.053 s. Every external HMC/NUTS baseline scores 0/4 Precision on `exact_funnel_10d` (with divergences across all divergence-reporting baselines; `walnutpie` does not report divergence counts) and at most 1/4 Precision on centered Eight Schools. On `friends_gp_lengthscale_funnel`, Cascade activates `SubspaceFunnel`, reaching 4/4 Standard+ with median 0.0 divergences in 0.859 s (600.2 Bias-ESS/s), $6.2$--$7.8 times$ faster than NumPyro, `nutpie`, and CmdStan diagonal.
+ *Multi-driver Bayesian neural networks (`friends_breast_cancer_bnn`).* Black-Box activates `NeckPencil` on all 4 seeds (4 of the 10 `NeckPencil` activations across 3 models in the 128-run sweep). It reaches 4/4 Precision, median 0.0 divergences (1 divergence on seed 0), 0 flagged seeds, and median max $hat(R) = 1.0250$ in 124.73 s. CmdStan diagonal (`171.11 s`, 2/4 Precision, 4 flagged), `nutpie` (`157.21 s`, 2/4 Precision, 4 flagged), NumPyro (4 flagged), and CmdStan dense (`373.66 s`, 2 flagged) all trigger mixing flags.
+ *Non-centered holdout control (`pdb_radon_variable_intercept_slope_noncentered`).* On this holdout non-centered multilevel model, the Black-Box Cascade stack preserves the well-conditioned non-centered geometry without adding artificial funnel distortion, yielding 4/4 Standard+, 3/4 Precision, median 0.0 divergences, and median max $hat(R) = 1.0082$ in 1.975 s (0 flagged).
+ *Blocked BLAS-3 joint diagonalization scaling (`pdb_gdsem_heteroscedastic`, $d = 220$).* On this 220-dimensional heteroscedastic holdout model, parallel Brent--Luk block-tournament BLAS-3 joint diagonalization (`BLOCK_SIZE = 16`, $p >= 32$), together with accompanying warmup linear-algebra improvements, lowers Ryzen 9 5900X median wall time from pre-optimization medians of 2.67 s (White-Box) and 2.63 s (Black-Box) to 0.775 s (White-Box) and 0.857 s (Black-Box). Both modes reach 4/4 Precision, median 0.0 divergences, and 154.0--193.2 Bias-ESS/s (vs. 11.84 s for CmdStan dense).
+ *High-dimension dense transport guard (`pdb_bym2_offset_only`, $d = 3,845$).* Because $d = 3,845 > 512$, the dense transport guard skips $O(d^3)$ Hessian-pencil and funnel discovery immediately with zero dense-transport Hessian evaluations. BYM2 wall time drops from 405 s to 6.943 s (White-Box, 51.0 Bias-ESS/s) and from 358 s to 10.960 s (Black-Box, 48.0 Bias-ESS/s), with 4/4 Precision and 0 divergences. CmdStan dense and BlackJAX SMC fail on all 4 seeds.
+ *Ill-conditioned Gaussian control (`ill_cond_gaussian_100d`).* On this 100-dimensional ill-conditioned Gaussian control, `NeckPencil` abstains and Cascade selects `RowMHMC` with exact Hessian Cholesky whitening. It finishes in 0.069 s with 4/4 Precision and 15,613.4 Bias-ESS/s (vs. 9.08 s for `nutpie` and 25.88 s for CmdStan diagonal).

#figure(
  tab(table(
    columns: (1.55fr, 1.05fr, 0.68fr, 0.62fr, 0.62fr, 0.72fr, 0.88fr),
    align: (left, left, right, right, right, right, right),
    table.hline(),
    table.header(
      [*Target Model*],
      [*Method*],
      [*Wall (s)*],
      [*Prec.*],
      [*Med. Divs*],
      [*Med. Max $hat(R)$*],
      [*Bias-ESS/s*],
    ),
    table.hline(stroke: 0.5pt),
    [`exact_funnel_10d`], [Black-Box / White-Box], [0.060 / 0.021], [4/4 / 4/4], [0.0 / 0.0], [1.0014 / 1.0010], [11,067.3 / 49,972.0],
    [_(10D Neal funnel)_], [CmdStan diag / NumPyro], [0.141 / 0.077], [0/4 / 0/4], [2.5 / 5.5], [1.0656 / 1.0674], [291.5 / 696.7],
    [`pdb_eight_schools_centered`], [Black-Box / White-Box], [0.053 / 0.035], [4/4 / 4/4], [0.0 / 0.0], [1.0013 / 1.0018], [29,285.0 / 22,083.2],
    [_(centered hierarchy)_], [CmdStan diag / `nutpie`], [0.063 / 0.074], [1/4 / 0/4], [96.0 / 55.0], [1.0214 / 1.1090], [595.2 / 384.8],
    [`friends_gp_lengthscale_funnel`], [Black-Box / White-Box], [0.859 / 0.109], [0/4#super[\*] / 4/4], [0.0 / 0.0], [1.0113 / 1.0029], [600.2 / 10,567.9],
    [_(GP lengthscale funnel)_], [CmdStan diag / `nutpie`], [6.726 / 5.454], [0/4 / 4/4], [0.5 / 1.0], [1.0034 / 1.0023], [94.7 / 195.3],
    [`friends_breast_cancer_bnn`], [Black-Box / White-Box], [124.73 / 7.06], [4/4 / 4/4], [0.0#super[$dagger$] / 0.0], [1.0250 / 1.0160], [0.4 / 5.0],
    [_(multi-driver BNN; NeckPencil)_], [CmdStan diag / `nutpie`], [171.11 / 157.21], [2/4 / 2/4], [0.0 / 0.0], [1.0846 / 1.0727], [0.2 / 0.2],
    [`pdb_radon_..._noncentered`], [Black-Box / White-Box], [1.975 / 0.458], [3/4 / 3/4], [0.0 / 0.0], [1.0082 / 1.0109], [59.3 / 223.5],
    [_(holdout non-centered)_], [CmdStan diag / `nutpie`], [2.383 / 1.591], [4/4 / 4/4], [0.0 / 0.0], [1.0073 / 1.0048], [54.1 / 117.7],
    [`pdb_gdsem_heteroscedastic`], [Black-Box / White-Box], [0.857 / 0.775], [4/4 / 4/4], [0.0 / 0.0], [1.0050 / 1.0060], [193.2 / 154.0],
    [_(holdout, $d = 220$)_], [CmdStan dense / `nutpie`], [11.838 / 0.527], [4/4 / 4/4], [0.0 / 0.0], [1.0034 / 1.0081], [8.1 / 166.9],
    [`pdb_bym2_offset_only`], [Black-Box / White-Box], [10.960 / 6.943], [4/4 / 4/4], [0.0 / 0.0], [1.0063 / 1.0103], [48.0 / 51.0],
    [_(spatial BYM2, $d = 3,845$)_], [CmdStan diag / `nutpie`], [20.492 / 23.942], [4/4 / 3/4], [0.0 / 0.0], [1.0052 / 1.0105], [9.3 / 0.2],
    [`ill_cond_gaussian_100d`], [Black-Box / White-Box], [0.069 / 0.065], [4/4 / 3/4], [0.0 / 0.0], [1.0021 / 1.0016], [15,613.4 / 14,825.1],
    [_(100D control; RowMHMC)_], [CmdStan diag / `nutpie`], [25.877 / 9.082], [0/4 / 4/4], [0.0 / 0.0], [1.0024 / 1.0024], [34.8 / 120.8],
    table.hline(),
  )),
  caption: [Representative per-model results for the integrated Cascade sampler (4 seeds/model, 4 chains $times$ 1,000 draws), reporting *median* per-seed wall time, *median* per-seed divergences, and *median* per-seed max $hat(R)$. #super[\*]On `friends_gp_lengthscale_funnel`, Black-Box (`SubspaceFunnel`) achieves 4/4 Standard+ (0 flagged, 0 divergences) while White-Box achieves 4/4 Precision. #super[$dagger$]On `friends_breast_cancer_bnn`, Black-Box (`NeckPencil`, 4/4 seeds) had median 0 divergences with 1 divergence on seed 0. Worst per-seed max $hat(R)$ is `1.0017` on `exact_funnel_10d` and `1.0027` on `pdb_eight_schools_centered`. On `pdb_bym2_offset_only` ($d = 3,845$), CmdStan dense and BlackJAX SMC fail on 4/4 seeds.],
) <tab:exp_models>

*Scope of standalone ablations.* The 32-model suite above evaluates `NeckPencil` inside our full black-box transport stack. Isolated drop-in wrapper ablations across unmodified external samplers are a natural companion study for measuring standalone transport sensitivity outside the integrated backend, covering adversarial likelihood traps (ungated vs. two-sided $abs(kappa / n) < 1/2$ vs. one-sided $kappa / n < 1/2$ plus separability), child rank $m in {2, 3, 4, 8, 16}$, near-colliding driver eigenvalues $r_1 / r_2 -> 1$, and Student-$t$ fibers.

= Discussion and Conclusion

Black-box funnel reparameterization usually relies on fitting a neural or polynomial flow from noisy score evaluations, paying heavy optimization cost while risking under-coverage in narrow necks. For rotated multi-driver scale funnels, an algebraic construction avoids that optimization loop. On isolated scale-coupled quadratic blocks, the two-point Hessian pencil $H(x_1)^(-1) H(x_2)$ extracts every child subspace exactly and invariantly under arbitrary invertible affine maps. Eigenspace second differences recover the exact driver covectors under the collinear-probe hypothesis $T = c a$ with positive leakage canceled, and yield approximate recovery in the high-curvature neck regime when nonzero smooth background curvature $F$ is present. Pairing these blocks with a unimodular complement shear and $C^2$ flat-top saturation builds a global diffeomorphism with zero extra oracle calls per leapfrog step during production sampling.

Second-order black-box discovery also carries a structural limit: linear log-normalizers vanish from the Hessian, so local curvature cannot distinguish a true scale prior from a scale-coupled likelihood block. Under the remainder-slope hypothesis $abs(g'(t)) / n < 1/2$, the affine-invariant neck-mass rate $kappa / n$ evaluated on the projected neck resolves this ambiguity before sampling begins. Gating one-sidedly at $kappa / n < 1/2$ and pairing the gate with the analytic separability check of Proposition 7 separates scale priors from likelihood blocks using only the unsplit gradient oracle.

Two concrete directions remain for future work. First, replacing dense $O(d^3)$ pencil solves with matrix-free randomized or Krylov generalized eigensolvers targeting dominant repeated clusters would push black-box spectral discovery past the $d = 512$ dense transport guard. Second, automating recursive multi-pass peeling of nested three-level hierarchies would extend single-pass block discovery to deep hierarchical trees while preserving an exact triangular structure with closed-form Jacobian accounting.

#counter(heading).update(0)
#set heading(numbering: "A.1")

= Complete Proofs and Perturbation Analysis

== Proof of Theorem 3

We prove parts (a)--(d) of Theorem 3 in turn.

*Part (a) (Unimodular complement shear).* For $L_S = mat(I_(n_Q), 0; -S, I_r)$ with $S in RR^(r times n_Q)$, block-triangular determinant expansion gives $det(L_S) = det(I_(n_Q)) det(I_r) = 1$. Block multiplication verifies
$ L_S L_(-S) = mat(I_(n_Q), 0; -S, I_r) mat(I_(n_Q), 0; S, I_r) = mat(I_(n_Q), 0; 0, I_r) = I_d, $
and similarly $L_(-S) L_S = I_d$, so $L_S$ is bijective with inverse $L_(-S)$. Multiplicativity of determinants gives $det(L_S F_0) = det(L_S) det(F_0) = det(F_0)$.

*Part (b) ($C^2$ flat-top saturation).* Let $ell := 3/4 B_"cap"$ and $w := 1/4 B_"cap" > 0$, so $ell + w = B_"cap"$. On $|t| <= ell$, $phi_(B_"cap")(t) = t$ identically by definition, so $|phi_(B_"cap")(t)| <= ell < B_"cap"$. For $t > ell$, $u := (t - ell) / w > 0$, and since $sinh(u) < cosh(u)$ and $-cosh(u) < sinh(u)$ for all $u in RR$, we have $|tanh(u)| < 1$; hence
$ 0 < ell < phi_(B_"cap")(t) = ell + w tanh(u) < ell + w = B_"cap". $
Odd symmetry $phi_(B_"cap")(-t) = -phi_(B_"cap")(t)$ yields $|phi_(B_"cap")(t)| < B_"cap"$ for $t < -ell$ as well.

For smoothness, on $|t| < ell$ we have $phi'_(B_"cap")(t) = 1$ and $phi''_(B_"cap")(t) = 0$. On $t > ell$, differentiating $ell + w tanh((t - ell)/w)$ via $(dif / (dif u)) tanh(u) = 1 - tanh^2(u)$ gives
$ phi'_(B_"cap")(t) = w dot (1 - tanh^2(u)) dot (1 / w) = 1 - tanh^2(u) in (0, 1], $
$ phi''_(B_"cap")(t) = -2 / w tanh(u) (1 - tanh^2(u)). $
As $t -> ell^+$, $u -> 0^+$, so $phi_(B_"cap")(t) -> ell$, $phi'_(B_"cap")(t) -> 1 - 0 = 1$, and $phi''_(B_"cap")(t) -> 0$, matching the left-hand values, first derivative, and second derivative from the core $|t| <= ell$. By odd symmetry, the same matching holds at $t = -ell$. Thus $phi_(B_"cap") in C^2(RR)$.

*Part (c) (Global diffeomorphism and exact Lebesgue pullback).* Define the inverse core map
$ Psi^(-1)(w, t, b) := ( ( exp(-phi_(B_"cap")(t_(g(j)))) w_j )_(j=1)^(n_c), t, b ). $
Because $exp(-phi_(B_"cap")(t_(g(j)))) exp(phi_(B_"cap")(t_(g(j)))) = 1$, we have $Psi^(-1) compose Psi = "id"$ and $Psi compose Psi^(-1) = "id"$ everywhere on $RR^d$. Since $phi_(B_"cap") in C^2(RR)$ and $exp in C^infinity (RR)$, both $Psi$ and $Psi^(-1)$ are $C^2$. Because $F = L_S F_0$ is invertible with $B = F^(-1)$, the affine map $p |-> z_"off" + B p$ is a $C^infinity$ diffeomorphism with inverse $x |-> F(x - z_"off") = F x - d_"off"$. Hence $T(u) = z_"off" + B Psi(u)$ is a global $C^2$ diffeomorphism with inverse $T^(-1)(x) = Psi^(-1)(F x - d_"off")$.

For @eq:pullback_lintegral, let $f : RR^d -> [0, infinity]$ be measurable. First, applying Tonelli's theorem to the product $u = (q, (t, b))$ and the linear scaling $w_j = exp(phi_(B_"cap")(t_(g(j)))) q_j$ on $RR^(n_c)$ for fixed $(t, b)$ (which has Jacobian determinant $product_(j=1)^(n_c) exp(phi_(B_"cap")(t_(g(j)))) = exp(sum_(k=1)^K n_k phi_(B_"cap")(t_k))$), we obtain for every measurable $tilde(f) : RR^d -> [0, infinity]$:
$ integral_(RR^d) tilde(f)(Psi(u)) exp( sum_(k=1)^K n_k phi_(B_"cap")(t_k) ) dif u = integral_(RR^d) tilde(f)(p) dif p. $
Applying this identity to $tilde(f)(p) := f(z_"off" + B p) |det B|$ and invoking the linear change of variables $x = z_"off" + B p$ (with $dif x = |det B| dif p$) yields @eq:pullback_lintegral and @eq:pullback_logp.

*Part (d) (Block-orthogonal gauge invariance).* If $Q_k in Orth(n_k)$ ($Q_k^top Q_k = Q_k Q_k^top = I_(n_k)$), then:
+ $(Q_k^top v)^top (Q_k^top v) = v^top (Q_k Q_k^top) v = v^top v = norm(v)_2^2$;
+ $|det Q_k|^2 = (det Q_k)^2 = det(Q_k^top) det(Q_k) = det(Q_k^top Q_k) = 1$, so $|det Q_k| = 1$;
+ by linearity of matrix multiplication, $Q_k^top (exp(s) q_k) = exp(s) (Q_k^top q_k)$. $square$

== Reverse-mode pullback gradient and its inverse

Let $u = (q_1, dots, q_K, t_1, dots, t_K, b)$ and $x = T(u) = z_"off" + B Psi(u)$, and let $g_x = nabla ell(x)$ be the target gradient returned by the oracle. Forming $g_p := B^top g_x$ via a single matrix-vector product, the chain rule applied to @eq:pullback_logp gives the exact transported gradient $g_u = nabla_u log tilde(p)_u (u)$:
$ g_(u, q_k) = exp(phi_(B_"cap")(t_k)) g_(p, q_k), quad g_(u, t_k) = g_(p, t_k) + phi'_(B_"cap")(t_k) ( g_(u, q_k)^top q_k + n_k ), quad g_(u, b) = g_(p, b), $ <eq:pullback_grad>
for $k = 1, dots, K$. Notice that evaluating @eq:pullback_grad requires only $g_x$ (one oracle call per leapfrog step, identical to the raw target) plus one $O(d^2)$ multiply by $B^top$. Conversely, given $(u, g_u)$ from a transported trajectory, inverting @eq:pullback_grad recovers $g_x = F^top g_p$ with
$ g_(p, q_k) = exp(-phi_(B_"cap")(t_k)) g_(u, q_k), quad g_(p, t_k) = g_(u, t_k) - phi'_(B_"cap")(t_k) ( g_(u, q_k)^top q_k + n_k ), quad g_(p, b) = g_(u, b) $ <eq:inv_pullback_grad>
at zero oracle evaluations, enabling post-stage complement-shear and empirical-Fisher gauge refinement directly from transported warmup histories.

== Restricted-subspace pencil residual under smooth background curvature

Suppose the total Hessian at $x_i$ ($i = 1, 2$) decomposes as $H_i = -M_i + E_i$, where $M_i = M(x_i)$ is the exact scale-coupled block negative Hessian from @eq:group_hess_action satisfying $M_2 e = r M_1 e$ for all $e in W$ ($r = exp(-2 a^top Delta z)$), and $E_i = nabla^2 F(x_i)$ is the smooth background curvature. Note that $M_1$ is generally rank-deficient on $RR^d$ (supported only on the child and driver directions) and cannot be inverted on the full ambient space. We therefore work directly with the generalized-pencil residual on the invariant hyperplane $W$: for any unit vector $e in W$,
$ (H_2 - r H_1) e = (-M_2 + E_2 - r (-M_1 + E_1)) e = (E_2 - r E_1) e, $
using $M_2 e = r M_1 e$. Let $w_1 := exp(-2 a^top x_1)$ be the neck precision scale at $x_1$. On $W$, $M_1 e = w_1 [ P e - 2 ((x_1 - mu)^top P e) a ]$, so whenever $norm(P e)_2$ is bounded below on unit vectors in $W$, we have $norm(M_1 e)_2 = Theta(w_1)$ and hence the relative generalized residual satisfies
$ norm((H_2 - r H_1) e)_2 / norm(H_1 e)_2 = norm((E_2 - r E_1) e)_2 / norm((-M_1 + E_1) e)_2 = O( w_1^(-1) (norm(E_2 e)_2 + r norm(E_1 e)_2) ) $
in the neck regime $w_1 >> norm(E_1)_2$. In the illustrative diagonal case $F(t, s) = -1/2 (t^2 + norm(s)_2^2)$ (where $E_1 = E_2 = -I$), the exact child-block generalized eigenvalue is $(1 + exp(-2 t_2)) / (1 + exp(-2 t_1)) = r + (1 - r) / (1 + exp(-2 t_1)) = r + O(w_1^(-1) (1 - r))$.

Because $w_1^(-1) = exp(2 a^top x_1)$, stepping into the neck ($a^top x_1 < 0$) suppresses the relative generalized residual exponentially in $|a^top x_1|$ while holding $r = exp(-2 a^top Delta z) = O(1)$ fixed. This restricted-subspace residual scaling is only a *heuristic* indicator of eigenvalue accuracy for general $E_1, E_2$. Because the pencil $(H_2, H_1)$ (and $H_1^(-1) H_2$ when $H_1$ is nonsingular) is generally nonnormal, translating small residuals into rigorous eigenvalue displacement bounds @stewart1990matrix @golub2013matrix requires eigenvector or deflating-subspace conditioning, spectral separation of $r$ from the complement spectrum, and control of mixed $E_1, E_2$ cross-terms coupling $W$ to the complement subspace.

= Default Algorithmic Thresholds and Numerical Checks

@tab:defaults collects the main default thresholds used in Algorithm 1 so the method is fully specified and reproducible.

#figure(
  tab(table(
    columns: (1.75fr, 1.3fr, 2.05fr),
    align: (left, center, left),
    table.hline(),
    table.header([*Parameter*], [*Default*], [*Role in Algorithm 1*]),
    table.hline(stroke: 0.5pt),
    [Saturation cap $B$], [$13 ln 2 approx 9.01$], [Strict bound $|phi_B (t)| < B$ ($2^(13)$ scale, $2^(26)$ precision)],
    [Flat-top linear core fraction], [$3/4$], [Exact identity $phi_B (t) = t$ on $|t| <= 3/4 B approx 6.76$],
    [Min dimension / cluster size $m_"min"$], [$8$ / $3$], [API minimum dim (engine gates at $d > 64$); min multiplicity $m_k - 1 >= 3$],
    [Dense transport dimension guard], [$d <= 512$], [Skips $O(d^3)$ dense transports with zero Hessians when $d > 512$],
    [SPD congruence fast path / cond. guard], [$d >= 16$ / $10^(-6)$], [Symmetric EVD on $L^(-1) (-H_2) L^(-top)$ when $min_i L_(i i) > 10^(-6) max_i L_(i i)$],
    [Blocked joint-diag. threshold / block], [$p >= 32$ / $16$], [Parallel Brent--Luk BLAS-3 schedule for complementary child-funnel discovery],
    [Max anchor pairs / rays / drivers], [$4$ / $6$ / $8$], [Caps Stage 1--2 warmup discovery budget],
    [Growth pre-screen $tau_"grow"$ / sweet spot], [$20$ / $[200, 10^6]$], [Early zero-Hessian rejection and neck depth selection],
    [Gradient norm cap], [$10^(11)$], [Prevents binary64 cancellation during deep-neck probes],
    [Adaptive log-eigenvalue cluster tol / min $|ln r|$], [$max(0.002, 0.01 |ln lambda_1|)$ / $0.02$], [Groups repeated scale eigenvalues; filters static blocks],
    [Child-subspace orthogonality $norm(Q_B^top T)_2 / norm(T)_2$], [$<= 0.08$], [Rejects non-Gaussian third-order curvature inside $W_k$],
    [Leakage ratio / driver merge cos], [$[0.05, 200]$ / $|cos| > 0.97$], [Screens rescaled driver probes; merges duplicate candidate drivers],
    [Two-probe agreement (cosine / norm error)], [$>= 0.99$ / $<= 0.08$], [Requires independent Stage-2 probes to agree in direction and magnitude],
    [Driver linear-independence residual], [$>= 0.1$], [Gram--Schmidt residual relative to $norm(a_k)_2$ when admitting new drivers],
    [Reference metric $M_b$ eigenvalue floor], [$10^(-2)$], [Regularizes $|H(z)|$ when building auxiliary duals],
    [Spectral rank gap / $P_k$ convergence], [$>= 15$ / $< 5 times 10^(-3)$], [Detects exact child block rank $n_k$ in $R^top P_k R$],
    [Rank conditioning / shear variance tol], [$> 10^(-5)$ / $0.1\%$], [Verifies frame conditioning; caps allowed driver-score variance change],
    [Typical-set prior curvature fraction], [$[0.01, 1.35]$], [Admits prior-coupled blocks; rejects non-constant $P_k$],
    [Unseen-depth & cross-anchor curvature ratio], [$[0.75, 1.35]$], [Checks observed vs. predicted curvature on random child directions],
    [Cross-anchor weakest-row curvature ratio], [$[0.70, 1.45]$], [Screens weakest singular row of $C_k$ against spurious coordinates],
    [One-sided neck-mass gate $kappa / n$], [$< 0.5$], [Separates scale priors ($alpha = 1$) from likelihoods ($alpha = 0$)],
    [Analytic separability gate $Delta_"sep"$], [$< 4.0$], [Consistency check against non-separable likelihood couplings (Proposition 7)],
    [Projector residual tolerances], [$10^(-6)$ / $10^(-5)$], [Scale-aware fail-closed checks on $C_k v_"neck"$, $A_s v_"neck"$, $C_k x_"proj"$],
    [Joint multi-driver independence ratio], [$[0.70, 1.45]$], [Verifies simultaneous deep-neck curvature parity across blocks ($K >= 2$)],
    [Transformed child RMS sanity range], [$[0.05, 20]$], [Stage-6 check on median transported child scale before freezing],
    [Round-trip / VJP parity tolerance], [$10^(-7)$ / $10^(-5)$], [Stage-6 self-audit across core, junction, and wing points],
    table.hline(),
  )),
  caption: [Default configuration thresholds and fail-closed numerical tolerances for Algorithm 1.],
) <tab:defaults>
