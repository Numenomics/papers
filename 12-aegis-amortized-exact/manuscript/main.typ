#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison",
  subtitle: "Sparse 2-Edge-Connected Graphs, Sherman-Morrison Fault Localization, and Broad-Reference Anchoring",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    A classifier can assign high probability to one model even when none of the candidates describes the data. We train binary classifiers to estimate pairwise log Bayes factors and penalize disagreement around cycles on in-distribution simulations. Hodge projection reduces aggregate squared error by exactly the squared norm of the cycle residual. We use that norm to flag unusual inputs. Across five training seeds with $K = 5$ models, 1.5% of scale-shifted inputs received an unflagged prediction above 95% confidence, compared with 33.8% for Softmax entropy and 14.0% for Summary-MMD. The cycle score reached 0.957 AUROC on this shift, but Summary-MMD detected an unseen model more reliably. Coherent shifts in model potentials leave every cycle sum unchanged. With reference edges held fixed, a 5-nat shift raised the anchored detector's AUROC to 0.895 from an unanchored 0.500, with 21.0% recall at the calibrated cutoff. At $K = 12$, a 25-edge graph trained $2.34 times$ faster than the complete graph and localized 99.9% of injected single-edge faults.
  ],
  keywords: (
    "amortized Bayesian model comparison",
    "simulation-based inference",
    "discrete Hodge decomposition",
    "cycle holonomy",
    "out-of-distribution detection",
    "Sherman-Morrison leave-one-edge-out",
    "Bayes factors",
  ),
  bib-path: "/12-aegis-amortized-exact/manuscript/references.bib",
)

#show table: set text(size: 7.5pt)
#show table: set par(justify: false)
#show figure.where(kind: "theorem"): it => {
  set align(left)
  it.body
}
#show figure.where(kind: "proposition"): it => {
  set align(left)
  it.body
}
#let thm(title: none, lbl, body) = [
  #figure(
    kind: "theorem",
    supplement: [Theorem],
    numbering: "1",
    outlined: false,
    theorem(title: title, body),
  ) #lbl
]
#let prop(title: none, lbl, body) = [
  #figure(
    kind: "proposition",
    supplement: [Proposition],
    numbering: "1",
    outlined: false,
    proposition(title: title, body),
  ) #lbl
]

= Introduction

Bayesian model comparison ranks a candidate set ${M_1, dots, M_K}$ by posterior model probabilities $P(M_k | y) prop P(M_k) p(y | M_k)$, where the marginal likelihood $p(y | M_k)$ integrates over each model's parameter space @kass1995bayes. When marginal likelihoods are expensive or simulator-only, amortized Bayesian model comparison @radev2021amortized @cranmer2020frontier trains a neural classifier on forward simulations $(y, m) tilde p(m) p(y | M_m)$ to approximate $P(M_k | y)$ in milliseconds.

A $K$-way Softmax classifier learns to distinguish the candidates it sees in training. An Evidential Dirichlet head @sensoy2018evidential also estimates uncertainty. Neither training objective requires the classifier to recognize an unmodeled mechanism $M_(K+1)$ or a change in measurement scale @gelman2020bayesian @frazier2020model. In our experiments both heads sometimes report lower uncertainty on out-of-distribution (OOD) inputs than on in-distribution (ID) data. A prediction can then exceed 95% confidence without triggering a warning.

In simulation-based inference (SBI), one can compare summaries of the observation $y_"obs"$ to summaries of training simulations using maximum mean discrepancy (Summary-MMD) @gretton2012kernel @schmitt2023detecting or regularize the summary network @huang2023learning. A shift that leaves the embedding unchanged escapes such a check. An individual comparison can also fail while the embedding stays fixed.

Bayes factors offer a second check. For any true log marginal likelihood vector $s^*(y) in RR^K$, pairwise log-Bayes factors $r^*_(i j)(y) = log(p(y | M_i) / p(y | M_j)) = s^*_i(y) - s^*_j(y)$ must sum to zero around every closed loop of models. In particular,
$
  r^*_(i j)(y) + r^*_(j k)(y) + r^*_(k i)(y) = 0.
$
We fit a separate network to each edge of a 2-edge-connected graph $G = (V, E)$. A cycle penalty encourages the edge predictions to satisfy this identity on ID simulations. At prediction time we use discrete Hodge projection @jiang2011statistical to recover a single set of model probabilities. The norm of the discarded component, or holonomy $H(y) = norm(C hat(r)(y))_2$, measures how far the comparisons disagree.

The distinction between disagreement and error matters. A single faulty edge changes a cycle sum, although several edges can produce indistinguishable changes (@thm:hodge). We use a Sherman-Morrison leave-one-edge-out (LOEO) calculation to rank suspect edges in sparse graphs (@prop:sparse-loeo). Shifting every comparison by a difference of model potentials leaves all cycle sums intact. An independently trained reference model makes this shift visible in the residual vector if its own edges stay fixed (@prop:anchor).

= Related Work

*Amortized Bayesian model comparison and OOD detection.* Amortized model selection frames posterior model probability estimation as supervised classification over simulated datasets @radev2021amortized @radev2020bayesflow @radev2023bayesflow @bayesflow2026release, while neural ratio estimation (NRE) @hermans2020likelihood estimates likelihood-to-evidence ratios via binary cross-entropy. Under model misspecification @frazier2020model @ward2022robust @hermans2022trust, Evidential Deep Learning @sensoy2018evidential replaces Softmax logits with Dirichlet concentration parameters to expose epistemic vacuity, and Summary-MMD @schmitt2023detecting compares learned summary embeddings of $y_"obs"$ against an in-distribution reference bank. Our pairwise Hodge graph complements embedding-space detectors by auditing algebraic transitivity across independent edge classifiers, and can be paired with Summary-MMD in a hybrid score.

*Combinatorial Hodge theory and cycle-closure graphs.* @jiang2011statistical introduced combinatorial Hodge decomposition to separate pairwise comparison data into a globally consistent gradient component and a locally inconsistent curl component. In computational chemistry, Free Energy Perturbation (FEP) calculations arrange candidate ligands into sparse 2-edge-connected perturbation graphs and use thermodynamic cycle-closure residuals to detect unconverged edges and refine free-energy differences via weighted least squares. We use cycle closure both as a training penalty and as a diagnostic after training.

= Methodology and Theoretical Analysis

== Cycle-Regularized Pairwise Log-Bayes-Factor Graphs

Let ${M_1, dots, M_K}$ be $K$ candidate models with true log marginal likelihoods $s^*(y) in RR^K$, $s^*_k(y) = log p(y | M_k)$, and let $G = (V, E)$ be a connected, 2-edge-connected simple graph on $V = {1, dots, K}$. Let $B in RR^(|E| times K)$ denote the signed incidence matrix with $B_(e, i) = +1$ and $B_(e, j) = -1$ for each canonical edge $e = (i, j) in E$ ($i < j$). The true pairwise log-Bayes-factor vector $r^*(y) in RR^(|E|)$ satisfies
$
  r^*_(i j)(y) = log(p(y | M_i) / p(y | M_j)) = (B s^*(y))_(i j),
$
so $r^*(y) in op("im")(B)$ for every $y$.

We parameterize $|E|$ compact pairwise binary classifiers $hat(r)_e(y)$ (each an independent MLP mapping summary features $phi(y)$ to a scalar log-odds estimate). Under equal model priors $P(M_k) = 1/K$, the Bayes-optimal logit of binary cross-entropy between $M_i$ and $M_j$ equals $r^*_(i j)(y)$. For a minibatch $cal(D)$ of ID simulations we average the binary losses over all active comparisons in the batch and the cycle penalty over observations.
$
  cal(L)_"cyc" = frac(sum_((y,m) in cal(D)) sum_(e=(i,j) in E_m) op("BCE")(hat(r)_e(y), ind(m = i)), sum_((y,m) in cal(D)) |E_m|) + frac(lambda_"cyc", |cal(D)|) sum_((y,m) in cal(D)) norm(C hat(r)(y))_2^2,
$ <eq:l4-loss>
where $E_m := {e = (i, j) in E : m in {i, j}}$ is the set of edges incident to model $m$ and $C = I_(|E|) - B L^+ B^top$ is the orthogonal projector onto the cycle space $ker(B^top)$ (with graph Laplacian $L = B^top B$ and Moore-Penrose pseudoinverse $L^+$). On a regular graph this equals the mean of the per-observation losses. On an irregular graph, observations from higher-degree vertices contribute more binary comparisons. Without the penalty, an observation from $M_i$ supplies no training signal to edge $(j,k)$ when $i in.not {j,k}$. With $lambda_"cyc" = 0.025$, all edges contribute to the cycle loss even on those observations. Training uses no target OOD examples.

At test time, discrete Hodge projection reconciles raw edge predictions $hat(r)(y)$ into zero-sum-centered log-evidence potentials $hat(s)(y) = L^+ B^top hat(r)(y)$ and posterior model probabilities $hat(P)(M_k | y) = op("softmax")(hat(s)(y) + log pi)$ for arbitrary log prior probabilities $log pi_k = log P(M_k)$. The cycle-space residual norm $H(y) = norm(C hat(r)(y))_2$ provides an OOD score requiring no extra simulations, and can also be normalized as $H_"rel"(y) = H(y) / (norm(hat(r)(y))_2 + 1)$ or combined with Summary-MMD into a standardized hybrid score $H_"hyb"(y) = z(H(y)) + z("MMD"(y))$ fitted on a disjoint reference split.

When comparisons have different precisions, let $W = op("diag")(w_e)$ with $w_e > 0$. The weighted Hodge projection fits the centered potentials that minimize $Q(s) = sum_e w_e (hat(r)_e - (B s)_e)^2$. The normal equations give
$
  L_W = B^top W B, quad hat(s)_W = L_W^+ B^top W hat(r), quad epsilon = hat(r) - B hat(s)_W, quad B^top W epsilon = 0.
$
To assess how much one comparison contributes to disagreement, remove it and refit with the other weights fixed. For a nonbridge edge $e$, the Sherman–Morrison leave-one-edge-out identity gives the decrease in the minimized sum of squares
$
  Delta Q_e = (w_e epsilon_e^2) / (1 - H_(e e)), quad H_(e e) = w_e (B L_W^+ B^top)_(e e).
$
The leverage $H_(e e)$ measures how strongly the fitted comparison responds to its own input. A high-leverage edge can pull the fit toward itself and leave a small residual even when its deletion substantially reduces disagreement (@prop:sparse-loeo).

== Discrete Hodge Decomposition and 1-Sparse Fault Identifiability

#thm(title: "Discrete Hodge Squared Error Reduction, Triangle Identity, Vector Kernel, and Fault Localization", <thm:hodge>)[
  Let $G = (V, E)$ be a connected simple graph over $K$ models with signed incidence matrix $B in RR^(|E| times K)$, Laplacian $L = B^top B$, gradient projector $P_"grad" = B L^+ B^top$, and cycle projector $C = I_(|E|) - P_"grad"$. For any estimated edge vector $hat(r)(y) in RR^(|E|)$, let $hat(s)(y) = L^+ B^top hat(r)(y)$ and $hat(r)_"grad"(y) = B hat(s)(y) = P_"grad" hat(r)(y)$. Then:
  1. *(Orthogonal decomposition and aggregate Euclidean MSE reduction).* $RR^(|E|) = op("im")(B) plus.o ker(B^top)$ orthogonally, $C r^*(y) = 0$ for every $r^*(y) = B s^*(y)$, and sample-by-sample (for any error bias or dependence)
     $
       norm(hat(r)_"grad"(y) - r^*(y))_2^2 = norm(hat(r)(y) - r^*(y))_2^2 - norm(C hat(r)(y))_2^2 <= norm(hat(r)(y) - r^*(y))_2^2,
     $ <eq:pythagorean>
     reducing expected aggregate Euclidean MSE whenever $PP(C hat(r)(y) != 0) > 0$ and risks are finite. (Non-Euclidean losses such as MAE or Brier score require separate analysis.)
  2. *(Triangle-holonomy identity on $K_K$).* On the complete graph $K_K$, let $c_(i j k)(y) = hat(r)_(i j)(y) + hat(r)_(j k)(y) - hat(r)_(i k)(y)$ for $1 <= i < j < k <= K$. Then
     $
       sum_(1 <= i < j < k <= K) c_(i j k)(y)^2 = K dot norm(C hat(r)(y))_2^2.
     $ <eq:triangle-id>
  3. *(Vector kernel and 1-sparse fault localization).* A perturbation $delta r in RR^(|E|)$ satisfies $C(hat(r) + delta r) = C hat(r)$ if and only if $delta r in ker(C) = op("im")(B)$ (a coherent vertex-potential shift $delta r = B b$). A single-edge additive fault $delta r = Delta bold(e)_(e^*)$ ($Delta != 0$) produces nonzero cycle residual ($C_( :, e^*) != 0$) for every edge iff $G$ is 2-edge-connected (no bridges), and the 1-sparse matched filter
     $
       S_e(y) = (chevron.l C hat(r)(y), C_( :, e) chevron.r^2) / (norm(C_( :, e))_2^2) = ((C hat(r)(y))_e^2) / (C_(e, e))
     $ <eq:matched-filter>
     uniquely attains its global maximum at $e = e^*$ in the noiseless limit iff the columns ${C_( :, e)}_(e in E)$ are nonzero and pairwise non-collinear (in particular, on every $K_K$ with $K >= 4$).
]

#proof[
  For (1), $P_"grad"$ is symmetric idempotent with range $op("im")(B)$ and null space $ker(B^top)$, so $C = I - P_"grad"$ projects orthogonally onto $ker(B^top)$. Because $r^*(y) in op("im")(B)$, $C r^*(y) = 0$ and $hat(r)_"grad"(y) - r^*(y) = P_"grad"(hat(r)(y) - r^*(y)) perp C hat(r)(y)$, giving @eq:pythagorean by Pythagoras. For (2), let $D in RR^(binom(K, 3) times binom(K, 2))$ be the triangle curl matrix with $(D r)_(i j k) = r_(i j) + r_(j k) - r_(i k)$. Each edge participates in $K - 2$ triangles, two edges sharing a vertex share one triangle with opposite compatible orientation, and disjoint edges share zero triangles, yielding $D^top D = K I_(|E|) - B B^top$. On $K_K$, $L = K I_K - bold(1) bold(1)^top$ has $L^+ = K^(-1)(I_K - K^(-1) bold(1) bold(1)^top)$ and $P_"grad" = K^(-1) B B^top$, so $D^top D = K C$ and $norm(D hat(r))_2^2 = K norm(C hat(r))_2^2$. For (3), $C(hat(r) + delta r) = C hat(r) <==> C delta r = 0 <==> delta r in op("im")(B)$. An edge $e^*$ lies on a cycle iff $bold(e)_(e^*) in.not op("im")(B)$, i.e., $C_( :, e^*) != 0$, which holds for all edges iff $G$ is 2-edge-connected. Since $C^top C = C$, $chevron.l C hat(r), C_( :, e) chevron.r = (C hat(r))_e$ and $norm(C_( :, e))_2^2 = C_(e, e)$. For $C hat(r) = Delta C_( :, e^*)$, Cauchy-Schwarz gives $S_e(y) <= Delta^2 C_(e^*, e^*) = S_(e^*)(y)$, with strict inequality for all $e != e^*$ iff $C_( :, e)$ and $C_( :, e^*)$ are non-collinear. On $K_K$ ($K >= 4$), $C_(e, e) = 1 - 2/K$ and $|C_(e, e')| in {0, 1/K}$, so the maximum off-diagonal cosine similarity is $1 / (K - 2) < 1$. For a unit fault on $K_3$, $op("rank")(C) = 1$ and all three columns are collinear, yielding tied scores $(1/3, 1/3, 1/3)$.
]

The kernel in @thm:hodge concerns the residual vector. At a fixed input, $delta r = -2 C hat(r)$ reverses that vector while preserving its norm. Even an arbitrarily large OOD shift can therefore escape a scalar threshold.

== Sparse $O(K)$ 2-Edge-Connected Graphs and Sherman-Morrison LOEO Blame

Complete graphs $K_K$ require $binom(K, 2)$ edge networks, scaling quadratically with $K$. To retain 2-edge-connectivity and 1-sparse fault identifiability at $O(K)$ cost, we construct a sparse graph $G_"sp" = (V, E_"sp")$ from a symmetric pairwise model-distance matrix $D_(i j)$ (computed in summary-feature space via Bhattacharyya distance on a held-out reference split):
1. *Kruskal MST.* Connect all $K$ models with $K - 1$ minimum-cost tree edges.
2. *Pass A (2-edge-connectivity).* Greedily add the lowest-cost short chords $(u, v)$ maximizing uncovered tree edges divided by $1 + D_(u v) + 0.15 dot "len"("path"(u, v))$ until every tree edge lies in at least one cycle.
3. *Pass B (overlapping cycles).* Add extra low-cost chords up to $ceil(0.65 K)$ total chords so cycles overlap across models.
4. *Pass C (identifiability check for $K >= 4$).* While any two edges have collinear cycle-projector columns ($|chevron.l C_( :, e), C_( :, e') chevron.r| / (norm(C_( :, e))_2 norm(C_( :, e'))_2) >= 1 - 10^(-9)$), add the lowest-cost chord that reduces $sum_g (|g| - 1)$ over collinear groups $g$. Stop if no such chord exists and check identifiability on the final graph.

Pass A covers at least one new tree edge per addition. Pass B sets a linear target, and each addition in Pass C decreases a nonnegative integer bounded initially by the edge count. Thus $O(K)$ refers to the number of networks. Computing all pairwise distances still takes at least quadratic work in $K$, and the implementation forms dense projection matrices.

On heteroscedastic or sparse graphs where edges have unequal reliability, we replace unweighted Hodge projection with weighted Graph Laplacian least squares: given positive edge variance estimates $hat(v)_e > 0$ and precision weights $w_e = 1 / hat(v)_e$, $W = op("diag")(w)$, solve
$
  hat(s)_W(y) = L_W^+ B^top W hat(r)(y), quad L_W = B^top W B, quad epsilon(y) = hat(r)(y) - B hat(s)_W(y),
$ <eq:weighted-laplacian>
with global weighted cycle statistic $Q_"cycle"(y) = sum_(e in E) w_e epsilon_e(y)^2$. In simulation-based settings without ground-truth $log Z$, we estimate $hat(v)_e$ directly from held-out validation cycle residuals via $hat(v)_e = op("Var")_"val"((C hat(r))_e) / C_(e, e)$. We use this estimate as a heuristic. For independent edge errors with variances $v_j$, the residual variance is $sum_j C_(e,j)^2 v_j$, which reduces to $C_(e,e) v_e$ under equal variances. We floor the denominator at $10^(-6)$ and the estimate at $10^(-3)$.

To localize a corrupted edge on weighted sparse graphs, we compute the Sherman-Morrison leave-one-edge-out (LOEO) studentized blame score:
$
  t_e^"blame"(y) = (|epsilon_e(y)|) / sqrt(hat(v)_e (1 - H_(e e))), quad H_(e e) = w_e (B L_W^+ B^top)_(e e) = w_e R_"eff"(e),
$ <eq:sm-loeo>
where $R_"eff"(e)$ is the effective resistance of edge $e$ in the weighted resistor network $(G, W)$.

#prop(title: "Sherman-Morrison LOEO Blame Generalizes the 1-Sparse Matched Filter", <prop:sparse-loeo>)[
  Let $G = (V, E)$ be 2-edge-connected with positive weights $w_e = 1 / hat(v)_e$. For every edge $e in E$, $H_(e e) in (0, 1)$, so $1 - H_(e e) > 0$. Removing edge $e$ changes the weighted cycle statistic by the Sherman-Morrison identity
  $
    Q_"cycle"(y) - Q_("cycle", -e)(y) = (w_e epsilon_e(y)^2) / (1 - H_(e e)) = (t_e^"blame"(y))^2.
  $ <eq:sm-qdrop>
  In the unweighted case ($hat(v)_e = 1$ for all $e$), $1 - H_(e e) = C_(e, e) = norm(C_( :, e))_2^2$ and $(t_e^"blame"(y))^2 = S_e(y)$ identically.
]

#proof[
  Since $G$ is 2-edge-connected, no edge is a bridge, so $e$ lies on a cycle and $0 < H_(e e) = w_e (B L_W^+ B^top)_(e e) < 1$ (by Rayleigh's monotonicity law, $w_e R_"eff"(e) < 1$ strictly whenever a parallel path exists). Let $b_e^top$ denote row $e$ of $B$. Dropping edge $e$ updates $L_(W, -e) = L_W - w_e b_e b_e^top$. Applying the rank-1 Sherman-Morrison-Woodbury formula on $op("im")(L_W)$ yields the leave-one-edge-out residual $epsilon_(e, -e) = epsilon_e / (1 - H_(e e))$ and the exact drop in weighted residual sum of squares $Delta Q_e = w_e epsilon_e^2 / (1 - H_(e e)) = (t_e^"blame")^2$. Setting $W = I$ gives $B L^+ B^top = P_"grad"$, hence $1 - H_(e e) = (I - P_"grad")_(e e) = C_(e, e)$ and $(t_e^"blame")^2 = (C hat(r))_e^2 / C_(e, e) = S_e(y)$.
]

Deleting $hat(e) = op("argmax")_e t_e^"blame"(y)$ leaves the graph connected. If we identify the faulty edge correctly and every remaining edge is exact, refitting recovers the original model probabilities. With noisy edges, deletion can also change the fit to the uncorrupted data.

== A broad reference for coherent shifts

By @thm:hodge(3), any coherent vertex-potential shift $delta r_E = B b$ on the candidate graph $G = (V, E)$ satisfies $C delta r_E = 0$. If an adversary or systematic bias shifts all edges incident to model $M_1$ by $+alpha$ nats at fixed inputs $y$, both unanchored holonomy $H(y)$ and Summary-MMD remain invariant even if the winning model changes.

We augment $G = (V, E)$ with a *broad-reference anchor vertex* $M_0$ representing a broad predictive reference distribution $p_0(y)$ (for example, a mixture of heavy-tailed Student-$t_3$ trajectories and random smooth curves covering the data domain, using no target OOD samples). We connect every candidate model $k in {1, dots, K}$ to $M_0$ via an anchor edge $e_(k, 0) = (k, 0)$ carrying an independently trained binary classifier $hat(r)_(k, 0)(y) approx log(p(y | M_k) / p_0(y))$ with weight $w_0 > 0$. Let $G_"anc" = (V union {0}, E union E_"anc")$ denote the augmented graph with edge weight matrix $W_"anc" = op("diag")(bold(1)_(|E|), w_0 bold(1)_K)$ and anchored cycle residual norm
$
  H_"anc"(y) = norm(W_"anc"^(1/2) (hat(r)_"aug"(y) - B_"anc" hat(s)_"anc"(y)))_2.
$

#prop(title: "Residual Displacement with Fixed Anchor Edges", <prop:anchor>)[
  Let $G = (V, E)$ be a connected graph over $K$ candidate models with Laplacian $L_G = B^top B$, augmented with anchor vertex $M_0$ connected to all $K$ vertices with edge weight $w_0 > 0$. Consider any coherent shift $delta r_E = B b$ ($b in RR^K$) on candidate edges $E$ with uncorrupted anchor edges ($delta r_"anc" = 0$), so $delta r_"aug" = [B b; 0]$. Let $bar(b) = b - (K^(-1) bold(1)^top b) bold(1)$ be the centered shift. Then the weighted anchored cycle-residual squared norm is
  $
    norm(C_"anc" delta r_"aug")_(W_"anc")^2 = w_0 dot bar(b)^top L_G (L_G + w_0 I_K)^(-1) bar(b),
  $ <eq:anchor-bound>
  which is strictly positive for every non-constant $b in RR^K$. In particular, when $G = K_K$ and $w_0 = 1$,
  $
    norm(C_"anc" delta r_"aug")_2^2 = K / (K + 1) norm(bar(b))_2^2 = 1 / (K + 1) norm(B b)_2^2.
  $ <eq:anchor-kk>
]

#proof[
  Write $L_"anc" = B_"anc"^top W_"anc" B_"anc" = mat(K w_0, -w_0 bold(1)_K^top; -w_0 bold(1)_K, L_G + w_0 I_K)$. Because $B_"anc"^top W_"anc" delta r_"aug" = [0; L_G bar(b)]$ is orthogonal to the null-space vector $[1; bold(1)_K]$, solving $L_"anc" [u_0; u] = [0; L_G bar(b)]$ with $u perp bold(1)_K$ gives $u_0 = 0$ and $(L_G + w_0 I_K) u = L_G bar(b)$, so $u = (L_G + w_0 I_K)^(-1) L_G bar(b)$. The squared weighted norm of the gradient projection is $(L_G bar(b))^top u = bar(b)^top L_G (L_G + w_0 I_K)^(-1) L_G bar(b)$. Subtracting from $norm(delta r_"aug")_(W_"anc")^2 = bar(b)^top L_G bar(b)$ yields
  $
    bar(b)^top L_G (I_K - (L_G + w_0 I_K)^(-1) L_G) bar(b) = w_0 dot bar(b)^top L_G (L_G + w_0 I_K)^(-1) bar(b),
  $
  which is strictly positive whenever $bar(b) != 0$ because $L_G$ is positive definite on $bold(1)_K^perp$. On $K_K$, $L_G bar(b) = K bar(b)$ and $norm(B b)_2^2 = K norm(bar(b))_2^2$, giving $w_0 K / (K + w_0) norm(bar(b))_2^2 = (K / (K + 1)) norm(bar(b))_2^2 = (1 / (K + 1)) norm(B b)_2^2$ at $w_0 = 1$.
]

For example, on $K_5$ ($w_0 = 1$) with $b = [5, 0, 0, 0, 0]^top$, $norm(bar(b))_2^2 = 20$ and $norm(B b)_2^2 = 100$, giving $norm(C_"anc" delta r_"aug")_2 = sqrt(100 / 6) approx 4.0825$ nats, compared with a numerical residual near $10^(-15)$ for the unanchored shift. Here $C_"anc"$ maps an edge vector to its weighted least-squares residual. The formula gives the norm of the change in that vector. By the reverse triangle inequality it bounds the absolute change in the scalar score from above. A joint shift $delta r_"aug" = B_"anc" tilde(b)$ of candidate and reference edges still lies in $ker(C_"anc")$.

== Sign conventions and numerical stability

We record $s_i - s_j$ for $(i,j)$. Under a target-minus-source convention, the arrow $i arrow.r j$ carries $s_j - s_i$. To keep the same numerical estimate, reverse the arrow. Setting one potential to zero shifts all fitted potentials by a common constant and leaves the posterior unchanged. Adding $M_0$ changes the fit because it supplies new comparisons.

The five-model study ranks faults by the unweighted matched filter $S_e$ in @eq:matched-filter. The twelve-model study also ranks them by the weighted deletion score $Delta Q_e$. Computing $S_e$ from $C hat(r)$ always gives the unweighted diagnostic, even when the posterior uses weighted potentials. The two scores agree for $W = I$.

Near $10^(308)$, forming $s_i + log pi_i$ can overflow before normalization. To compute the difference $(s_i + log pi_i) - (s_"best" + log pi_"best")$ from the largest log posterior weight, the reference implementation uses compensated summation @shewchuk1997adaptive over $[s_i, log pi_i, -s_"best", -log pi_"best"]$. Above $10^(300)$ the calculation scales the terms by $1/8$ and restores the factor of $8$ after summation.

= Experimental Evaluation

We trained each method five times with JAX 0.12.1 and Optax on CPU. Within each study we fixed the simulations and varied initialization and minibatch keys, including between regularized and unregularized fits. The reported means and standard deviations describe training variability on these datasets. Paired two-sided $t$-tests use five seed pairs and no adjustment for multiple comparisons. They do not measure uncertainty from drawing new test sets.

We used empirical 95th-percentile order statistics on a stratified calibration split. A separate reference split supplied the hybrid standardization constants. Fixed model counts limit the interpretation of these cutoffs, so we report observed false-positive rates.

In both studies we used 40 equally spaced points on $[-1,1]$. We drew the noise precision $1/sigma^2$ from a gamma distribution with shape 2 and rate 0.5. Conditional on $sigma$, each regression coefficient, including the intercept, had an independent $Normal(0,sigma^2)$ prior. Independent Gaussian errors had standard deviation $sigma$. The Student model used $sigma$ as its scale, and the stationary autoregressions used it as the innovation standard deviation.

Each edge network takes $arcsinh(y/2)$ and six summaries. We used the inverse hyperbolic sine of the mean and of the largest absolute observation, the log standard deviations of the series and its first and second differences, and the lag-one autocorrelation. We added $10^(-4)$ to each standard deviation before taking logs or normalizing the autocorrelation. The two hidden layers have 44 and 20 units with SiLU activations. We used batches of 256 and 2,500 AdamW updates at $K=5$ or 2,000 at $K=12$, with weight decay $10^(-4)$ and a cosine learning rate schedule from $0.0025$ to 5% of that rate.

== Multi-Seed $K = 5$ Model-Comparison and OOD Benchmark

We fit $K = 5$ time-series regression models to $N = 40$ points on $x in [-1, 1]$. The candidates were $M_1$ Linear Gaussian, $M_2$ Quadratic Gaussian, $M_3$ Sinusoidal Gaussian (256-point Gauss-Legendre over $omega in [pi, 3 pi]$), $M_4$ Linear Student-$t_(2.5)$ (32,768-draw unclipped $t_8$ importance sampling, mean MCSE 0.022), and $M_5$ Stationary AR(1) Gaussian (256-point Gauss-Legendre over $rho in [0.25, 0.95]$). Each fit trains on 25,000 ID simulations (5,000 per model), calibrates on disjoint stratified reference (200 per model) and calibration (300 per model) splits, and evaluates on 200 test datasets per condition.
- *Condition A (ID Clean).* 40 datasets per model (200 total, numerical Bayes reference accuracy 74.5%).
- *Condition B (Unmodeled $M_6$).* We drew a step height parameter $a$ uniformly on $[1.5,3]$ and a breakpoint uniformly on $[-0.3,0.3]$. The signal jumps from $-a$ to $a$. We added $0.8 sin(10 x^2)$ and independent Gaussian noise with standard deviation 0.25 (200 datasets).
- *Condition C (Scale/Location Shift).* $4.5 y_0 plus.minus 6$ from random base models (200 datasets).
- *Condition D (Single-Edge Faults).* Synthetic $plus.minus Normal(5, 1)$ corruption injected on each of the 10 edges.

We scored Softmax predictions by entropy and Dirichlet predictions by vacuity $K / sum_k alpha_k$, where $alpha_k$ is one plus the softplus of output $k$. Summary-MMD uses the last hidden layer of the Softmax classifier, standardized against the reference split. For each query we compute one plus the mean Gaussian kernel value over distinct reference pairs minus twice the mean kernel value between the query and the reference points. We average over four squared bandwidths, multiplying the median squared reference distance (floored at $10^(-3)$) by $0.5, 1, 2$ and $4$. Hybrid uses leave-one-out reference scores to standardize this term. Summary-MMD reports Softmax confidence and Hybrid reports cycle-regularized Hodge confidence.

Half the reference trajectories for $M_0$ used independent Student-$t_3$ noise with a random offset. The other half combined three sinusoids with random phases, frequencies and amplitudes, a random offset and Gaussian noise. We drew noise scales log-uniformly on $[0.4,4]$ and $[0.3,2.5]$, respectively. Each anchor training batch paired 128 candidate draws with 128 reference draws. We used $w_0 = 1$.

Parameter counts are similar across standalone models (30,565 each for Softmax and Evidential and 29,890 for the 10 pairwise edge networks). Anchored Holonomy adds 5 anchor edge networks (44,835 total parameters, trained against 5,000 broad-reference $M_0$ draws with no OOD exposure), and Hybrid (H + MMD) combines the pairwise graph with the Softmax embedding (60,455 total parameters).

#figure(
  image("../results/figures/fig_l4_k5_multiseed_and_anchor.svg", width: 98%),
  caption: [Five training seeds at $K = 5$ (mean $plus.minus$ SD, 200 datasets per condition). (A) Seven detectors on the unseen model $M_6$ and the $4.5 times$ scale/location shift. (B) With fixed anchor edges, AUROC rises to $0.895 plus.minus 0.016$. The labels $Delta H$ give the theoretical residual displacement in @prop:anchor. Without anchors, AUROC stays at 0.500 and $max |Delta H| approx 10^(-15)$.],
) <fig:k5>

#figure(
  include "../results/tables/tab_l4_k5_multiseed.typ",
  caption: [Five-seed $K = 5$ OOD benchmark (mean $plus.minus$ SD, 200 datasets per condition). Standalone models use about 30k parameters, anchored $H_"anc"$ uses 44.8k and Hybrid uses 60.5k. “Unfl” counts all inputs with confidence above 95% that pass the cutoff, as a percentage of the entire condition. All thresholds use disjoint stratified 95th-percentile order-statistic cutoffs.],
) <tab:k5>

On clean data (Condition A), the numerical Bayes reference classified 74.5% correctly. We compared Cycle-Reg. Hodge ($62.8 plus.minus 1.4\%$, Brier $0.442 plus.minus 0.008$) and Anchored Hodge ($63.4 plus.minus 0.7\%$, Brier $0.438 plus.minus 0.008$) with Softmax ($64.1 plus.minus 2.7\%$, paired accuracy $Delta = -1.3$ pp, $p = 0.436$, Brier $Delta = -0.034$, $p = 0.141$) and Evidential ($65.3 plus.minus 1.2\%$). Consistent with @thm:hodge(1), Hodge projection lowered unclipped pairwise log-Bayes-factor MSE on every seed ($13.111 plus.minus 0.144$ to $13.056 plus.minus 0.141$, a $0.42 plus.minus 0.03\%$ reduction). Numerical integration for $M_4$ affects the absolute errors. The reduction in squared error is independent of that integration error because we form all reference edges from the same five log evidences.

On unmodeled $M_6$ data (Condition B), both $K$-way baselines show inverted uncertainty. Softmax Entropy ($"AUROC" = 0.050 plus.minus 0.025$) and Evidential Vacuity ($0.099 plus.minus 0.062$) flag 0.0% of OOD inputs, leaving Softmax with $98.1 plus.minus 4.0\%$ unflagged $>95\%$ confidence predictions. Summary-MMD, Hybrid, and Anchored Holonomy all reach at least 0.989 AUROC with at most 1.3% unflagged high-confidence predictions (paired Hybrid vs. MMD $p = 0.626$), while standalone Cycle-Reg. Holonomy reaches $0.972 plus.minus 0.007$ AUROC. The unregularized graph did better here ($0.988 plus.minus 0.010$, paired $p = 0.0195$).

On scale/location shifts (Condition C), Softmax and Evidential fail to separate shifted inputs, and Summary-MMD drops to $0.892 plus.minus 0.038$ AUROC ($14.0 plus.minus 2.0\%$ unflagged $>95\%$ confidence). Standalone Cycle-Reg. Holonomy achieves the highest Shift AUROC ($0.957 plus.minus 0.004$), highest flag rate ($74.1 plus.minus 2.8\%$), and lowest unflagged $>95\%$ confidence ($1.5 plus.minus 0.8\%$), with higher mean AUROC than both Summary-MMD (paired $Delta"AUC" = +0.065$, $t = 3.59$, $p = 0.023$) and unregularized Pairwise Raw ($0.914 plus.minus 0.014$, paired $Delta"AUC" = +0.043$, $t = 7.33$, $p = 0.0018$). Hybrid trades 11.3 pp of flag rate on Shift for 14.2 pp higher recall on $M_6$ (@tab:k5). The unflagged percentages depend on both classifier and detector. Before flagging, 33.8% of Softmax predictions and 17.3% of cycle-regularized predictions exceeded 95% confidence. If we also require a wrong base-model label, unflagged rates fall to 9.9% for Softmax entropy, 5.4% for Summary-MMD and 0.1% for regularized holonomy. The unseen $M_6$ has no correct candidate label.

Under single-edge corruption (Condition D), cycle holonomy detected injected faults across all 10 edges and 5 seeds with $0.9989 plus.minus 0.0006$ AUROC. The matched filter localized the faulty edge on $99.8 plus.minus 0.1\%$ of individual datasets (100.0% batch accuracy on every seed). Deletion raised ID accuracy from $60.7 plus.minus 0.7\%$ back to $62.8 plus.minus 1.1\%$ after refitting.

== Coherent shifts with fixed reference edges (Condition E)

To test @prop:anchor empirically, we inject coherent candidate-graph shifts $delta r_E = B [alpha, 0, 0, 0, 0]^top$ for $alpha in {1, 2, 3, 5}$ on the 200 Condition A datasets while holding inputs, embeddings, and $M_0$ anchor edges fixed.

#figure(
  include "../results/tables/tab_l4_cond_e_anchored.typ",
  caption: [Condition E with $delta r_E = B[alpha, 0, 0, 0, 0]^top$ and 5 seeds at $K = 5$. The theory column gives the norm of the residual displacement. The unanchored column averages the maximum absolute score change in each seed. Its largest entry is $1.47 times 10^(-15)$, with AUROC 0.500 throughout.],
) <tab:conde>

At $alpha = 5$, unanchored accuracy fell from 62.8% to 39.2% (@fig:k5, panel B, and @tab:conde). Across shifts the largest individual change in unanchored holonomy was $1.78 times 10^(-15)$ after rounding ($"AUROC" = 0.500 plus.minus 0.000$). Summary-MMD depends only on the fixed embeddings, so $Delta"MMD" = 0$ and its theoretical AUROC is 0.500.

For the four shifts, @prop:anchor gives $Delta H_"anc" = sqrt(K / (K+1)) norm(bar(b))_2 in {0.816, 1.633, 2.449, 4.082}$ nats of residual displacement. At $alpha = 5$, the mean scalar score rose from 2.574 to 4.881. Anchored AUROC rose from $0.535 plus.minus 0.014$ ($alpha = 1$) to $0.895 plus.minus 0.016$ ($alpha = 5$, paired $t = 53.7$, $p = 7.2 times 10^(-7)$ against unanchored). At the latter shift the calibrated cutoff flagged $21.0 plus.minus 6.1\%$ of cases, compared with a 4.7% ID false-positive rate. We trained the five anchor edges separately. Whether joint cycle regularization would improve recall remains open.

== Scaling to $K = 12$: Sparse 2-Edge-Connected Graphs and Sherman-Morrison LOEO Blame

We used $K = 12$ time-series regression models on $x in [-1, 1]$ ($N = 40$) with closed-form conjugate Normal-Inverse-Gamma marginal likelihoods. The models were Constant, Linear, Quadratic, Cubic, Low/Mid/High-frequency Sinusoids, Step, Piecewise-Linear Hinge, Exponential Trend, Stationary AR(1) ($rho = 0.75$), and Damped Cosine (exact Bayes Oracle ID accuracy 54.2% across 240 ID test datasets). OOD suites comprise 240 unmodeled $M_(13)$ (sawtooth plus high-frequency chirp) datasets and 240 scale/location-shifted ($4.5 y_0 plus.minus 6$) datasets. Per model we drew 2,500 training examples, 150 reference examples, 200 calibration examples and 20 ID test examples.

The sinusoidal models include sine and cosine terms at angular frequencies $pi, 2.5 pi$ and $4.5 pi$, respectively. The step and hinge break at zero. The hinge model includes a linear term. The exponential and damped terms are $exp(1.5 x)$ and $exp(-1.5 |x|) cos(3 pi x)$. For $M_(13)$ we drew $a$ uniformly on $[1.8,3.2]$ and added independent Gaussian noise of standard deviation 0.25 to $a (2.5 x - floor(2.5 x) - 0.5) + 1.2 sin(14 x^2)$. We repeated the single-edge corruption from Condition D at each fault location.

Using pairwise Bhattacharyya distances on the reference split, our Kruskal MST plus Pass A/B/C chord builder produces a sparse 2-edge-connected, 1-sparse-identifiable graph with 25 edges (11 MST edges plus 14 chords, forming 14 fundamental cycles) compared with 66 edges for dense $K_(12)$, a $2.64 times$ reduction in edges and parameters (74,725 vs. 197,274). We estimate edge variances $hat(v)_e = op("Var")_"val"((C hat(r))_e) / C_(e, e)$ on the calibration split without ground-truth $log Z$ and evaluate weighted Graph Laplacian reconciliation plus Sherman-Morrison LOEO blame @eq:sm-loeo across 5 independent seeds. We used the same calibration split for the weights and the weighted score cutoff. Training times exclude graph construction and JAX compilation. Each timer stops when the final training loss is ready.

#figure(
  image("../results/figures/fig_l4_k12_sparse_scaling.svg", width: 98%),
  caption: [Five-seed $K = 12$ scaling study (mean $plus.minus$ SD, 240 datasets per condition). (A) The sparse 2-edge-connected graph (25 edges, 75k parameters) trains $2.34 times$ faster than Dense $K_(12)$ (66 edges, 197k parameters). (B) The two graphs gave similar results on ID accuracy, Shift OOD AUROC, and Sherman-Morrison LOEO single-edge fault localization (99.9% vs. 100.0%), though the sparse graph had lower AUROC on $M_(13)$.],
) <fig:k12>

#figure(
  include "../results/tables/tab_l4_k12_sparse_vs_dense.typ",
  caption: [Five-seed $K = 12$ comparison of Softmax, Dense $K_(12)$ Hodge, and Sparse 2-edge-connected $O(K)$ Hodge (mean $plus.minus$ SD). ID accuracy uses weighted potentials. OOD columns use unweighted holonomy for the graphs and entropy for Softmax. SM-W averages weighted LOEO localization accuracy across all $|E|$ injected fault locations.],
) <tab:k12>

The sparse graph took less than half the training time of the dense graph (@fig:k12 and @tab:k12). Reducing edge count from 66 to 25 lowers training wall time by $2.34 plus.minus 0.25 times$ ($35.81 plus.minus 2.23$ s to $15.42 plus.minus 1.81$ s). Both pairwise graphs had higher mean accuracy than Softmax ($48.8 plus.minus 1.0\%$) on ID data. Sparse 2-EC ($50.8 plus.minus 0.8\%$, weighted Brier $0.607 plus.minus 0.005$) had similar accuracy to Dense $K_(12)$ ($51.0 plus.minus 0.8\%$, paired $p = 0.803$). The unweighted sparse Brier score was $0.606 plus.minus 0.005$.

On OOD shifts, Softmax entropy ranked ID data above both $M_(13)$ and Shift (@tab:k12), whereas Sparse 2-EC came close to Dense $K_(12)$ on Shift AUROC ($0.966 plus.minus 0.004$ vs. $0.969 plus.minus 0.001$, weighted $Q_"cycle"$ reaches 0.970 for both). On unmodeled $M_(13)$, Dense $K_(12)$ achieves higher mean AUROC ($0.858 plus.minus 0.027$ vs. $0.785 plus.minus 0.085$, paired $p = 0.085$). Despite these AUROCs, the calibrated cutoff flagged just 1.1% of $M_(13)$ inputs for the sparse graph and 0.0% for the dense graph. Across all 25 edges of the sparse graph, the weighted cycle statistic detected single-edge faults with $0.9991 plus.minus 0.0004$ AUROC. Weighted LOEO localized the corrupted edge on $99.9 plus.minus 0.1\%$ of datasets (100.0% batch-level accuracy on all 5 seeds). Refitting raised ID accuracy from $47.4 plus.minus 0.8\%$ back to $50.8 plus.minus 0.9\%$. Unweighted localization also averaged 99.9% on this graph.

= Discussion

The best detector depended on the shift. Summary-MMD flagged more examples of the unseen $M_6$ than the cycle score did. The order reversed on scale/location shifts. At $K=12$, the $2.64 times$ reduction in edges came with more variable AUROC on $M_(13)$ ($0.785 plus.minus 0.085$ versus $0.858 plus.minus 0.027$). Neither graph flagged many examples of that mechanism at the chosen cutoff.

For a flagged observation, the LOEO scores show which deletion would reduce disagreement most. Condition D gives the score exactly one corrupted edge to find. Several simultaneous faults could reinforce or cancel each other. When the evidence matters for a decision, the suspect comparison warrants an independent estimate. A small cycle residual alone cannot certify posterior accuracy.

The Lean 4 formalization (`Cascade.Bridges.CycleGraphHolonomy` and `Cascade.Bridges.StateGraphGls`) proves Bayes-factor transitivity, the weighted graph least-squares Pythagorean and orthogonality identities, invisibility of coherent shifts and single-vertex mode drops, the exact anchored resolvent residual identity of @prop:anchor (generalized to imperfect anchors) together with a Fiedler-value lower bound, and equal profile scores on two-edge cuts. For positive marginal likelihoods, multiplying the Bayes factors for $(i,j)$ and $(j,k)$ cancels the middle likelihood and gives the factor for $(i,k)$. The detection and localization rates are simulation estimates.

= Conclusion

Projection removed $0.42\%$ of the mean squared edge error at $K=5$. The residual also helped detect scale shifts, though it missed coherent changes in model potentials. With fixed reference edges, the 5-nat shift became detectable at 0.895 AUROC, yet the calibrated cutoff still missed most cases. At $K=12$ the sparse graph trained $2.34 times$ faster and localized 99.9% of synthetic single-edge faults. Its weaker performance on the unseen model limits what we can infer from that localization rate.
