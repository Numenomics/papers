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
    Amortized Bayesian model comparison typically trains a $K$-way Softmax or Evidential Dirichlet classifier to map observations to posterior model probabilities $P(M_k | y)$. Under unmodeled data-generating mechanisms or scale shifts, discriminative boundaries extrapolate unpredictably: classifier entropy and Dirichlet vacuity can invert, assigning lower uncertainty to out-of-distribution (OOD) inputs than to in-distribution data. We replace monolithic $K$-way classifiers with a 2-edge-connected graph of pairwise log-Bayes-factor estimators trained with an in-distribution algebraic cycle-consistency penalty. At inference time, discrete Hodge projection reconciles raw edge ratios onto gradient potentials, reducing aggregate Euclidean squared error whenever cycle holonomy is nonzero, while the orthogonal cycle-space residual $H(y) = norm(C hat(r)(y))_2$ audits OOD extrapolation without extra simulations. To scale beyond small $K$, we construct sparse $O(K)$ 2-edge-connected graphs via Kruskal minimum spanning trees augmented with cycle chords, combining weighted Graph Laplacian reconciliation with Sherman-Morrison leave-one-edge-out (LOEO) blame scores that generalize the 1-sparse matched filter. Finally, we close the algebraic blind spot $ker(C) = op("im")(B)$—where coherent gradient-subspace shifts leave $H(y)$ invariant—by attaching a broad-reference anchor vertex $M_0$. Across five training seeds at $K = 5$, cycle-regularized holonomy cuts unflagged $>95\%$ confidence on scale-shifted data from `33.8 ± 3.6%` (Softmax) and `14.0 ± 2.0%` (Summary-MMD) to `1.5 ± 0.8%` (`AUROC = 0.957 ± 0.004`, paired $p = 0.023$ vs. Summary-MMD), while $M_0$-anchoring raises coherent-shift detection from `0.500` (`max |Delta H| <= 1.5e-15`) to `0.895 ± 0.016` ($p = 7.2 times 10^(-7)$). At $K = 12$, our sparse 25-edge graph matches dense $K_(12)$ (66 edges) in accuracy (`50.8%` vs. `51.0%`), shift AUROC (`0.966` vs. `0.969`), and per-edge fault localization (`99.9%` vs. `100.0%`) at `2.34x` lower training wall time.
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

Standard amortized model-comparison architectures use a $K$-way Softmax classifier or an Evidential Dirichlet head @sensoy2018evidential. Both suffer from an open-world reliability failure: because a $K$-way head is trained only to separate the closed candidate set, its decision boundaries extrapolate unpredictably when an observed dataset $y_"obs"$ comes from an unmodeled mechanism $M_(K+1)$ or a shifted data scale @gelman2020bayesian @frazier2020model. In such regimes, Softmax entropy and Dirichlet vacuity can invert, becoming lower (more confident) on out-of-distribution (OOD) inputs than on in-distribution (ID) data and emitting $>95\%$ confidence without raising an alarm.

Existing OOD defenses in simulation-based inference (SBI) operate in summary-embedding space—for example, Maximum Mean Discrepancy (Summary-MMD) @gretton2012kernel @schmitt2023detecting or regularized summary networks @huang2023learning. While effective for detecting novel functional shapes, summary-space detectors depend on the embedding geometry learned by a discriminative encoder and can miss shifts aligned with invariant summary directions, nor can they diagnose which model comparison failed when an individual estimator degrades.

We take a structural, algebraic approach based on the transitivity of Bayes factors. For any true log marginal likelihood vector $s^*(y) in RR^K$, pairwise log-Bayes factors $r^*_(i j)(y) = log(p(y | M_i) / p(y | M_j)) = s^*_i(y) - s^*_j(y)$ must sum to zero around every closed loop of models:
$
  r^*_(i j)(y) + r^*_(j k)(y) + r^*_(k i)(y) = 0.
$
Rather than enforcing this identity implicitly through a single $K$-way logit vector, we estimate pairwise log-Bayes factors on a 2-edge-connected graph $G = (V, E)$ with an in-distribution cycle-consistency penalty, reconcile raw edge predictions onto the gradient subspace via discrete Hodge projection @jiang2011statistical, and monitor the orthogonal cycle-space residual (holonomy) $H(y) = norm(C hat(r)(y))_2$ as a self-auditing OOD diagnostic.

This paper develops and empirically evaluates three core components of this framework:
1. *Cycle-regularized pairwise graphs and Hodge auditing:* We prove aggregate Euclidean MSE reduction, the complete-graph triangle-holonomy identity, and the necessary and sufficient conditions for 1-sparse single-edge fault identifiability (@thm:hodge), and replicate the $K = 5$ benchmark across five independent training seeds with paired statistical tests.
2. *Sparse $O(K)$ 2-edge-connected scaling and Sherman-Morrison LOEO blame:* Complete graphs $K_K$ require $binom(K, 2)$ edge networks. Borrowing perturbation-graph design from Free Energy Perturbation (FEP), we construct sparse $O(K)$ 2-edge-connected graphs via Kruskal minimum spanning trees augmented with cycle chords, reconcile edges via weighted Graph Laplacian least squares, and localize per-edge faults via Sherman-Morrison leave-one-edge-out (LOEO) blame scores (@prop:sparse-loeo), demonstrating a `2.34x` wall-time speedup at $K = 12$ with `99.9%` per-edge fault localization.
3. *Closing the $ker(C) = op("im")(B)$ coherent-shift blind spot:* Any coherent shift $delta r = B b$ on the candidate graph leaves $H(y)$ unchanged ($C B b = 0$). We attach a broad-reference anchor vertex $M_0$ connected to all $K$ candidate models, prove a closed-form lower bound on anchored holonomy for arbitrary non-constant candidate shifts (@prop:anchor), and verify empirically that anchoring raises coherent-shift detection from chance (`0.500`) to `0.895 ± 0.016` AUROC.

Section 2 reviews related work. Section 3 develops the mathematical framework, sparse graph scaling, broad-reference anchoring, and production Rust numerical hardening. Section 4 reports five-seed experiments at $K = 5$ and $K = 12$. Section 5 discusses limitations and integration into broader amortized workflows, and Section 6 concludes.

= Related Work

*Amortized Bayesian model comparison and OOD detection.* Amortized model selection frames posterior model probability estimation as supervised classification over simulated datasets @radev2021amortized @radev2020bayesflow @radev2023bayesflow @bayesflow2026release, while neural ratio estimation (NRE) @hermans2020likelihood estimates likelihood-to-evidence ratios via binary cross-entropy. Under model misspecification @frazier2020model @ward2022robust @hermans2022trust, Evidential Deep Learning @sensoy2018evidential replaces Softmax logits with Dirichlet concentration parameters to expose epistemic vacuity, and Summary-MMD @schmitt2023detecting compares learned summary embeddings of $y_"obs"$ against an in-distribution reference bank. Our pairwise Hodge graph complements embedding-space detectors by auditing algebraic transitivity across independent edge classifiers, and can be paired with Summary-MMD in a hybrid score.

*Combinatorial Hodge theory and cycle-closure graphs.* @jiang2011statistical introduced combinatorial Hodge decomposition to separate pairwise comparison data into a globally consistent gradient component and a locally inconsistent curl component. In computational chemistry, Free Energy Perturbation (FEP) calculations arrange candidate ligands into sparse 2-edge-connected perturbation graphs and use thermodynamic cycle-closure residuals to detect unconverged edges and refine free-energy differences via weighted least squares. We adapt both ideas to amortized Bayesian model comparison: training neural pairwise log-Bayes-factor networks with a cycle-space penalty, scaling to larger $K$ via Kruskal MST plus cycle-chord graphs, and connecting the 1-sparse matched filter to weighted Sherman-Morrison LOEO blame.

= Methodology and Theoretical Analysis

== Cycle-Regularized Pairwise Log-Bayes-Factor Graphs

Let ${M_1, dots, M_K}$ be $K$ candidate models with true log marginal likelihoods $s^*(y) in RR^K$, $s^*_k(y) = log p(y | M_k)$, and let $G = (V, E)$ be a connected, 2-edge-connected simple graph on $V = {1, dots, K}$. Let $B in RR^(|E| times K)$ denote the signed incidence matrix with $B_(e, i) = +1$ and $B_(e, j) = -1$ for each canonical edge $e = (i, j) in E$ ($i < j$). The true pairwise log-Bayes-factor vector $r^*(y) in RR^(|E|)$ satisfies
$
  r^*_(i j)(y) = log (p(y | M_i)) / (p(y | M_j)) = (B s^*(y))_(i j),
$
so $r^*(y) in op("im")(B)$ for every $y$.

We parameterize $|E|$ compact pairwise binary classifiers $hat(r)_e(y)$ (each an independent MLP mapping summary features $phi(y)$ to a scalar log-odds estimate). Under equal model priors $P(M_k) = 1/K$, the Bayes-optimal logit of binary cross-entropy between $M_i$ and $M_j$ equals $r^*_(i j)(y)$. We train all $|E|$ edge networks jointly on in-distribution simulations $(y, m) tilde p_"ID"$ using active-edge mean binary cross-entropy plus an algebraic cycle-consistency penalty (using no OOD training data):
$
  cal(L)_"cyc" = EE_((y, m) tilde p_"ID") [ 1 / (|E_m|) sum_(e=(i,j) in E_m) op("BCE")(hat(r)_e(y), ind(m = i)) + lambda_"cyc" norm(C hat(r)(y))_2^2 ],
$ <eq:l4-loss>
where $E_m := {e = (i, j) in E : m in {i, j}}$ is the set of edges incident to model $m$ and $C = I_(|E|) - B L^+ B^top$ is the orthogonal projector onto the cycle space $ker(B^top)$ (with graph Laplacian $L = B^top B$ and Moore-Penrose pseudoinverse $L^+$). Without $lambda_"cyc" > 0$, an off-target edge $(j, k)$ receives $M_i$-generated data ($i in.not {j, k}$) as unseen inputs and emits noisy logits that inflate in-distribution holonomy. Setting $lambda_"cyc" = 0.025$ pulls in-distribution edge vectors into $op("im")(B)$ while leaving out-of-distribution extrapolations unconstrained across independent edge networks.

At test time, discrete Hodge projection reconciles raw edge predictions $hat(r)(y)$ into zero-sum-centered log-evidence potentials $hat(s)(y) = L^+ B^top hat(r)(y)$ and posterior model probabilities $hat(P)(M_k | y) = op("softmax")(hat(s)(y) + log pi)$ for arbitrary prior log-odds $log pi_k = log P(M_k)$. The cycle-space residual norm $H(y) = norm(C hat(r)(y))_2$ provides an OOD score requiring no extra simulations, and can also be normalized as $H_"rel"(y) = H(y) / (norm(hat(r)(y))_2 + 1)$ or combined with Summary-MMD into a standardized hybrid score $H_"hyb"(y) = z(H(y)) + z("MMD"(y))$ fitted on a disjoint reference split.

== Discrete Hodge Decomposition and 1-Sparse Fault Identifiability

#thm(title: "Discrete Hodge Variance Reduction, Triangle Identity, Vector Kernel, and Fault Localization", <thm:hodge>)[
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
  For (1), $P_"grad"$ is symmetric idempotent with range $op("im")(B)$ and null space $ker(B^top)$, so $C = I - P_"grad"$ projects orthogonally onto $ker(B^top)$. Because $r^*(y) in op("im")(B)$, $C r^*(y) = 0$ and $hat(r)_"grad"(y) - r^*(y) = P_"grad"(hat(r)(y) - r^*(y)) perp C hat(r)(y)$, giving @eq:pythagorean by Pythagoras.

  For (2), let $D in RR^(binom(K, 3) times binom(K, 2))$ be the triangle curl matrix with $(D r)_(i j k) = r_(i j) + r_(j k) - r_(i k)$. Each edge participates in $K - 2$ triangles, two edges sharing a vertex share one triangle with opposite compatible orientation, and disjoint edges share zero triangles, yielding $D^top D = K I_(|E|) - B B^top$. On $K_K$, $L = K I_K - bold(1) bold(1)^top$ has $L^+ = K^(-1)(I_K - K^(-1) bold(1) bold(1)^top)$ and $P_"grad" = K^(-1) B B^top$, so $D^top D = K C$ and $norm(D hat(r))_2^2 = K norm(C hat(r))_2^2$.

  For (3), $C(hat(r) + delta r) = C hat(r) <==> C delta r = 0 <==> delta r in op("im")(B)$. An edge $e^*$ lies on a cycle iff $bold(e)_(e^*) in.not op("im")(B)$, i.e., $C_( :, e^*) != 0$, which holds for all edges iff $G$ is 2-edge-connected. Since $C^top C = C$, $chevron.l C hat(r), C_( :, e) chevron.r = (C hat(r))_e$ and $norm(C_( :, e))_2^2 = C_(e, e)$. For $C hat(r) = Delta C_( :, e^*)$, Cauchy-Schwarz gives $S_e(y) <= Delta^2 C_(e^*, e^*) = S_(e^*)(y)$, with strict inequality for all $e != e^*$ iff $C_( :, e)$ and $C_( :, e^*)$ are non-collinear. On $K_K$ ($K >= 4$), $C_(e, e) = 1 - 2/K$ and $|C_(e, e')| in {0, 1/K}$, so the maximum off-diagonal cosine similarity is $1 / (K - 2) < 1$. On $K_3$, $op("rank")(C) = 1$ and all three columns are collinear, yielding tied scores $(1/3, 1/3, 1/3)$.
]

Note that @thm:hodge does not prove that an arbitrary OOD input produces nonzero holonomy; it characterizes the algebraic structure of $C hat(r)(y)$ when edge classifiers extrapolate inconsistently, and exposes the exact kernel $ker(C) = op("im")(B)$.

== Sparse $O(K)$ 2-Edge-Connected Graphs and Sherman-Morrison LOEO Blame

Complete graphs $K_K$ require $binom(K, 2)$ edge networks, scaling quadratically with $K$. To retain 2-edge-connectivity and 1-sparse fault identifiability at $O(K)$ cost, we construct a sparse graph $G_"sp" = (V, E_"sp")$ from a symmetric pairwise model-distance matrix $D_(i j)$ (computed in summary-feature space via Bhattacharyya distance on a held-out reference split):
1. *Kruskal MST:* Connect all $K$ models with $K - 1$ minimum-cost tree edges.
2. *Pass A (2-edge-connectivity):* Greedily add the lowest-cost short chords $(u, v)$ maximizing uncovered tree edges divided by $1 + D_(u v) + 0.15 dot "len"("path"(u, v))$ until every tree edge lies in at least one cycle.
3. *Pass B (overlapping cycles):* Add extra low-cost chords up to $ceil(0.65 K)$ total chords so cycles overlap across models.
4. *Pass C (identifiability guarantee for $K >= 4$):* While any two edges have collinear cycle-projector columns ($|chevron.l C_( :, e), C_( :, e') chevron.r| / (norm(C_( :, e))_2 norm(C_( :, e'))_2) >= 1 - 10^(-9)$), add the lowest-cost chord that reduces the number of ambiguous column pairs.

On heteroscedastic or sparse graphs where edges have unequal reliability, we replace unweighted Hodge projection with weighted Graph Laplacian least squares: given positive edge variance estimates $hat(v)_e > 0$ and precision weights $w_e = 1 / hat(v)_e$, $W = op("diag")(w)$, solve
$
  hat(s)_W(y) = L_W^+ B^top W hat(r)(y), quad L_W = B^top W B, quad epsilon(y) = hat(r)(y) - B hat(s)_W(y),
$ <eq:weighted-laplacian>
with global weighted cycle statistic $Q_"cycle"(y) = sum_(e in E) w_e epsilon_e(y)^2$. In simulation-based settings without ground-truth $log Z$, we estimate $hat(v)_e$ directly from held-out validation cycle residuals via $hat(v)_e = op("Var")_"val"((C hat(r))_e) / C_(e, e)$.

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

Once the highest-blame edge $hat(e) = op("argmax")_e t_e^"blame"(y)$ is localized, dropping $hat(e)$ and re-projecting on $G \\ {hat(e)}$ (which remains connected because $G$ is 2-edge-connected) recovers uncorrupted model probabilities.

== Closing the $ker(C) = op("im")(B)$ Blind Spot via Broad-Reference Anchoring ($M_0$)

By @thm:hodge(3), any coherent vertex-potential shift $delta r_E = B b$ on the candidate graph $G = (V, E)$ satisfies $C delta r_E = 0$. If an adversary or systematic bias shifts all edges incident to model $M_1$ by $+alpha$ nats at fixed inputs $y$, both unanchored holonomy $H(y)$ and Summary-MMD remain invariant while classification accuracy collapses.

We close this candidate-graph blind spot by augmenting $G = (V, E)$ with a *broad-reference anchor vertex* $M_0$ representing a broad predictive reference distribution $p_0(y)$ (for example, a mixture of heavy-tailed Student-$t_3$ trajectories and random smooth curves covering the data domain, using no target OOD samples). We connect every candidate model $k in {1, dots, K}$ to $M_0$ via an anchor edge $e_(k, 0) = (k, 0)$ carrying an independently trained binary classifier $hat(r)_(k, 0)(y) approx log(p(y | M_k) / p_0(y))$ with weight $w_0 > 0$. Let $G_"anc" = (V union {0}, E union E_"anc")$ denote the augmented graph with edge weight matrix $W_"anc" = op("diag")(bold(1)_(|E|), w_0 bold(1)_K)$ and anchored cycle residual norm
$
  H_"anc"(y) = norm(W_"anc"^(1/2) (hat(r)_"aug"(y) - B_"anc" hat(s)_"anc"(y)))_2.
$

#prop(title: "Anchored Holonomy Closes the Candidate-Graph Gradient Kernel", <prop:anchor>)[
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

For example, on $K_5$ ($w_0 = 1$) with $b = [5, 0, 0, 0, 0]^top$, $norm(bar(b))_2^2 = 20$ and $norm(B b)_2^2 = 100$, giving $norm(C_"anc" delta r_"aug")_2 = sqrt(100 / 6) approx 4.0825$ nats—replacing machine-zero $10^(-15)$ with a large deterministic signal. Note the scope boundary: a joint adversary that corrupts *both* candidate edges and anchor edges coherently via $delta r_"aug" = B_"anc" tilde(b)$ remains in $ker(C_"anc")$; anchoring closes the candidate-graph kernel by tying candidate potentials to an external predictive reference.

== Implementation Remark: Numerical Hardening in Production Rust

When deploying Hodge model comparison and auxiliary summary-space OOD diagnostics in production numerical libraries (as implemented in the Rust `numenomics-algo` crate, `aegis_abi.rs`), extreme OOD inputs can trigger IEEE-754 floating-point overflow or catastrophic cancellation before a detector flags the observation. Three numerical hardening guards prevent silent misbehavior:

1. *Shewchuk-expansion `shifted_logit_diff` inside `softmax_with_prior`:* Computing $op("softmax")(hat(s) + log pi)$ by naively forming $s_i + log pi_i$ overflows when potentials and prior log-odds have magnitude $> 10^(308)$ or cancels catastrophically when large opposite-signed terms nearly cancel. Instead, we evaluate pairwise shifted differences $(s_i + log pi_i) - (s_"best" + log pi_"best")$ via Shewchuk's `grow_expansion` @shewchuk1997adaptive over the four signed terms $[s_i, log pi_i, -s_"best", -log pi_"best"]$ using exact error-free `two_sum` steps, scaling by exact powers of two (`0.125` / `8.0`) whenever `max_abs > 1e300` to eliminate intermediate overflow before exponentiation.
2. *`diff_scale`-normalized `summary_mahalanobis`:* Extreme scale-shifted inputs can overflow the quadratic form $(y_"obs" - mu)^top Sigma^(-1) (y_"obs" - mu)$ when squaring raw residuals. We extract $d_"scale" = max_j |y_("obs", j) - mu_j|$ (returning $+infinity$ immediately if non-finite and `0.0` if zero), divide the residual vector by $d_"scale"$, solve the stabilized Cholesky triangular system (or diagonal variance fallback) on the unit-scaled residual, and multiply the resulting norm by $d_"scale"$.
3. *Non-fallback `ood_score = +inf` on overflow:* When combining unbounded diagnostics (Mahalanobis distance, energy distance) with bounded RBF Summary-MMD, an implementation must never fall back to bounded RBF MMD if Mahalanobis or energy distance overflows or returns an error. On any non-finite or failed summary diagnostic, `ood_score` is set unconditionally to $+infinity$ so extreme OOD inputs are always flagged.

= Experimental Evaluation

We evaluate our framework across three experimental pillars implemented in JAX (`0.12.1`) and `optax` (`0.2.9`), running five independent training seeds per experiment and reporting mean $plus.minus$ SD alongside paired two-sided $t$-tests across seeds. All operating thresholds use empirical exchangeable 95th-percentile order-statistic cutoffs calibrated on a disjoint stratified validation split, with Hybrid standardization scales fitted on a separate disjoint reference split.

== Multi-Seed $K = 5$ Model-Comparison and OOD Benchmark

We evaluate $K = 5$ time-series regression models ($N = 40$ points on $x in [-1, 1]$): $M_1$ Linear Gaussian, $M_2$ Quadratic Gaussian, $M_3$ Sinusoidal Gaussian (256-point Gauss-Legendre over $omega in [pi, 3 pi]$), $M_4$ Linear Student-$t_(2.5)$ (32,768-draw unclipped $t_8$ importance sampling, mean MCSE `0.022`), and $M_5$ Stationary AR(1) Gaussian (256-point GL over $rho in [0.25, 0.95]$). Each seed trains on `25,000` ID simulations (`5,000`/model), calibrates on disjoint stratified `val_ref` (`200`/model) and `val_cal` (`300`/model), and evaluates on `200` test datasets per condition:
- *Condition A (ID Clean):* 40 datasets per model (`200` total; exact Bayes Oracle accuracy `74.5%`).
- *Condition B (Unmodeled $M_6$):* Step function plus sinusoidal chirp (`200` datasets).
- *Condition C (Scale/Location Shift):* $4.5 y_0 plus.minus 6$ from random base models (`200` datasets).
- *Condition D (Single-Edge Faults):* Synthetic $plus.minus Normal(5, 1)$ corruption injected on each of the 10 edges.

Parameter counts are matched across standalone models (`30,565` for Softmax and Evidential; `29,890` for the 10 pairwise edge networks). Anchored Holonomy adds 5 anchor edge networks (`44,835` total parameters, trained against 5,000 broad-reference $M_0$ draws with no OOD exposure), and Hybrid (`H + MMD`) combines both the pairwise graph and Softmax embedding (`60,455` total parameters).

#figure(
  image("../results/figures/fig_l4_k5_multiseed_and_anchor.svg", width: 98%),
  caption: [Five-seed $K = 5$ evaluation (mean $plus.minus$ SD, 200 test datasets/condition). (A) OOD detection ROC-AUC on Unmodeled $M_6$ and 4.5x Scale/Location Shift across seven detectors. (B) Closing the $ker(C) = op("im")(B)$ coherent-shift blind spot (Condition E): unanchored $H(y)$ stays at chance (`0.500`, `max |Delta H| ~ 1e-15`), whereas $M_0$-anchored $H_"anc"$ rises monotonically to `0.895 ± 0.016` AUROC alongside exact theoretical $Delta H_"anc"$ (@prop:anchor).],
) <fig:k5>

#figure(
  include "../results/tables/tab_l4_k5_multiseed.typ",
  caption: [Five-seed $K = 5$ OOD benchmark (mean $plus.minus$ SD, 200 datasets/condition). Standalone parameter counts are ~30k; Anchored $H_"anc"$ uses 44.8k; Hybrid (`H + MMD`) uses 60.5k. All thresholds use disjoint stratified 95th-percentile order-statistic cutoffs.],
) <tab:k5>

@fig:k5 A and @tab:k5 establish four multi-seed findings:
1. *In-distribution accuracy, calibration, and Hodge MSE reduction (Condition A).* Across 5 seeds (Oracle `74.5%`), ID accuracies are statistically comparable across methods: Softmax `64.1 ± 2.7%` (Brier `0.476 ± 0.034`), Evidential `65.3 ± 1.2%` (`0.472 ± 0.009`), Cycle-Reg. Hodge `62.8 ± 1.4%` (`0.442 ± 0.008`; paired vs. Softmax: accuracy $Delta = -1.3$ pp, $p = 0.436$; Brier $Delta = -0.034$, $p = 0.141$), and Anchored Hodge `63.4 ± 0.7%` (`0.438 ± 0.008`). As guaranteed by @thm:hodge(1), Hodge projection reduces unclipped pairwise log-BF MSE on every seed (`13.111 ± 0.144 -> 13.056 ± 0.141`, `-0.42 ± 0.03%`).
2. *Confidence inversion on unmodeled $M_6$ (Condition B).* Both $K$-way baselines invert uncertainty on $M_6$: Softmax Entropy yields `AUC = 0.050 ± 0.025` (`0.0%` flagged, `98.1 ± 4.0%` unflagged $>95\%$ confidence) and Evidential Vacuity yields `AUC = 0.099 ± 0.062` (`0.0%` flagged, `8.6 ± 7.5%` unflagged $>95\%$). Summary-MMD (`0.989 ± 0.006`, `1.2 ± 1.4%` unflagged $>95\%$), Hybrid (`0.989 ± 0.005`, `0.8 ± 1.5%`; paired vs. MMD $p = 0.626$), and Anchored Holonomy (`0.992 ± 0.003`, `1.3 ± 1.9%`) achieve the strongest $M_6$ detection, while standalone Cycle-Reg. Holonomy reaches `0.972 ± 0.007` (`4.8 ± 3.6%` unflagged $>95\%$).
3. *Cycle-regularized holonomy leads on scale/location shift (Condition C).* On Condition C, Softmax (`0.420 ± 0.031`, `33.8 ± 3.6%` unflagged $>95\%$) and Evidential (`0.527 ± 0.037`, `5.3 ± 1.2%`) fail to separate shifted data, and Summary-MMD drops to `0.892 ± 0.038` (`32.9 ± 6.9%` flagged, `14.0 ± 2.0%` unflagged $>95\%$). Standalone Cycle-Reg. Holonomy achieves the highest Shift AUROC (`0.957 ± 0.004`), highest flag rate (`74.1 ± 2.8%`), and lowest unflagged $>95\%$ confidence (`1.5 ± 0.8%`), significantly outperforming both Summary-MMD (paired $Delta"AUC" = +0.065$, $t = 3.59$, $p = 0.023$) and unregularized Pairwise Raw (`0.914 ± 0.014`, paired $Delta"AUC" = +0.043$, $t = 7.33$, $p = 0.0018$). Hybrid (`0.952 ± 0.010`, `62.8 ± 5.3%` flagged) trades off 11.3 pp flag rate on Shift to gain 14.2 pp on $M_6$.
4. *Single-edge fault localization (Condition D).* Across all 10 edges and 5 seeds, cycle holonomy detects injected single-edge faults with `AUROC = 0.9989 ± 0.0006`, localizes the faulty edge on `99.8 ± 0.1%` of individual datasets (`100.0%` batch accuracy on all 5 seeds), and recovers ID accuracy from `60.7 ± 0.7%` back to `62.8 ± 1.1%` upon dropping the localized edge.

== Closing the Coherent Gradient-Subspace Blind Spot (Condition E)

To test @prop:anchor empirically, we inject coherent candidate-graph shifts $delta r_E = B [alpha, 0, 0, 0, 0]^top$ for $alpha in {1, 2, 3, 5}$ on the 200 Condition A datasets while holding inputs, embeddings, and $M_0$ anchor edges fixed.

#figure(
  include "../results/tables/tab_l4_cond_e_anchored.typ",
  caption: [Condition E coherent gradient-subspace shift sweep ($delta r_E = B[alpha, 0, 0, 0, 0]^top$, 5 seeds at $K = 5$). Unanchored holonomy $H(y)$ is algebraically blind (`max |Delta H| <= 1.47e-15`, `AUC = 0.500`), whereas broad-reference $M_0$-anchored holonomy $H_"anc"$ detects the shift monotonically in $alpha$ and partially dampens accuracy degradation.],
) <tab:conde>

@fig:k5 B and @tab:conde confirm @prop:anchor:
- Unanchored $H(y)$ exhibits `max |Delta H| <= 1.47e-15` (floating-point zero) and `AUROC = 0.500 ± 0.000` at every $alpha$, while unanchored accuracy drops from `62.8%` to `39.2%` at $alpha = 5$. Summary-MMD is likewise invariant (`Delta"MMD" = 0`, `AUROC = 0.500`).
- Anchored holonomy $H_"anc"$ ($M_0$) tracks the exact theoretical shift $Delta H_"anc" = sqrt(K / (K+1)) norm(bar(b))_2 in {0.816, 1.633, 2.449, 4.082}$ nats, lifting AUROC monotonically from `0.535 ± 0.014` ($alpha = 1$) to `0.895 ± 0.016` ($alpha = 5$, paired $t = 53.7$, $p = 7.2 times 10^(-7)$ vs. unanchored).
- At $alpha = 5$, the empirical 95th-percentile flag rate reaches `21.0 ± 6.1%` (vs. `4.7%` ID FPR). Because the five anchor edges $hat(r)_(k, 0)$ are trained independently without cycle regularization against $E$, their baseline ID variance raises the 95th-percentile cutoff relative to candidate-only holonomy; joint anchor-cycle regularization is a natural direction for sharper operating-point recall.

== Scaling to $K = 12$: Sparse 2-Edge-Connected Graphs and Sherman-Morrison LOEO Blame

We next scale to $K = 12$ distinct time-series regression models on $x in [-1, 1]$ ($N = 40$) with closed-form conjugate Normal-Inverse-Gamma marginal likelihoods: Constant, Linear, Quadratic, Cubic, Low/Mid/High-frequency Sinusoids, Step, Piecewise-Linear Hinge, Exponential Trend, Stationary AR(1) ($rho = 0.75$), and Damped Cosine (exact Bayes Oracle ID accuracy `54.2%` across 240 ID test datasets). OOD suites comprise 240 unmodeled $M_(13)$ (sawtooth + high-frequency chirp) datasets and 240 scale/location-shifted ($4.5 y_0 plus.minus 6$) datasets.

Using pairwise Bhattacharyya distances on `val_ref`, our Kruskal MST + Pass A/B/C chord builder produces a sparse 2-edge-connected, 1-sparse-identifiable graph with `25` edges (`11` MST edges + `14` chords, `14` fundamental cycles) versus `66` edges for dense $K_(12)$—a `2.64x` reduction in edges and parameters (`74,725` vs. `197,274`). We estimate edge variances $hat(v)_e = op("Var")_"val"((C hat(r))_e) / C_(e, e)$ on `val_cal` with zero ground-truth $log Z$ and evaluate weighted Graph Laplacian reconciliation plus Sherman-Morrison LOEO blame @eq:sm-loeo across 5 independent seeds.

#figure(
  image("../results/figures/fig_l4_k12_sparse_scaling.svg", width: 98%),
  caption: [Five-seed $K = 12$ scaling study (mean $plus.minus$ SD, 240 datasets/condition). (A) Training wall time: Sparse 2-edge-connected $O(K)$ (25 edges, 75k params) trains `2.34x` faster than Dense $K_(12)$ (66 edges, 197k params). (B) Sparse 2-EC matches Dense $K_(12)$ on ID accuracy, Shift OOD AUROC, and Sherman-Morrison LOEO single-edge fault localization (`99.9%` vs. `100.0%`), with a modest trade-off on unmodeled $M_(13)$ AUROC.],
) <fig:k12>

#figure(
  include "../results/tables/tab_l4_k12_sparse_vs_dense.typ",
  caption: [Five-seed $K = 12$ comparison of Softmax, Dense $K_(12)$ Hodge, and Sparse 2-edge-connected $O(K)$ Hodge (mean $plus.minus$ SD). Weighted Graph Laplacian ID accuracy and Sherman-Morrison LOEO per-dataset fault localization accuracy (`SM-W`) are reported across all $|E|$ edges.],
) <tab:k12>

@fig:k12 and @tab:k12 show four scaling results:
1. *Wall-time and parameter scaling.* Sparse 2-EC cuts edge count and parameters by `2.64x` (`66 -> 25` edges; `197,274 -> 74,725` parameters) and reduces training wall time by `2.34 ± 0.25x` (`35.81 ± 2.23 s -> 15.42 ± 1.81 s`).
2. *Matched ID accuracy and improved calibration.* Both pairwise graphs outperform Softmax (`48.8 ± 1.0%` acc) on ID accuracy, and Sparse 2-EC (`50.8 ± 0.8%` acc, Brier `0.606 ± 0.005`) is statistically indistinguishable in accuracy from Dense $K_(12)$ (`51.0 ± 0.8%`, paired $p = 0.803$) while achieving lower Brier score (`0.606` vs. `0.622`).
3. *OOD detection trade-off at $K = 12$.* Softmax fails on both $M_(13)$ (`0.217 ± 0.036`) and Shift (`0.411 ± 0.018`). On Shift, Sparse 2-EC matches Dense $K_(12)$ (`0.966 ± 0.004` vs. `0.969 ± 0.001`; weighted $Q_"cycle"$ reaches `0.970 ± 0.003` vs. `0.970 ± 0.001`, flagging `78.2%` vs. `78.7%`). On unmodeled $M_(13)$, Dense $K_(12)$ achieves higher mean AUROC (`0.858 ± 0.027` vs. `0.785 ± 0.085`, paired $p = 0.085$), reflecting the larger number of independent cycles available to expose shape mismatch.
4. *Sherman-Morrison LOEO blame localization.* Across all 25 edges of the sparse graph, weighted Sherman-Morrison LOEO blame achieves `0.9991 ± 0.0004` fault detection AUROC, `99.9 ± 0.1%` per-dataset top-1 fault localization accuracy, and `100.0%` (`25/25`) batch-level localization accuracy on all 5 seeds—matching Dense $K_(12)$ (`100.0%` per-dataset, `100.0%` batch) while recovering corrupted ID accuracy from `47.4 ± 0.8%` back to `50.8 ± 0.9%`.

= Discussion, Limitations, and Workflow Integration

Four limitations define the scope of our method:
1. *No universal algebraic OOD guarantee.* @thm:hodge characterizes cycle residuals when edge networks extrapolate inconsistently, but does not prove that every OOD mechanism induces nonzero holonomy; pairing $H(y)$ with embedding-space Summary-MMD or broad-reference anchoring $M_0$ mitigates blind spots at modest extra parameter cost.
2. *Anchor-edge calibration variance and joint coherent shifts.* Independently trained $M_0$ anchor edges detect coherent candidate-graph shifts (`AUROC = 0.895` at $alpha = 5$), but their higher baseline variance limits the 95th-percentile flag rate (`21.0%`), and a joint shift $delta r_"aug" = B_"anc" tilde(b)$ that corrupts both candidate and anchor edges simultaneously remains in $ker(C_"anc")$.
3. *Sparse vs. dense unmodeled-mechanism recall.* At $K = 12$, cutting edges by `2.64x` preserves ID accuracy, Shift AUROC, and `99.9%` fault localization, but introduces higher seed variance on unmodeled $M_(13)$ (`0.785 ± 0.085` vs. `0.858 ± 0.027`).
4. *Synthetic fault model.* Condition D evaluates additive single-edge faults, confirming the algebraic matched-filter and Sherman-Morrison LOEO identities; multi-edge simultaneous faults require sparse-recovery extensions beyond 1-sparse argmax scoring.

#remark(title: "Plugging into a Full Amortized Bayesian Workflow")[
  The cycle-regularized model-comparison graph operates as a modular front-end gate ahead of downstream amortized parameter estimation (such as normalizing flows or flow-matching networks with local importance diagnostics or MCMC escalation). When $H(y_"obs")$ or $H_"anc"(y_"obs")$ flags an observation, practitioners can inspect per-edge Sherman-Morrison blame scores $t_e^"blame"$ before committing to a single model's posterior or escalate to exact marginal-likelihood estimation. An earlier four-layer draft combining this module with prior-disentangled flows and coarsened tempering is archived separately in `manuscript/aegis_full_v1_archive.typ`.
]

= Conclusion

Replacing $K$-way Softmax model-comparison classifiers with cycle-regularized pairwise log-Bayes-factor graphs equips amortized Bayesian model selection with algebraic self-auditing. Across five training seeds at $K = 5$, cycle-regularized holonomy outperforms Softmax, Evidential Dirichlet, unregularized pairwise graphs, and Summary-MMD on scale/location shifts while preserving calibrated probabilities and exact Euclidean MSE reduction. Attaching a broad-reference anchor vertex $M_0$ closes the $ker(C) = op("im")(B)$ coherent-shift blind spot with an exact closed-form guarantee, and sparse $O(K)$ 2-edge-connected graphs paired with weighted Graph Laplacian reconciliation and Sherman-Morrison LOEO blame scale the framework to $K = 12$ at `2.34x` lower training wall time with `99.9%` per-edge fault localization.
