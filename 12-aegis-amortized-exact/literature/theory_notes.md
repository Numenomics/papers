# Theory, Foundations & Reviewer Preemption Notes — Paper 12

Companion notes for [theory_and_reviewer_preemption.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/12-aegis-amortized-exact/literature/theory_and_reviewer_preemption.bib), grounded in [main.typ](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/12-aegis-amortized-exact/manuscript/main.typ) and [references.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/12-aegis-amortized-exact/manuscript/references.bib).

*(Note: `jiang2011statistical` is already present in `manuscript/references.bib`; all other 23 entries in `theory_and_reviewer_preemption.bib` are new verified additions.)*

---

## 1. Theoretical Pillars

### A. Combinatorial Hodge Theory & Graph Laplacian Diagnostics
- **Hodge Decomposition (`jiang2011statistical`, `lim2020hodge`, `hirani2003discrete`):** For a connected graph $G=(V,E)$ with signed incidence matrix $B \in \mathbb{R}^{|E|\times K}$, the 1-cochain space splits orthogonally as $\mathbb{R}^{|E|} = \operatorname{im}(B) \oplus \ker(B^\top)$. True log-Bayes-factors $r^*(y) = B s^*(y)$ are exact 1-cochains ($C r^*(y) = 0$), so any nonzero cycle residual $H(y) = \|C\hat{r}(y)\|_2$ is a direct measure of algebraic inconsistency (1-form curl / holonomy).
- **Effective Resistance & Leverage (`spielman2011graph`, `cook1977detection`, `hoaglin1978hat`):** In the weighted graph Laplacian $L_W = B^\top W B$, the diagonal of the hat matrix $H_{ee} = w_e (B L_W^+ B^\top)_{ee} = w_e R_{\mathrm{eff}}(e)$ equals the normalized effective resistance of edge $e$. By Rayleigh's monotonicity law, $H_{ee} \in (0,1)$ iff $e$ is not a bridge (i.e. $G$ is 2-edge-connected). The Sherman-Morrison LOEO identity $\Delta Q_e = w_e \epsilon_e^2 / (1 - H_{ee})$ in Proposition 1 (`prop:sparse-loeo`) is the exact graph-Laplacian analog of Cook's deletion diagnostic / externally studentized residual (`cook1977detection`, `hoaglin1978hat`).

### B. Paired Comparisons & FEP+ Cycle-Closure Precedents
- **Paired Comparisons (`bradley1952rank`, `luce1959individual`, `hastie1998classification`, `wu2004probability`):** Under Luce's Choice Axiom / Bradley-Terry, pairwise log-odds satisfy transitivity $r_{ij} = s_i - s_j$. Hastie & Tibshirani (1998) and Wu, Lin & Weng (2004) reconcile inconsistent pairwise classifiers $\hat{p}_{ij}$ into multiclass probabilities via KL / Bradley-Terry coupling. Paper 12 differs in two critical ways: (i) it works in **log-Bayes-factor space** with a cycle-consistency training penalty $\lambda_{\mathrm{cyc}} \|C\hat{r}(y)\|_2^2$, and (ii) it exploits the **discarded cycle component** $C\hat{r}(y)$ as an OOD and fault-localization signal rather than treating inconsistency solely as nuisance noise.
- **Free-Energy Perturbation Cycle Closure (`wang2015accurate`, `liu2013lead`, `pitman2023design`, `shirts2008statistically`):** Notice that `main.typ` (line 75) discusses FEP perturbation graphs and thermodynamic cycle-closure residuals *without a citation*. Citing `wang2015accurate` (FEP+ cycle closure), `liu2013lead` (LOMAP sparse perturbation graph construction), and `pitman2023design` (optimal graph scaling vs. edge density) directly grounds the sparse 2-edge-connected graph builder and weighted least-squares reconciliation.

### C. Proper Scoring Rules, Bregman Divergences & Ratio Estimation
- **Proper Scoring Rules & Bregman Duality (`gneiting2007strictly`, `reid2010composite`, `banerjee2005clustering`):** Binary cross-entropy on each edge is a strictly proper composite binary loss whose Bayes-optimal link output is the exact log-odds $r^*_{ij}(y) = \log \frac{p(y|M_i)}{p(y|M_j)}$ (under equal priors). Euclidean MSE on $\hat{r}(y)$ is a Bregman divergence in the **natural parameter** (log-evidence) space, whereas Brier score and log-score are strictly proper scoring rules in **probability** space.
- **Binary vs. Multiclass Neural Ratio Estimation (`cranmer2015approximating`, `miller2022contrastive`):** Pairwise binary classifiers generalize calibrated ratio estimation (`cranmer2015approximating`, `hermans2020likelihood`) to $K$ models without the intractable partition-function bias of naive multiclass NRE-B (`miller2022contrastive`).

### D. Why Multiclass Softmax Hides Cycle Inconsistency & Anchoring
- **Zero Holonomy by Parameterization (`hein2019why`, `hendrycks2017baseline`, `ovadia2019can`):** A $K$-way Softmax head outputs a single potential vector $s(y) \in \mathbb{R}^K$, forcing $r_{ij}(y) = s_i(y) - s_j(y) \in \operatorname{im}(B)$ identically ($C r(y) \equiv 0$). Combined with the well-known overconfidence of ReLU/MLP Softmax heads far from the training manifold (`hein2019why`) and miscalibration under shift (`ovadia2019can`), Softmax entropy fails catastrophically on unseen mechanisms ($M_6$ AUROC $0.050$) and scale shifts. Independent edge networks break this structural lock-in so OOD inputs manifest as non-zero holonomy.
- **Background-Contrastive Likelihood Ratios (`ren2019likelihood`):** Broad-reference anchoring ($M_0$) is the Bayes-factor-graph analog of Ren et al. (2019), who contrast in-distribution likelihoods against a broad background model to detect OOD shifts that preserve relative in-distribution features.

---

## 2. Anticipated Reviewer Objections & Preemptive Responses

1. **"Theorem 1(1) only guarantees Euclidean MSE reduction on log-Bayes factors, not lower Brier score, log-loss, or higher classification accuracy."**
   - *Response:* True—`main.typ` (line 113) explicitly flags this. By `gneiting2007strictly` and `banerjee2005clustering`, squared error in log-odds space is a Bregman divergence in natural-parameter space, whereas accuracy is 0-1 loss and Brier/log-score are proper scoring rules on $\Delta^{K-1}$ after the nonlinear $\operatorname{softmax}$ map. Empirically, on $K=5$ ID data, projection reduces log-Bayes-factor MSE on every seed ($13.111 \to 13.056$) while matching Softmax accuracy ($62.8\%$ vs. $64.1\%$, $p=0.436$) and improving Brier ($0.442$ vs. $0.476$, $p=0.141$).

2. **"Why use $L_2$ Hodge projection instead of $L_1$ HodgeRank (`osting2013statistical`) or robust Huber projection?"**
   - *Response:* $L_1$ HodgeRank (`osting2013statistical`) is more robust to unflagged sparse outliers during aggregation, but it lacks a closed-form orthogonal projector $C$, Pythagorean MSE guarantee (`eq:pythagorean`), and exact Sherman-Morrison LOEO deletion score (`prop:sparse-loeo`). Paper 12 pairs $L_2$ projection with explicit LOEO fault localization + edge deletion, recovering clean accuracy ($60.7\% \to 62.8\%$ at $K=5$; $47.4\% \to 50.8\%$ at $K=12$) on single-edge faults.

3. **"Why not just use Summary-MMD (`schmitt2023detecting`) on a standard Softmax classifier? Why pay for $|E|$ edge networks?"**
   - *Response:* Condition C and Condition B are complementary: Summary-MMD excels on unseen mechanism $M_6$ ($0.989+$ AUROC) but drops to $0.892$ AUROC on scale/location shifts ($14.0\%$ unflagged $>95\%$ confidence), where Cycle-Reg. Holonomy reaches $0.957$ AUROC ($1.5\%$ unflagged $>95\%$). Pairing them in Hybrid (H + MMD) achieves $\ge 0.989$ on $M_6$ and $0.946$ on Shift, while sparse 2-EC graphs keep parameter count $O(K)$ ($2.34\times$ faster training at $K=12$).

4. **"Coherent shifts $\delta r_E = B b$ still fool unanchored holonomy, and $M_0$ anchoring only catches them if $M_0$ edges are uncorrupted."**
   - *Response:* Theorem 1(3) and Proposition 2 (`prop:anchor`) characterize this exact boundary transparently: $\ker(C) = \operatorname{im}(B)$ is an unavoidable algebraic null space of any relative-comparison detector, and joint shifts $\delta r_{\mathrm{aug}} = B_{\mathrm{anc}} \tilde{b}$ remain in $\ker(C_{\mathrm{anc}})$. Anchoring converts coherent candidate-graph shifts into detectable residuals whenever reference edges stay fixed (`ren2019likelihood` background-model assumption), raising Condition E AUROC from $0.500$ to $0.895$ at $\alpha=5$.

5. **"Condition D only tests single-edge faults; real OOD or adversarial corruptions can affect multiple edges simultaneously."**
   - *Response:* `main.typ` (line 286) acknowledges that simultaneous faults can reinforce or cancel in $C\hat{r}(y)$. The 1-sparse matched filter / LOEO score is derived specifically for single-edge identifiability (Theorem 1(3) & Proposition 1); multi-edge faults require iterative greedy deletion or $L_1$ sparse-error recovery (`osting2013statistical`), which is a natural extension.

6. **"Missing citation in `manuscript/main.typ` line 75."**
   - *Actionable manuscript note (for the main author/agent):* Line 75 of `main.typ` discusses FEP perturbation graphs and thermodynamic cycle-closure residuals without a citation—citing `wang2015accurate` (and optionally `liu2013lead`, `pitman2023design`) closes this gap cleanly.
