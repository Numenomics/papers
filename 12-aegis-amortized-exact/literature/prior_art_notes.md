# Prior Art & Empirical Baselines — Paper 12 (`12-aegis-amortized-exact`)

**Target Paper:** *Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison*  
**BibTeX File:** [`prior_art_baselines.bib`](./prior_art_baselines.bib) (24 verified entries)

---

## 1. Amortized Bayesian Model Comparison & Evidence Networks

- **Evidential & Jointly Amortized Model Comparison (`radev2021amortized`, `sensoy2018evidential`, `radev2023jana`):** Radev et al. (2021/2023) frame amortized Bayesian model comparison as $K$-way classification with an Evidential Dirichlet head (`sensoy2018evidential`) to expose epistemic vacuity, and `radev2023jana` jointly amortizes model comparison and parameter posterior estimation. Paper 12 directly benchmarks against Softmax and Evidential Dirichlet heads, showing both can produce inverted uncertainty (lower vacuity / higher confidence on unseen $M_6$ and scale shifts than on ID data).
- **Hierarchical & Sensitivity-Aware ABI (`elsemuller2024deep`, `elsemuller2024sensitivity`):** Elsemüller et al. (2024, *Psychological Methods*) extend amortized model comparison to hierarchical models, bypassing bridge sampling bottlenecks. `elsemuller2024sensitivity` (TMLR 2024) uses deep ensembles to detect sensitivity and approximation unreliability under prior/likelihood/data perturbations.
- **Evidence Networks & Reference-Anchored Evidence (`jeffrey2024evidence`, `lehman2026enfr`):** Jeffrey & Wandelt (2024) train neural classifiers with custom proper/leaky parity-odd power (l-POP) losses to directly estimate Bayes factors in an amortized fashion. Lehman et al. (2026, ENFR) extend Evidence Networks by learning Bayes factors against a *flow-matched reference distribution* to recover absolute evidences for model criticism and misspecification detection—closely related in spirit to Paper 12's broad-reference anchor vertex $M_0$ (`@prop:anchor`), though Paper 12 pairs $M_0$ with a 2-edge-connected candidate graph and Hodge cycle-residual auditing rather than flow-matched density estimation.
- **ABC Random Forest Baseline (`pudlo2016reliable`):** Classical likelihood-free model choice via random forests (`abcrf`), reframing model selection as supervised classification over summary statistics.

## 2. Misspecification Detection & Robustness in SBI/ABI

- **Embedding-Space OOD Detection (`schmitt2023detecting`):** Schmitt et al. (2023/2024) detect model misspecification in ABI via Maximum Mean Discrepancy (Summary-MMD) between learned summary embeddings of $y_{\text{obs}}$ and an in-distribution reference bank. Paper 12 benchmarks directly against Summary-MMD (and combines it into the Hybrid $H + \text{MMD}$ score), demonstrating complementary failure modes: Summary-MMD excels on unseen mechanism $M_6$, whereas cycle holonomy $H(y)$ outperforms Summary-MMD on scale/location shifts ($0.957$ vs. $0.892$ AUROC at $K=5$) and catches single-edge faults or shifts that leave embeddings fixed.
- **Robust & Self-Healing SBI (`ward2022robust`, `huang2023learning`, `kelly2024misspecification`, `frazier2020model`):** Frazier et al. (2020) formalize the asymptotic consequences and diagnostics of misspecification in ABC. Ward et al. (2022, RNPE) introduce explicit model criticism and misspecification-aware correction for neural posterior estimation; Huang et al. (2023) regularize summary networks to learn misspecification-robust statistics; Kelly et al. (2024) develop misspecification-robust sequential neural likelihood.

## 3. Density-Ratio / Pairwise Log-Odds Estimation & SBI Trust

- **Calibrated Classifiers & Neural Ratio Estimation (`cranmer2015approximating`, `hermans2020likelihood`):** Cranmer, Pavez & Louppe (2015, CARL) and Hermans, Begy & Louppe (2020, NRE) establish the likelihood-ratio trick for binary classifiers trained with binary cross-entropy to estimate log-likelihood/evidence ratios. Paper 12 applies this binary log-odds formulation to every edge $(i, j)$ of a candidate model graph $G=(V,E)$, coupling the edges via a cycle-space penalty $\lambda_{\text{cyc}} \|C \hat{r}(y)\|_2^2$.
- **Trust Crisis & Balanced NRE (`hermans2022trust`, `delaunoy2022towards`):** Hermans et al. (2022) document systematic overconfidence in neural SBI surrogates ("trust crisis"), motivating conservative/ensembled estimators; Delaunoy et al. (2022, BNRE) add a balancing penalty to NRE to enforce conservative posterior coverage.
- **Pairwise Coupling (`wu2004probability`):** Classical multi-class probability reconciliation from pairwise binary classifier probabilities via linear-system coupling; Paper 12 instead reconciles raw *log-odds* (log Bayes factors) via discrete Hodge / Graph Laplacian least squares $\hat{s} = L_W^+ B^\top W \hat{r}$, preserving exact cycle-space residuals for OOD auditing and Sherman-Morrison LOEO fault localization.

## 4. Bridge Sampling & SMC Evidence Baselines

- **Bridge Sampling (`meng1996simulating`, `gronau2020bridgesampling`):** Meng & Wong (1996) establish optimal bridge-sampling estimators for ratios of normalizing constants (Bayes factors); Gronau et al. (2020) provide the standard `bridgesampling` implementation used as a non-amortized reference baseline when likelihoods are tractable.
- **Sequential Monte Carlo Evidence (`delmoral2006sequential`, `zhou2016toward`):** Del Moral, Doucet & Jasra (2006) introduce general SMC samplers for normalizing constant ratios; Zhou, Johansen & Aston (2016) develop adaptive SMC with thermodynamic integration / path sampling for automatic Bayesian model comparison.

## 5. Combinatorial Hodge Theory & Cycle-Closure Graphs

- **Combinatorial Hodge Decomposition (`jiang2011statistical`):** Jiang et al. (2011) decompose pairwise edge flows into globally consistent gradient components ($\operatorname{im}(B)$) and locally inconsistent curl/cycle components ($\ker(B^\top)$). Paper 12 uses this decomposition both as a training regularizer and as a test-time OOD / fault-localization statistic.
- **Optimal Pairwise Difference Networks (`xu2019optimal`):** Xu (2019, *J. Chem. Inf. Model.*) formalizes optimal measurement network design and cycle-closure weighted least squares for Free Energy Perturbation (FEP) perturbation graphs—the direct methodological precursor to Paper 12's sparse 2-edge-connected $O(K)$ graph construction and weighted Laplacian reconciliation.

---

## Coverage Notes Relative to `manuscript/references.bib`

- **Already present in `manuscript/references.bib`:** `radev2021amortized`, `radev2023jana`, `elsemuller2024sensitivity`, `sensoy2018evidential`, `schmitt2023detecting`, `ward2022robust`, `huang2023learning`, `kelly2024misspecification`, `frazier2020model`, `hermans2020likelihood`, `hermans2022trust`, `delaunoy2022towards`, `jiang2011statistical`.
- **New additions in `prior_art_baselines.bib` (not yet in `manuscript/references.bib`):** `elsemuller2024deep`, `jeffrey2024evidence`, `lehman2026enfr`, `pudlo2016reliable`, `cranmer2015approximating`, `wu2004probability`, `meng1996simulating`, `gronau2020bridgesampling`, `delmoral2006sequential`, `zhou2016toward`, `xu2019optimal`.
