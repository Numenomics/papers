# Theory, Foundations, and Reviewer Preemption Notes (Paper 16)

Reference notes mapping the mathematical constructions in `manuscript/main.typ` to primary literature and anticipated reviewer objections.

---

## 1. Off-Diagonal Dominance & Antithetic Windowed HMC (ROW-MHMC)

- **Primary sources:** Peskun (1973), Tierney (1998), Frigessi, Hwang & Younes (1992), Suwa & Todo (2010), Neal (1994, 1998, 2004), Shahbaba et al. (2014), Casas, Sanz-Serna & Shaw (2022).
- **Connection to Paper 16:** ROW-MHMC combines palindromic harmonic splitting ($U = U_0 + R$, Shahbaba et al. 2014; Casas et al. 2022) with random-origin windowed Hamiltonian orbits (Neal 1994) and antithetic selection $P_{ij} = w_j(1 - \eta u_i^\top u_j)$ for $\eta \in [0, 1)$.
- **Reviewer preemption:**
  1. *Does $\eta > 0$ give a Peskun–Tierney asymptotic variance ordering?* **No.** Peskun (1973) and Tierney (1998) require entrywise off-diagonal dominance $P_1(x, \mathrm{d}y) \ge P_2(x, \mathrm{d}y)$ for $y \neq x$ across the full Markov kernel. Within a fixed window, $P_{ij} = w_j(1 - \eta u_i^\top u_j)$ strictly lowers the lag-one quadratic form by $\eta \|\sum_i w_i f_i u_i\|^2$ relative to $\eta = 0$, but because $u_i^\top u_j$ can be positive as well as negative and windows are composed with random origins and momentum refreshments, this does **not** establish a general ordering of long-run asymptotic Monte Carlo variance. Paper 16 explicitly states this limitation (Section 3, Appendix A).
  2. *Why random origins instead of a fixed origin?* As shown by the two-point translation counterexample in Section 3 ($\Phi(q,p) = (q+1,p)$, $H=q^2$), a fixed origin breaks detailed balance unless $\Phi$ is an involution preserving energy; uniform origin selection restores balance when forward and backward steps are mutual inverses (Neal 1994).
  3. *Why reversible within-window selection rather than full Suwa–Todo lifting?* Suwa & Todo (2010) and Neal (2004) show non-reversible chains can strictly beat reversible ones, but Paper 16 keeps reversible within-window detailed balance so that composition with momentum reversal remains straightforward to verify in Lean 4.

---

## 2. Conditional Independence, Commutator Rank & Cayley Manifold Optimization (CGTT)

- **Primary sources:** Spantini, Bigoni & Marzouk (2018), Baptista, Morrison, Zahm & Marzouk (2024), Edelman, Arias & Smith (1998), Wen & Yin (2013).
- **Connection to Paper 16:** CGTT seeks an orthogonal frame $[W_a, F] \in O(d)$ with $r$ drivers and $m = d - r$ conditionally independent Gaussian fibers, using the commutator identity $F^\top [H_i, H_j] F = F^\top H_i W_a W_a^\top H_j F - F^\top H_j W_a W_a^\top H_i F$ (rank $\le 2r$) and Levenberg–Marquardt steps with a Cayley retraction (Wen & Yin 2013; Edelman et al. 1998).
- **Reviewer preemption:**
  1. *Global vs. local conditional independence:* Spantini et al. (2018) characterize conditional independence via global vanishing of mixed second derivatives $\partial_i \partial_j \log \pi \equiv 0$, and Baptista et al. (2024) bound conditional mutual information using *integrated* Hessian scores $\mathbb{E}_\pi[(\partial_i \partial_j \log \pi)^2]$. Paper 16's commutator identity is exact under the hypothesis that $F^\top H_k F$ are simultaneously diagonal at the sampled anchors, but small residuals at finitely many anchors cannot certify global conditional independence. Paper 16 preempts this by requiring held-out score/round-trip checks and explicitly noting the gap in Section 2.
  2. *Why Cayley retraction on $O(d)$ instead of unconstrained optimization + QR?* Wen & Yin (2013) show the Cayley transform $(I + \frac{\tau}{2}A)^{-1}(I - \frac{\tau}{2}A)X$ preserves orthogonality exactly at lower cost than matrix exponentials or repeated SVDs, following the Stiefel/orthogonal geometry of Edelman et al. (1998). Greedy rank growth and hub–fiber swaps remain non-convex, so fits at the fallback tolerance $10^{-4}$ are left uncertified.

---

## 3. Frozen Warmup vs. Ongoing Adaptation & Multi-Kernel Mechanics

- **Primary sources:** Roberts & Rosenthal (2007), Andrieu & Thoms (2008), Hoffman & Gelman (2014), Bou-Rabee et al. (2026), Owen & Zhou (2000), Syed et al. (2022), Jacob, O'Leary & Atchadé (2020).
- **Connection to Paper 16:** Warmup fits the proposal, transport map, kernel choice (ROW-MHMC, WALNUTS–NUTS, or multi-chart DEO bridge), and step/mass tuning, then freezes all of them for production.
- **Reviewer preemption:**
  1. *Ergodicity under adaptation:* Ongoing adaptive MCMC requires diminishing adaptation and containment (Roberts & Rosenthal 2007; Andrieu & Thoms 2008), which are notoriously difficult to verify for complex geometric/multi-chart proposals. Freezing after warmup yields a time-homogeneous Markov kernel during production, trading away adaptive recovery for clean invariance guarantees (e.g., WALNUTS–NUTS reversibility and volume preservation, Bou-Rabee et al. 2026; Hoffman & Gelman 2014).
  2. *The cost of freezing:* If warmup fails to discover a mode or misestimates tail/curvature behavior (as seen in the 507D initial run and 16D funnel silent failure), production cannot self-correct.
  3. *Multi-chart bridge & diagnostics:* Defensive chart weighting $w_0 \ge 1/(2(B+1))$ follows Owen & Zhou (2000) to bound importance/residual variance; DEO replica-exchange swaps follow Syed et al. (2022), whose idealized equal-rejection round-trip bound $1/(2+2\Lambda)$ is formalized in Appendix A (while noting it does not automatically bound the full multi-chart continuous sampler); the optional lag-one coupled burn-in check draws on Jacob et al. (2020) without claiming global stationarity of every production kernel.

---

## 4. Split-Reference Risk Estimation & Evaluation Pitfalls

- **Primary sources:** Hoeffding (1948), Gretton et al. (2012), Vehtari et al. (2021), Magnusson et al. (2025).
- **Connection to Paper 16:** Referee v2 estimates MSE via $(Q - A)(Q - B)$ and squared bias across $R \ge 2$ independent runs via the U-statistic $\hat{b}^2_f = \frac{1}{R(R-1)} \sum_{r \neq s} (Q_r - A)(Q_s - B)$, then forms $\text{Bias-ESS}_f = \min(N, v_f / \max(\hat{\mathrm{MSE}}_f, v_f/N))$ and $\text{Bias-ESS} = \min_f \text{Bias-ESS}_f$.
- **Reviewer preemption:**
  1. *U-statistic structure and negative realizations:* Just as the unbiased quadratic MMD U-statistic in Gretton et al. (2012) (built on Hoeffding 1948) removes diagonal sample-variance bias by excluding $r = s$ terms—and can therefore take negative values on finite samples—$(Q - A)(Q - B)$ and $\hat{b}^2_f$ remove reference variance $\mathrm{Var}(A)$ in expectation at the cost of occasional negative estimates.
  2. *Independence and shared bias of split references:* Splitting one reference array into two contiguous halves $(A, B)$ only eliminates $\mathrm{Var}(A)$ if $A$ and $B$ are independent and unbiased ($\mathbb{E}[A]=\mathbb{E}[B]=p$). Correlated MCMC reference draws (cf. Vehtari et al. 2021; Magnusson et al. 2025) or shared numerical bias in Grade B references violate this assumption.
  3. *Non-unbiasedness of Bias-ESS:* Paper 16 explicitly notes that taking ratios, clamping at $v_f/N$ and $N$, and taking $\min_f$ destroys the unbiasedness of $\hat{\mathrm{MSE}}_f$ (Jensen's inequality and order-statistic downward bias).
  4. *Reproducible test keys:* Deriving the 64 bounded functionals from a fixed or plan-derived HMAC-SHA256 key aids reproducibility but exposes the test suite to overfitting if participants inspect the functionals.
