# Theory, Foundations & Reviewer Preemption Notes

Target manuscript: [main.typ](../manuscript/main.typ)
Verified bibliography: [theory_and_reviewer_preemption.bib](theory_and_reviewer_preemption.bib)

---

## 1. Misspecified Bernstein–von Mises & Sandwich Covariance Mismatch

- **Core foundation (`kleijn2012bernstein`, `muller2013risk`):** Under misspecified LAN regularity, the standard posterior ($\eta = 1$) concentrates at the KL projection $\theta^*_{\text{KL}}$ with asymptotic covariance $(n H(\theta^*_{\text{KL}}))^{-1}$, whereas the frequentist sampling covariance of the MLE/M-estimator is the sandwich $n^{-1} H^{-1} J H^{-1}$. Consequently, standard Bayesian credible sets are asymptotically miscalibrated and yield suboptimal frequentist risk (`muller2013risk`).
- **Reviewer objection — "What if $\theta^*_{\text{KL}} \neq \theta_{\text{true}}$?":** Scalar tempering rescales posterior spread around $\theta^*_{\text{KL}}$ and cannot remove asymptotic location bias $b = \theta^*_{\text{KL}} - \theta_{\text{true}}$. Proposition 1(b) and Experiment 4a explicitly prove and demonstrate that joint coverage of $\theta_{\text{true}}$ decays to $0\%$ as $n \to \infty$ (while $\theta^*_{\text{KL}}$ coverage stays near $95\%$). Framing the target explicitly as uncertainty quantification for the KL projection $\theta^*_{\text{KL}}$ (and noting the decision-theoretic risk perspective of `watson2016approximate`) preempts this objection.

## 2. Scalar Temperature Limitation vs. Anisotropic Curvature & Sandwich Warping

- **Why scalar $\eta$ is limited (`takeuchi1976distribution`, `ribatet2012bayesian`, `chandler2007inference`, `shaby2014open`, `pace2011adjusting`):** When $J(\theta^*)$ and $H(\theta^*)$ are non-proportional ($H^{-1/2} J H^{-1/2} = Q \Lambda Q^\top$ with unequal eigenvalues $\lambda_1 \ge \dots \ge \lambda_d$), no single scalar $\eta$ can match the full sandwich matrix. The magnitude adjustment of `ribatet2012bayesian` and our affine-invariant trace $R(\eta) = d^{-1} \operatorname{tr}(\hat{\Sigma}(\eta)^{-1} \hat{\Sigma}_{\text{sand}}(\eta))$ solve $\eta^* = \lambda_{\text{avg}}^{-1} = d / \operatorname{tr}(H^{-1} J)$, matching the expected squared Mahalanobis radius $\mathbb{E}[\chi^2_d]$ (`takeuchi1976distribution`) while leaving directions with $\lambda_j \gg \lambda_{\text{avg}}$ undercovered and $\lambda_j \ll \lambda_{\text{avg}}$ overcovered (Proposition 1(c), Exp. 4b, Epilepsy V4 $+128\%$ width).
- **Why our trace criterion beats `lyddon2019general` and why we do not default to `ribatet2012bayesian` / `muller2013risk` / `shaby2014open` warping:**
  - `lyddon2019general` matches $\operatorname{tr}(H J^{-1} H) / \operatorname{tr}(H)$, which is not affine-invariant and collapses in high dimensions ($5.0\%$ joint coverage at $d = 50$ in Exp. 2).
  - Curvature/sandwich warping (`chandler2007inference`, `ribatet2012bayesian`, `muller2013risk`, `shaby2014open`) fixes linear-Gaussian anisotropy (Exp. 4b: $95.0\%$ noisy / $100.0\%$ joint at $r=8$) at the cost of distorting non-Gaussian posterior geometry and failing when $\hat{\Sigma}_{\text{sand}}$ is noisy or the posterior is skewed/quasi-separated (Exp. 4b small-$n$ Binomial: $83.3\%$ joint for Sandwich-Warp vs. $100.0\%$ for Wishart-debiased MBAR; Exp. 1 R2: $80.0\%$ vs. $95.0\%$).
  - Moreover, the MBAR bridge exposes the entire $\eta$-path and eigenvalue spectrum of $H^{-1/2} J H^{-1/2}$ from a single NUTS pass, allowing practitioners to diagnose anisotropy directly rather than silently warping a skewed posterior.

## 3. Multi-State Biased Sampling, MBAR Connectivity & Asymptotic Normality

- **Biased-sampling foundation (`vardi1985empirical`, `gill1988large`, `kong2003theory`, `tan2004likelihood`, `shirts2008statistically`, `li2023understanding`):** MBAR is the multi-state biased-sampling NPMLE of `vardi1985empirical` and `gill1988large`, cast into Monte Carlo estimating equations by `kong2003theory` and `tan2004likelihood` and free-energy estimation by `shirts2008statistically`.
- **Reviewer objection — "Does MBAR stay identifiable and $O_p(N^{-1/2})$-normal under MCMC draws?":**
  - `gill1988large` proved that connectedness of the overlap graph is necessary and sufficient for identifiability and asymptotic normality of the biased-sampling NPMLE. In our 1D exponential family $\pi_\eta \propto \pi(\theta) \exp(-\eta L(\theta))$, shared support guarantees population connectivity; Appendix B.1 audits finite-sample connectivity via the overlap matrix $O$ and spectral gap $\lambda_2(I - O) > 0$.
  - While `kong2003theory` and `shirts2008statistically` derive the semiparametric Cramér–Rao bound for i.i.d. draws, `li2023understanding` extends MBAR asymptotics to correlated MCMC draws via long-run score covariances (cited in Theorem 1(a)).
  - **Sequential-limit caveat:** Theorem 1 takes $N \to \infty$ (MC draws) before $n \to \infty$ (sample size) so MC error is $o_p(n^{-1})$ before sandwich asymptotics apply; Theorem 2(c) bounds population $\chi^2$ weights via $M = O(\sqrt{d_{\text{eff}}} \log(\eta_M/\eta_1))$, while explicitly noting that finite-$S$ overlap can still fail when $M \exp(G_k)$ is large (multimodal/separated regimes).

## 4. PSIS-LOO High-Leverage Failures & Predictive vs. Calibration Divergence

- **Why single-pass PSIS-LOO fails or errs under outliers (`peruggia1997variability`, `epifani2008case`, `vehtari2017practical`, `paananen2021implicitly`, `vehtari2024pareto`):**
  - `peruggia1997variability` and `epifani2008case` proved that case-deletion importance weights in Bayesian linear models can have infinite variance and fail the CLT when high-leverage observations are present.
  - `vehtari2017practical` and `vehtari2024pareto` formalize $\hat{k} > 0.7$ as the diagnostic threshold for unreliable PSIS-LOO, and `paananen2021implicitly` shows that even moderate $\hat{k}$ regimes can require moment-matching or direct refits for high-leverage points. This directly explains Appendix C.1, where single-pass PSIS-LOO ELPD errors spike on heavy-tailed R1 ($36.19$) and heteroskedastic R2 ($29.60$) despite $\max_i \hat{k}_{\text{LOO},i} < 0.7$ ($0.39$–$0.43$).
- **Predictive LOO vs. calibration (`mclatchie2025predictive`):** `mclatchie2025predictive` analyzes power posteriors from a predictive-performance perspective; as confirmed in Exp. 1–2, predictive LOO drives $\eta$ toward the lower boundary $\eta_{\min} = 0.04$ under overdispersion, which is why Paper 13 reports PSIS-LOO strictly as a separate diagnostic rather than using it to select $\eta$.

## 5. Finite-Sample Inverse-Covariance Bias & Dependence-Robust Meat Limits

- **Wishart debiasing (`hartlap2007your`):** Inverting a sample covariance from $N_{\text{eff}}$ draws introduces an upward bias of $(d + 2)/N_{\text{eff}}$ (`hartlap2007your` for the Gaussian Wishart inverse factor $(N - d - 2)/N$). Using $R_{\text{deb}}$ in Eq. (8) removes the anchor-count drift at $d = 50$ ($M = 6$ vs. $M = 5$ rate ratio drops from $1.069$ to $1.008$), whereas the reciprocal criterion $R_{\text{recip}}$ inverts the noisy sandwich $\hat{J}$ and collapses ($0\%$ joint coverage at $d = 50$). Acknowledging that substituting Kish $N_{\text{eff}}$ ignores MCMC autocorrelation preempts the corresponding referee critique.
- **Dependence-robust meat limits (`cameron2008bootstrap`):** In small-cluster or short-time-series settings (Exp. 1 R3 with $n = 150, \rho_\epsilon = 0.75$: $71.7\%$ joint for HAC vs. $90.0\%$ for moving-block GPC; Exp. 3 Epilepsy with $G = 29$ clusters), CR1 and plug-in HAC estimators suffer finite-sample downward bias and high variance (`cameron2008bootstrap`). Paper 13 explicitly flags this regime as a limitation where moving-block/cluster bootstrap calibration outperforms plug-in sandwich estimators.
