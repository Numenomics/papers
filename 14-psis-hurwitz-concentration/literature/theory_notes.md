# Theory, Foundations, and Reviewer Preemption Notes — Paper 14

Verified primary-source bibliography in [theory_and_reviewer_preemption.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/14-psis-hurwitz-concentration/literature/theory_and_reviewer_preemption.bib) (25 entries, all verified with DOIs/ISBNs/arXiv IDs).

## 1. Theoretical Pillars

1. **Pickands–Balkema–de Haan EVT & Second-Order Regular Variation**
   - Foundations of peaks-over-threshold GPD approximation: `balkema1974residual`, `pickands1975statistical`, `smith1987estimating`, `dehaan2006extreme`, `beirlant2004statistics`.
   - Second-order regular variation and Hall's class: `hall1982simple`, `dehaan1996generalized`.
   - Optimal tail-index estimation rates & minimax bias–variance tradeoff ($M_{\text{opt}}(S) \asymp S^{2\rho/(1+2\rho)}$): `hall1984best`, `hall1985adaptive`, `drees2001minimax`, `drees2004maximum`.

2. **Order-Statistic Spacings & Rényi Representation**
   - `renyi1953theory`, `david2003order`: Conditional on the threshold $u = W_{(S-M)}$, the $M$ upper exceedances are i.i.d. $\text{Pareto}(u, k)$ and the $S - M$ body order statistics are i.i.d. below $u$, while $P = (u/a)^{-1/k} \sim \text{Beta}(M+1, S-M)$. This exact decoupling underpins Theorem 1 (exact Beta-integrated bias), Theorem 2 (exact Beta-integrated variance and Fréchet clipping law), and Theorem 3 (conditional Bernstein + Sanov–Chernoff concentration).

3. **Finite-Sample Concentration of IS / SNIS**
   - `agapiou2017importance`, `sanzalonso2018importance`, `chatterjee2018sample`: Non-asymptotic sample-size requirements for *unsmoothed* IS/SNIS scale with $\chi^2(p \| g)$ or $\exp(\text{KL}(p \| g))$, which diverge when $k \ge 1/2$.
   - `kuzborskij2021confident`: Finite-sample concentration for self-normalized importance weighting in bounded/off-policy settings.
   - `boucheron2013concentration`: Sanov–Chernoff KL bounds and one-sided Bernstein inequalities used in Theorem 3 around $g(u_0)$.

4. **Hurwitz Zeta, Euler–Maclaurin Expansions & Plotting Positions**
   - `apostol1976introduction`, `olver2010nist`: Analytic continuation of $\zeta(s, a)$, the identity $\zeta(k, 1/2) = (2^k - 1)\zeta(k) < 0$ for $k \in (0,1)$, and Euler–Maclaurin remainder bounds for $Q_M(k; \delta) - (1-k)^{-1}$.
   - `hyndman1996sample`: Standardizes the nine plotting-position families $p_j(\delta) = (j - \delta)/M$ (e.g., Hazen $\delta = 1/2$, Weibull $\delta = 0$, Blom $\delta = 3/8$), providing the statistical benchmark against which Paper 14's $k$-dependent zero $\delta^*(k) \in (0, 1/2)$ is contrasted.

5. **Slow-Varying / Multimodal Tail Misspecification & GPD Fitting**
   - `vehtari2024psis`, `zhang2009new`, `zhang2010improving`: Standard PSIS midpoint smoothing, sample-maximum capping, and empirical Bayes GPD fitting.
   - `dhaka2021challenges`: Shows how pre-asymptotic weight-ratio tails in high-dimensional or mode-seeking VI conceal missing posterior mass when $\hat{k}$ appears small, directly explaining why GPD tail fits underestimate missed-mode bias.

## 2. Anticipated Reviewer Objections & Preemptive Responses

1. **"Why doesn't tuning $M$ (Hall–Welsh 1984/1985) already fix PSIS bias?"**
   - *Response:* Hall & Welsh (`hall1984best`, `hall1985adaptive`) and Drees (`drees2001minimax`) optimize $M$ to balance estimation variance against second-order model misspecification in tail-index estimation. For PSIS *expectation* estimation on an exact Pareto tail, Theorem 1 proves that midpoint bias $a(2^k - 1)\zeta(k)S^{k-1}$ is **independent of $M$** (the factors $M \cdot M^{-k} \cdot M^{k-1}$ cancel). Increasing $M$ only reduces uncapped variance for $k > 1/2$, driving $\text{Bias}^2 / \text{MSE} \to 1$. Even in Hall's class (Remark 1), $M$-tuning requires estimating $\rho$ and cannot eliminate the midpoint quadrature bias without shifting $\delta$.

2. **"Theorem 3 concentrates around $g(u_0)$, not the true integral $Z$—how does this compare to Agapiou et al. (2017) and Sanz-Alonso (2018)?"**
   - *Response:* Classical non-asymptotic IS bounds (`agapiou2017importance`, `sanzalonso2018importance`, `chatterjee2018sample`) center on $Z$ and require finite $\chi^2(p \| g)$ (i.e., $k < 1/2$) or $\exp(\text{KL})$ draws. For $k \in (1/2, 1)$ where $\chi^2 = \infty$, raw IS has polynomial tails $\Theta(S^{1-1/k} t^{-1/k})$, whereas Theorem 3 proves PSIS achieves sub-exponential/Gaussian-like concentration around $g(u_0)$. The gap $|g(u_0) - Z| = \Theta(S^{k-1})$ is precisely the deterministic-grid bias removed by $\delta^*(k)$ in Proposition 1.

3. **"Why use a $k$-dependent $\delta^*(k)$ instead of standard plotting positions from Hyndman & Fan (1996)?"**
   - *Response:* The nine quantile definitions in `hyndman1996sample` use fixed $\delta \in [0, 1]$ designed for unbiasedness or median-unbiasedness of *location-scale* order statistics. For heavy-tailed Pareto weights ($k \in (0, 1)$), the Riemann sum $Q_M(k; \delta)$ has a singular Euler–Maclaurin term $\zeta(k, \delta) M^{k-1}$; only the $k$-dependent root $\delta^*(k)$ solving $\zeta(k, \delta^*(k)) = 0$ cancels this leading $S^{k-1}$ bias.

4. **"Theorem 4 uses GPD-MLE asymptotics (Drees et al. 2004), but Algorithm 1 uses Zhang–Stephens (2009) empirical Bayes."**
   - *Response:* Explicitly state (as in Theorem 4(1)) that `drees2004maximum` characterizes the regular local GPD-MLE root under $\sqrt{M}A(S/M) \to \lambda$ and does *not* provide an expectation expansion for the prior-shrunk `zhang2009new` estimator (nor for `zhang2010improving`). The MLE limit explains the sign and mechanism of second-order bias in Student-$t$ and Hall-class ratios, while Experiment 3/4 verify the fitted Zhang–Stephens behavior empirically.

5. **"When can GPD tail fitting fail completely (slowly varying tails, $\rho \to 0$, or missed modes)?"**
   - *Response:* Cite `dhaka2021challenges` and `vehtari2024psis`: GPD diagnostics only see the $M$ largest *observed* weights. If the proposal misses a mode or if the log-density ratio has slowly varying curvature ($\rho \to 0$, or shifted Gaussian ratios where $k_{\text{eff}}(w)$ drifts as $O((\log w)^{-1/2})$ in Theorem 4(2)), $\hat{k}$ can remain below $0.7$ (e.g., $84.9\%$–$93.6\%$ false-safe rate on Student-$t$ at $k=0.70$, and pilot $\hat{k} \in [0.419, 0.585]$ in Experiment 4). Thus $\hat{k} < 0.7$ is a necessary local check, never a global guarantee against missed modes.
