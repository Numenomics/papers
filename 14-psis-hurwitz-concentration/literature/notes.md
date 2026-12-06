# Literature Review Notes: Finite-Sample Theory and Debiasing of PSIS

## 1. Importance Sampling Concentration and Sample-Size Requirements
- **Chatterjee & Diaconis (2018)** (*Ann. Appl. Probab.* 28(2):1099-1135) established that the sample size required for unsmoothed importance sampling (IS) to concentrate scales as $\exp(D_{\mathrm{KL}}(p \| g))$, revealing a sharp threshold around $\log S \approx D_{\mathrm{KL}}(p \| g)$ and analyzing failure modes via truncation and $L_1$ error.
- **Agapiou, Papaspiliopoulos, Sanz-Alonso & Stuart (2017)** (*Statist. Sci.* 32(3):405-431) and **Sanz-Alonso (2018)** (*SIAM/ASA JUQ* 6(2):867-879) linked IS accuracy to $\chi^2$ divergence, KL divergence, and intrinsic dimension.
- **Geweke (1989)** (*Econometrica* 57(6):1317-1339), **Kong, Liu & Wong (1994)** (*JASA* 89(425):278-288), **Hesterberg (1995)** (*Technometrics* 37(2):185-194), **Owen & Zhou (2000)** (*JASA* 95(449):135-143), **Tokdar & Kass (2010)** (*WIREs Comp. Stat.* 2(1):54-60), **Owen (2013)**, **Bugallo et al. (2017)**, **Martino, Elvira & Louzada (2017)**, and **Elvira, Martino & Robert (2022)** (*Int. Stat. Rev.* 90(3):525-550) developed defensive mixtures, adaptive IS, and critical analyses of effective sample size (ESS).
- **Ionides (2008)** (*JCGS* 17(2):295-311) introduced Truncated Importance Sampling (TIS), proving that clipping weights above a threshold $\tau_S$ trades a deterministic negative bias for finite variance, without modeling the parametric tail.
- **Koopman, Shephard & Creal (2009)** (*J. Econometrics* 149(1):2-11) pioneered extreme-value tests for finite importance-weight variance ($k < 1/2$).
- **Nagaev (1979)** (*Ann. Probab.* 7(5):745-789) established the heavy-tailed large-deviation "single big jump" principle $\mathbb{P}(\sum W_s - S\mu > S t) \sim S \bar{F}(S t)$ for regularly varying summands.

## 2. Pareto-Smoothed Importance Sampling (PSIS) and Bayesian Applications
- **Vehtari, Simpson, Gelman, Yao & Gabry (2024)** (*JMLR* 25(72):1-58) formalized PSIS: fitting a Generalized Pareto Distribution (GPD) via Zhang & Stephens (2009) empirical Bayes to the top $M = \min(\lfloor S/5 \rfloor, \lfloor 3\sqrt{S} \rfloor)$ exceedances, replacing them with midpoint quantiles $p_j = (j - 1/2)/M$, proving asymptotic consistency for $k < 1$, and proposing the empirical threshold $k^*(S) = \min(1 - 1/\log_{10} S, 0.7)$ via simulation.
- **Vehtari, Gelman & Gabry (2017)** (*Stat. Comput.* 27(5):1413-1432) deployed PSIS for leave-one-out cross-validation (PSIS-LOO), building on **Gelfand, Dey & Chang (1992)**, **Peruggia (1997)**, and **Epifani, MacEachern & Peruggia (2008)**.
- **Yao et al. (2018)** (ICML), **Magnusson et al. (2019)** (ICML), **Paananen et al. (2021)** (*Stat. Comput.* 31:16), and **Dhaka et al. (2021)** (NeurIPS) extended PSIS diagnostics to variational inference evaluation, subsampled LOO, and moment-matching adaptive IS.
- Software ecosystem: **Stan** (Carpenter et al. 2017), **ArviZ** (Kumar et al. 2019), `loo` R package, **Eight Schools** (Rubin 1981), and **Radon** hierarchical modeling (Gelman & Hill 2007).

## 3. Extreme Value Theory, Second-Order Regular Variation, and Analytic Number Theory
- **Pickands (1975)** (*Ann. Statist.* 3(1):119-131) and **Balkema & de Haan (1974)** (*Ann. Probab.* 2(5):792-804) proved the Pickands-Balkema-de Haan peaks-over-threshold theorem.
- **Hill (1975)**, **Hall (1982)**, **Hosking & Wallis (1987)**, **Smith (1987)**, **Davison & Smith (1990)**, **Grimshaw (1993)**, and **Zhang & Stephens (2009)** established GPD and Hill tail-index estimation.
- **de Haan & Stadtmuller (1996)**, **Peng (1998)**, **Fraga Alves, Gomes & de Haan (2003)**, **Caeiro, Gomes & Pestana (2005)**, **de Haan & Ferreira (2006)**, and **Gomes & Guillou (2015)** established second-order regular variation, asymptotic bias of GPD/Hill estimators, and reduced-bias tail-index diagnostics.
- **Apostol (1976)** and **Olver et al. (2010)** (*NIST Handbook*) document the analytic continuation and Euler-Maclaurin expansion of the Hurwitz zeta function $\zeta(s, a)$.
- **Boucheron, Lugosi & Massart (2013)**, **Bingham, Goldie & Teugels (1987)**, **Embrechts, Kluppelberg & Mikosch (1997)**, **Chopin & Papaspiliopoulos (2020)**, and **Burda, Grosse & Salakhutdinov (2016)** provide concentration inequalities, regular variation, and modern Monte Carlo context.
