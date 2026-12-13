# Reading notes on finite-sample error in PSIS

## Sample size and weight variability
- Chatterjee & Diaconis (2018) (*Ann. Appl. Probab.* 28(2):1099-1135) studied when raw importance sampling (IS) concentrates. Their sample-size scale is $\exp(D_{\mathrm{KL}}(p \| g))$ with a transition around $\log S \approx D_{\mathrm{KL}}(p \| g)$ under their assumptions. They analyze failure using truncation and $L_1$ error.
- Agapiou, Papaspiliopoulos, Sanz-Alonso & Stuart (2017) (*Statist. Sci.* 32(3):405-431) and Sanz-Alonso (2018) (*SIAM/ASA JUQ* 6(2):867-879) linked IS accuracy to $\chi^2$ divergence, KL divergence, and intrinsic dimension.
- Geweke (1989) (*Econometrica* 57(6):1317-1339), Kong, Liu & Wong (1994) (*JASA* 89(425):278-288), Hesterberg (1995) (*Technometrics* 37(2):185-194), Owen & Zhou (2000) (*JASA* 95(449):135-143), Tokdar & Kass (2010) (*WIREs Comp. Stat.* 2(1):54-60), Owen (2013), Bugallo et al. (2017), Martino, Elvira & Louzada (2017), and Elvira, Martino & Robert (2022) (*Int. Stat. Rev.* 90(3):525-550) cover defensive mixtures, adaptive IS and the limits of effective sample size (ESS).
- Ionides (2008) (*JCGS* 17(2):295-311) introduced Truncated Importance Sampling (TIS), proving that clipping weights above a threshold $\tau_S$ trades a deterministic negative bias for finite variance, without modeling the parametric tail.
- Koopman, Shephard & Creal (2009) (*J. Econometrics* 149(1):2-11) used extreme-value tests for finite importance-weight variance ($k < 1/2$).
- Nagaev (1979) (*Ann. Probab.* 7(5):745-789) established the heavy-tailed large-deviation "single big jump" principle $\mathbb{P}(\sum W_s - S\mu > S t) \sim S \bar{F}(S t)$ for regularly varying summands in the large-deviation regime.

## PSIS in Bayesian inference
- Vehtari, Simpson, Gelman, Yao & Gabry (2024) (*JMLR* 25(72):1-58) describe PSIS. We use the Zhang & Stephens (2009) empirical Bayes fit for a generalized Pareto distribution (GPD) on the top $M = \min(\lfloor S/5 \rfloor, \lfloor 3\sqrt{S} \rfloor)$ exceedances and replace them with midpoint quantiles $p_j = (j - 1/2)/M$. Vehtari et al. discuss consistency for $k < 1$ and propose the empirical threshold $k^*(S) = \min(1 - 1/\log_{10} S, 0.7)$ via simulation.
- Vehtari, Gelman & Gabry (2017) (*Stat. Comput.* 27(5):1413-1432) used PSIS for leave-one-out cross-validation (PSIS-LOO), building on Gelfand, Dey & Chang (1992), Peruggia (1997), and Epifani, MacEachern & Peruggia (2008).
- Yao et al. (2018) (ICML), Magnusson et al. (2019) (ICML), Paananen et al. (2021) (*Stat. Comput.* 31:16), and Dhaka et al. (2021) (NeurIPS) extended PSIS diagnostics to variational inference evaluation, subsampled LOO, and moment-matching adaptive IS.
- Software and examples include Stan (Carpenter et al. 2017), ArviZ (Kumar et al. 2019), `loo` R package, Eight Schools (Rubin 1981), and Radon hierarchical modeling (Gelman & Hill 2007).

## Tail fitting and the Hurwitz expansion
- Pickands (1975) (*Ann. Statist.* 3(1):119-131) and Balkema & de Haan (1974) (*Ann. Probab.* 2(5):792-804) proved the Pickands-Balkema-de Haan peaks-over-threshold theorem.
- Hill (1975), Hall (1982), Hosking & Wallis (1987), Smith (1987), Davison & Smith (1990), Grimshaw (1993), and Zhang & Stephens (2009) describe estimators for the tail index and GPD parameters.
- de Haan & Stadtmuller (1996), Peng (1998), Fraga Alves, Gomes & de Haan (2003), Caeiro, Gomes & Pestana (2005), de Haan & Ferreira (2006), and Gomes & Guillou (2015) study second-order regular variation and bias in tail-index estimation.
- Drees, Ferreira & de Haan (2004) (*Ann. Appl. Probab.* 14(3):1179–1201) derive the likelihood limit used in Theorem 4. The paper specializes their shape projection to Hall's class. The fitted experiments use Zhang–Stephens.
- Apostol (1976) and Olver et al. (2010) (*NIST Handbook*) document the analytic continuation and Euler-Maclaurin expansion of the Hurwitz zeta function $\zeta(s, a)$.
- Boucheron, Lugosi & Massart (2013), Bingham, Goldie & Teugels (1987), Embrechts, Kluppelberg & Mikosch (1997), Chopin & Papaspiliopoulos (2020), and Burda, Grosse & Salakhutdinov (2016) cover concentration inequalities, regular variation and Monte Carlo methods.
