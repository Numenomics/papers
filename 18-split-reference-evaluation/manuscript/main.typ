#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Split-Reference Risk Estimation, Formal Auditing, and Adversarial Evaluation of Posterior Samplers",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    We derive split-reference estimators for the mean squared error and squared bias of posterior expectations at a fixed computational budget.
    Comparing a sampler against a single finite reference adds reference variance to the risk estimate, and reporting the smallest of many estimated effective sample sizes shifts the estimand.
    Pairing two methods on the same two independent reference batches removes the product of reference errors from their risk difference, though unequal sampler biases still leave uncertainty that repeating sampler runs cannot reduce.
    We check the underlying identities and counterexamples in Lean 4 and reanalyze two adversarial evaluations alongside a multi-engine follow-up sweep.
    In the self-evaluation, coupled Hamiltonian Monte Carlo passed its diagnostic checks on all 14 targets yet exceeded the error threshold on 12 of them.
  ],
  keywords: ("Monte Carlo error", "posterior computation", "importance sampling", "coupled Markov chains", "formal verification"),
  bib-path: "/18-split-reference-evaluation/manuscript/references.bib",
)

#let Var = math.op("Var")
#let Cov = math.op("Cov")
#let Prb = math.op("Pr")
#let tab(body) = {
  set text(size: 9pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 4pt))
  body
}

= Introduction

Suppose two implementations of a posterior sampler disagree about the probability of a rare event. We can run each implementation again and compare both estimates with the same long reference run. As the number of repetitions increases, we learn how precisely each method reproduces its own answer. How precisely do we learn which answer is closer to the posterior probability?

The distinction matters when we assess a posterior fit as part of a Bayesian workflow @gelman2020. In Stan @carpenter2017, for example, we can inspect divergences, rank-normalized split $hat(R)$ and its folded version, and bulk and tail effective sample sizes (ESS) @vehtari2021. Suppose all chains miss a small component of a mixture. They can agree on the posterior mean of a regression coefficient and, when the rare event lies almost entirely in that missing component, also agree on a probability close to zero.

For many models in posteriordb @magnusson2025posteriordb, we can use reference draws to estimate the error for a particular event. If we use the same reference for both methods, some of its error cancels when we compare them. The choice of event also matters. We may have specified a probability of interest before fitting the model, or we may have inspected many probabilities and reported the one for which the methods disagreed most.

We study the mean squared error of a posterior expectation for a fixed data set and computational budget. For two methods evaluated on the same two reference batches, we derive the variance of their risk difference and determine which terms remain as we repeat sampler runs. We then show how reporting the smallest estimated ESS across functions, or retaining only coupled chains that meet by a fixed cap, alters the estimand, and we specify protocol controls for multi-engine benchmarks. Finally, we verify the underlying identities and counterexamples in Lean 4 and reanalyze two adversarial evaluations alongside a finite-reference follow-up sweep, showing how denominators and reporting rules change the interpretation of benchmark scores.

= Related work

== Convergence and accuracy for a fixed posterior

Gelman and Rubin @gelman1992inference compared variation within and between Markov chains to assess convergence of Markov chain Monte Carlo (MCMC). Brooks and Gelman @brooks1998 extended the comparison to several quantities jointly. Rank normalization and folding improve sensitivity to heavy tails and differences in scale @vehtari2021. When many short chains are available, nested $hat(R)$ groups chains by their initial values to separate variation due to initialization from variation among chains with the same starting point @margossian2024nestedrhat. In the mixture example, the initial values may all lie in the same component. Replicating chains at these values tells us little about the probability of the event in the other component.

Stein discrepancies use information about the target density to assess a sample without reference draws @gorham2015. For kernel Stein discrepancies, the choice of kernel and the tail behavior of the target determine whether a vanishing discrepancy implies weak convergence @gorham2017measuring. A kernel two-sample test instead compares samples from two distributions @gretton2012kernel. Global discrepancies and scalar expectations trade off scope against precision: even knowing the exact error of one event probability tells us little about the distribution inside either component. We therefore treat the function whose expectation we estimate as part of the estimand.

== Calibration and tests of posterior computation

Joint distribution tests compare two ways of generating draws from the joint distribution of parameters and data @geweke2004getting. Posterior quantile checks @cook2006validation and simulation-based calibration (SBC) @talts2018 use the position of a simulated parameter among posterior draws. Under exact independent sampling and with random tie breaking, the rank is discrete uniform over repeated simulations. Simultaneous bands for the empirical distribution help locate deviations from uniformity @sailynoja2022. Sensitivity depends on the test quantity @modrak2025sbc. For example, an algorithm that ignores the data and returns independent prior draws can pass a rank check for a parameter. A quantity that depends on both parameters and data, such as the log likelihood, can detect this error. Our repetitions hold the observed data fixed. They estimate error conditional on those data and cannot establish calibration over new data sets.

Benchmark collections make a related choice explicit. The simulation-based inference benchmark sbibm compares algorithms across tasks and discrepancy measures @lueckmann2021benchmarking. In posteriordb, several algorithms can use the same model, observations, and stored draws @magnusson2025posteriordb. Generating new test cases changes the question. ProbFuzz generates programs to test probabilistic programming systems @dutta2018probfuzz, and Storm reduces programs that expose failures @dutta2019storm. The campaigns we analyze vary the geometry of a target with a known sampling procedure. A reduced example can establish that a diagnostic missed an error. Its selection also limits what we can infer about the frequency of such errors.

== Coupling and verification

Glynn and Rhee @glynn2014exact constructed unbiased estimators of equilibrium expectations by randomizing a telescoping sum. In coupled MCMC, differences between lagged chains vanish after they meet and move together @jacob2020. Couplings for Hamiltonian Monte Carlo (HMC) include constructions for a single proposed endpoint @heng2019unbiased and for multinomial selection along a trajectory @xu2021couplings. Meeting times also enter bounds on the distance between a chain's distribution and its target @biswas2019estimating. A fixed computing budget can select runs according to their duration @glynn1990bias. We examine how this selection changes a coupled estimate when the magnitude of the correction depends on the meeting time.

Tassarotti and Tristan @tassarotti2023probcompcert used Coq to verify compiler passes for a subset of Stan. We use Lean @lean2021 to check statements about estimators and transition rules. For instance, a proof can establish the expected value of a product under independence. Establishing that the reference generator supplies independent batches requires a separate examination of the sampling procedure.

= Methods

== The estimand and the role of replication <estimand>

Fix the data $y$, the posterior $pi(theta) = p(theta ∣ y)$, and an integrable function $f$. Write $mu = EE_pi [f(theta)]$. One execution of the algorithm returns an estimate $Q$ of $mu$. Its randomness includes initialization, adaptation, and sampling. We define risk $M_Q = EE[(Q-mu)^2]$, bias $b_Q = EE[Q]-mu$, and variance $s_Q^2 = Var(Q)$. Expectations without a subscript average over repeated executions and reference generation at the fixed target. If a separate calibration sample determines $f$, we condition on that sample throughout.

For a sampler that returns several chains, $Q$ uses all the chains in one execution. Similarly, a single execution of a sequential Monte Carlo (SMC) sampler includes the entire particle system @delmoral2006smc @chopin2020introduction. Particles that share ancestors are not, in general, independent replicates.

Let $A$ and $B$ estimate $mu$ from two reference batches. Put $a=A-mu$, $b=B-mu$, $X_r=Q_r-mu$, $v_A=Var(A)$, and $v_B=Var(B)$. For $R$ runs, define
$ hat(M)_Q = 1/R sum_(r=1)^R (Q_r-A)(Q_r-B), quad
  hat(U)_Q = 1/(R(R-1)) sum_(r != s) (Q_r-A)(Q_s-B). $ <estimators>
The second sum uses all ordered pairs of distinct runs and requires $R>=2$. For independent, identically distributed runs that do not depend on the reference pair, conditioning on the references and symmetrizing the assignments gives a second-order U-statistic @hoeffding1948. The construction is related to cross-validated squared distances @walther2016. Here the diagonal terms retain the sampler's own variability because we want the error of one run.

#theorem(title: "Risk, squared bias, and reference noise")[
  Suppose all variables have finite second moments, the runs have a common mean and variance, and runs and references are pairwise independent. If $EE[A]=EE[B]=mu$, then
  $ EE[hat(M)_Q] = M_Q = b_Q^2+s_Q^2, quad
    EE[hat(U)_Q] = b_Q^2, quad EE[hat(M)_Q - hat(U)_Q] = s_Q^2. $
  Using one reference in both factors gives, for $r != s$,
  $ EE[(Q_r-A)^2] = M_Q + v_A, quad
    EE[(Q_r-A)(Q_s-A)] = b_Q^2 + v_A. $
  Thus the single-reference excess in expected squared error equals $v_A$ and is strictly positive whenever $v_A>0$.
]

#proof[
  Expand $(Q_r-A)(Q_s-B) = X_r X_s - X_r b - a X_s + a b$. On the diagonal this gives $X_r^2 - X_r (a+b) + a b$. Setting $B=A$ on the diagonal instead gives $X_r^2-2 X_r a+a^2$. Independence and centering remove the mixed terms in expectation. Off the diagonal $EE[X_r X_s]=b_Q^2$ follows from independence and equal means alone. Identical distributions suffice for the equal-means condition. The bias–variance decomposition follows by centering $Q$ at its own mean.
]

Either statistic in @estimators can be negative: a run estimate falling between $A$ and $B$ produces a negative diagonal product, and truncating such products at zero before averaging changes the estimand. As an algebraic check, subtracting $hat(U)_Q$ from $hat(M)_Q$ for a shared reference pair cancels $A$ and $B$ identically and leaves the sample variance of the run estimates, $sum_r (Q_r - macron(Q))^2/(R-1)$, which estimates $s_Q^2$.

== Precision with shared references

Theorem 1 shows that splitting the reference removes reference variance from the mean of $hat(M)_Q$. When the same two reference batches are reused across $R$ runs, however, reference noise still enters the variance.

#theorem(title: "Variance with two shared reference batches")[
  Let $R>=1$ and let the $Q_r$ be pairwise independent with a common distribution and a finite fourth moment. Assume the run vector is independent of $A$ and the joint vector of runs and $A$ is independent of $B$. The references are unbiased with finite variances. Then
  $ Var(hat(M)_Q) =
    (Var(X_1^2))/R + (v_A+v_B) (b_Q^2 + s_Q^2/R) + v_A v_B
    >= v_A v_B. $ <variance>
]

#block(breakable: false)[
#proof[
  Write $D=1/R sum_r X_r^2$ and $L=macron(X)$ for averages over runs. The risk estimate equals $D-L(a+b)+a b$. Conditional on the runs, the last two terms have zero means and zero covariance. Their conditional variances are $L^2(v_A+v_B)$ and $v_A v_B$. Taking expectations and adding $Var(D)=Var(X_1^2)/R$ gives @variance since $EE[L^2]=b_Q^2+s_Q^2/R$.
]
]

With fixed reference batch sizes, the limiting variance is $v_A v_B + (v_A+v_B)b_Q^2$. Even an unbiased sampler leaves the product term. In particular, a standard error calculated only across sampler runs with the references held fixed omits variation across reference realizations.

Using the same $A,B$ for two methods $Q$ and $P$ gives the algebraic identity
$ hat(M)_Q - hat(M)_P =
  1/R sum_(r=1)^R (Q_r^2-P_r^2 - (A+B)(Q_r-P_r)). $ <paired>
The $A B$ product cancels identically in every realization, without any independence assumption. To quantify the remaining error, let $Y_r=P_r-mu$ and assume independent, identically distributed pairs $(X_r,Y_r)$ with finite fourth moments under the joint reference independence of Theorem 2; within each pair, the two methods may be dependent. Conditional on the runs, the contrast in @paired has mean $1/R sum_r (X_r^2-Y_r^2)$ and variance $(v_A+v_B)(macron(X)-macron(Y))^2$. By the law of total variance,
$ Var(hat(M)_Q-hat(M)_P) =
  (Var(X_1^2-Y_1^2))/R +
  (v_A+v_B) ((b_Q-b_P)^2 + (Var(X_1-Y_1))/R). $ <diffvar>
Our Lean proof verifies the algebraic cancellation in @paired, and @diffvar shows when repeating runs continues to reduce uncertainty (@figvariance).

#figure(
  image("../results/fig_split_ref_variance.pdf", width: 100%, alt: "The variance of the paired difference falls as 5/R. Both other variances approach positive limits."),
  caption: [Variance of the estimated risk (left) and risk difference (right) by number of runs, on logarithmic axes. Sampler errors are independent standard normal variables. Each method reuses two independent reference batches of variance $1/4$ across runs. The variance is $5/(2 R)+1/16$ for one method, $5/R+1/8$ for a difference with separate batches, and $5/R$ with shared batches. Dotted lines indicate the positive limits. Symbols mark powers of four.],
) <figvariance>

The contrast also gives a way to plan replication. Write @diffvar as $a_0/R + b_0$. Suppose a pair of reference batches costs $c_0$ and each pair of sampler runs costs $c_1$. With budget $T$ we can afford approximately $T/(c_0+R c_1)$ independent blocks, each with its own references. The variance of the average contrast is then approximately $(a_0/R+b_0)(c_0+R c_1)/T$. For positive coefficients and costs, differentiation gives the continuous optimum
$ R^star = sqrt((a_0 c_0)/(b_0 c_1)). $
In practice we would estimate the coefficients in a pilot and compare feasible integer designs. When $b_0=0$, the variance criterion favors reusing the reference pair. We still need independent blocks to estimate uncertainty across reference realizations.

== Biased references and dependent halves

Suppose $Q$ is independent of each reference separately, but allow $A$ and $B$ to be correlated and biased. Let $delta_A=EE[A]-mu$ and define $delta_B$ analogously. With finite second moments the same expansion gives
$ EE[(Q-A)(Q-B)] - M_Q =
  Cov(A,B) + delta_A delta_B - b_Q (delta_A+delta_B). $ <contamination>
The first two terms on the right cancel in a paired comparison with the same references. The last leaves $-(b_Q-b_P)(delta_A+delta_B)$, which can reverse the ordering of two nearby risks. If a sampler uses the reference draws during adaptation, the expansion also includes $-Cov(Q,A)-Cov(Q,B)$.

Suppose we resample twice with replacement from one random pool $cal(P)$ and use the two sample means as $A$ and $B$. Conditional on $cal(P)$, the means are independent and both have expectation equal to the pool mean $U$. The law of total covariance gives $Cov(A,B)=Var(U)$. If the pool consists of $m$ independent posterior draws, @contamination reduces to $(Var_pi (f))/m$. Increasing either resample size leaves this term unchanged. By contrast, splitting the original independent draws into two disjoint groups gives independent means. This distinction also matters when we split draws from one Markov chain.

== Raw importance weights

When exact draws from $pi$ are unavailable, independent importance-sampling batches still allow risk comparisons up to a target-specific scale. Let $tilde(pi)$ integrate to $Z>0$ and let $pi=tilde(pi)/Z$. Draw independently in two batches from a proposal $g$ that covers the support of $tilde(pi)$. For batch $j$ of size $n_j$ with weights $w_(j i) = (tilde(pi)(theta_(j i))) / g(theta_(j i))$, form the averages
$ (Z_j,S_j,T_j)=1/n_j sum_(i=1)^(n_j) w_(j i) (1, f(theta_(j i)), f(theta_(j i))^2). $
Within a batch the three averages can be dependent.

#theorem(title: "Risk on a common unnormalized scale")[
  Assume independent integrable batches with means $(Z,Z mu,Z m_2)$, where $m_2 = EE_pi [f^2]$. Let the sampler outputs as a block be independent of both batches jointly. Define $W_j (q) = q Z_j - S_j$. For square-integrable $Q$ and, in the second line, independent integrable replicates $Q_1,Q_2$ with the same mean as $Q$,
  $ EE[W_1 (Q) W_2 (Q)] &= Z^2 M_Q, \
    EE[W_1 (Q_1) W_2 (Q_2)] &= Z^2 b_Q^2, \
    EE[(T_1 Z_2 + T_2 Z_1)/2 - S_1 S_2] &= Z^2 (m_2-mu^2). $
]

#proof[
  Conditional on the sampler outputs, the two factors have means $Z(q-mu)$ for their respective arguments and factor across batches. Integrating gives the first two claims. Each cross-batch product $T_i Z_j$ for $i != j$ has expectation $Z^2 m_2$, and $EE[S_1 S_2]=Z^2 mu^2$.
]

The expected contrast $Z^2(M_Q-M_P)$ preserves the risk ordering within a target without exact posterior draws. The scale varies across targets. Dividing by an estimate of $Z^2$ can introduce bias, and heavy weights can yield infinite variance even when all three expectations exist. One way to limit large weights is to include a component with sufficient tail mass in the proposal mixture @owen2000safe. To assess the upper tail of the weights, we can examine the fitted Pareto shape parameter $hat(k)$ for each batch @psis2024. The proof uses the means of the raw weighted sums. Smoothing or self-normalizing the weights changes those sums and requires a separate argument.

== Selecting the smallest estimated ESS

For $v_f = Var_pi (f) > 0$, define the capped score $S_f (m) = min(N, v_f / max(m, v_f / N))$, where $N$ is the draw limit. The benchmark `RefereeV2` estimates $v_f$ from individual reference draws and reports $min_(f in cal(F)) S_f (hat(M)_f)$ over 64 bounded functions. Despite the name Bias-ESS, the denominator estimates total risk, and any estimated risk at or below the floor $v_f/N$ maps to the cap $N$. Taking the minimum across many noisy risk estimates introduces downward selection bias.

To see the effect in a minimal case, set $N=2$ and $v_f=1$, and take two independent Bernoulli risk estimates with parameter $1/2$ (each taking values 0 or 1 with equal probability). Each has mean $1/2$, matching the risk of averaging two independent draws of variance one; the squared mean of two independent random signs has this exact distribution. Both oracle scores equal 2, yet only the outcome $(0,0)$ yields an estimated minimum of 2. The other three outcomes yield 1, so the expected minimum drops to $5/4$.

Now extend this example to $R=2$ runs, where each run averages $N=2$ exact draws of 64 independent random signs, evaluated on the coordinate functions with known reference moments. The estimated risk per coordinate equals $0$, $1/2$, or $1$ with probabilities $1/4$, $1/2$, and $1/4$, so a coordinate scores 2 unless both runs have squared error 1. The expected minimum across the 64 coordinates is $1+(3/4)^64$, even though every oracle score equals 2. Because the actual benchmark uses dependent functions and estimated variances, this value illustrates the downward distortion without calibrating the benchmark scores.

Sample splitting separates selection from estimation @taylor2015statistical. Let $cal(D)$ contain the pilot runs and their references, and choose $f^star$ by minimizing the pilot score under a fixed tie-breaking rule. With fresh runs and fresh references satisfying Theorem 1 conditional on $cal(D)$, we obtain
$ EE[hat(M)_(f^star)^("new") ∣ cal(D)] = M_(f^star). $
This estimates the risk of the selected function $f^star$, though another function in $cal(F)$ may have larger true risk. If we instead test a family of hypotheses about prespecified risk differences, the procedure of Benjamini and Yekutieli @benjamini2001 controls the false discovery rate under dependence given valid marginal $p$-values, though it does not correct the magnitude of the selected estimate.

== Fairness, phase-split timing, and orthogonal evaluation suites

When a benchmark compares black-box samplers against engines that inspect model programs, four protocol controls keep implementation artifacts from confounding risk estimates.

First, a multi-chain reference pool must support three separate operations: fitting a whitening transformation and test functionals, estimating null thresholds (for example via block bootstrap), and forming the two evaluation halves $A$ and $B$ in @estimators. Reusing chains across these roles introduces covariance terms of the form in @contamination. The recommended protocol therefore partitions whole reference chains into three mutually disjoint subsets (calibration, null-threshold, and paired evaluation halves) and uses regularized shrinkage covariance estimators whenever the calibration sample size is small relative to dimension. Current reference builders sometimes depart from full three-way disjointness: stored `posteriordb` targets concatenate null and evaluation chains, legacy single-pool targets reuse all chains, and applied `friends` targets permit overlapping calibration and null populations. Because these exceptions reintroduce cross-role dependence, reports must disclose them explicitly.

Second, comparing implementations across probabilistic programming ecosystems requires matched mathematical targets, matched sampling budgets, and idiomatic native usage for every competitor. Idiomatic settings include vectorized likelihoods, threading caps that avoid oversubscription, and exact automatic differentiation in 64-bit precision, without hand-tuning per-model step sizes or mass matrices for a single engine. Structural reparameterization and analytic marginalization must be tagged as a separate regime, never mixed silently into a black-box comparison. Every translated target should also pass differential log-density and gradient checks against a common reference oracle.

Posterior trace extraction must flatten multi-dimensional parameter arrays, including matrices and length-one vector axes, into canonical one-based row-major dotted indices matching the reference parameter ordering while leaving scalar parameters bare. Without this convention, coordinate-wise and functional comparisons can silently misalign. Diagnostic and applicability statuses must remain three-valued. A missing diagnostic, such as an unrecorded divergence count, must never coerce to zero or pass a clean-run gate. Likewise, an explicit syntactic refusal on an unsupported modeling construct must be reported as non-applicable, separate from runtime crashes and scored denominators.

Third, end-to-end wall time mixes one-time compilation or program analysis, warmup adaptation, and post-warmup sampling. Benchmarks should report each phase separately without double-counting compilation inside sampling wall time, and should restrict per-evaluation ratios to engines sharing a common evaluation meter, avoiding comparisons across heterogeneous ecosystem counters. When engines share a C-ABI model-evaluation proxy, second-order oracle calls should be converted into gradient-equivalent units: one unit per log-density or gradient evaluation, two per Hessian-vector product, and $2 d$ per full Hessian in $d$ unconstrained dimensions. This conversion keeps curvature-informed samplers from appearing artificially inexpensive relative to first-order methods.

Host-level thermal throttling and contention can still distort wall-clock measurements. To guard against drift, paired method blocks should execute in Latin-square rotated order on pinned cores, bracketed before and after each shard by a fixed single-threaded calibration probe. Under the prescribed ranking protocol, shards whose probe time drifts beyond a prespecified threshold (5% in our protocol) are quarantined from rankings. Any inclusive descriptive sweep summary that retains quarantined shards must disclose the affected run counts and verify whether exclusion alters headline conclusions. Even under uncapped package-default schedules that disable artificial draw or evaluation cutoffs, a positive per-run wall-clock safety timeout remains necessary so that pathological high-dimensional stalls terminate cleanly as timeouts and do not block a shard indefinitely.

Fourth, compiler-assisted samplers can overfit a fixed benchmark suite by matching specific syntactic idioms or by benefiting disproportionately from synthetic affine wrappers. A sound evaluation suite therefore separates three model pools: (i) public development models, (ii) unsalted orthogonal model families whose likelihoods or constraints fall outside the compiler's conjugate elimination patterns, and (iii) sealed holdout models with disjoint model-family provenance that remain untouched during algorithm design.

= Formal audit and meeting times

== What the audit establishes

We used Lean 4 and Mathlib, both version 4.37.0, to check the mathematical specifications in the companion formalization. We traced a reporting or transition rule to the quantities it reads, wrote down which of them the proof holds fixed, and tested the claim after relaxing those conditions. For instance, a probability kernel can preserve the target for each fixed tuning parameter while the rule that selects a parameter from the current state changes the target.

We rebuilt the modules listed in `code/Audit.lean`; their declarations rely only on the standard axioms of propositional extensionality, classical choice, and quotient soundness. We distinguish code findings from general results about estimators, and we keep two limits of formal proof in mind: a proof over the reals leaves machine arithmetic unchecked, and a counterexample establishes that a failure can occur without estimating its frequency.

#figure(
  tab(table(
    columns: (1.05fr, 2.45fr, 1.65fr), align: left,
    table.hline(),
    table.header([*Rule*], [*Finding or witness*], [*Scope and remedy*]),
    table.hline(stroke: 0.5pt),
    [Completion (F-11)], [The coupled summary averages only pairs that meet by the cap. The evidence routine can also select completed runs.], [Code inspection. Keep every replicate or account for selection.],
    [Host energy (F-12)], [Two 24-bit significands can lose information in $1+2^(-24)+2^(-52)$. The second rounding loses the low bit.], [Conversion model for `DoubleFloat`. Keep the host difference in binary64.],
    [Allocation (F-1)], [The cost includes evaluating the incumbent. The continuous optimum uses $C+1$ in place of fixed overhead $C$ under the audit's cost model.], [Code and cost model. Cache the incumbent or charge for it.],
    [Pilot reuse (S2)], [A fair coin gives weights 0 and 2. Reporting only the batch that selects the second outcome changes the mean from 1 to 2.], [Design counterexample. Use a fresh estimation batch.],
    [Block CSIR (S14)], [Choosing the number of proposals from the incumbent can move a fair binary target to probability $5/8$ of one.], [Design counterexample. Freeze the count before the update.],
    [Windowed HMC], [A two-point forward window can have positive forward flux and zero reverse flux.], [Kernel counterexample. Randomize the origin.],
    [Radial map \ (SF-SOTA-1)], [The draft tail transform is $C^1$ with a unit jump in its second derivative at the join.], [Formula in the specification. Subtract the quadratic Taylor term as well.],
    table.hline(),
  )),
  caption: [Audit findings by type of evidence. The first three rows concern code at revision `fec635d` of the Numenomics codebase. The remaining rows explain design constraints. F-1 concerns cost, whereas S14 concerns invariance of conditional sampling importance resampling (CSIR).],
) <audit>

The CSIR example in @audit uses equal weights. From state one, the rule keeps the incumbent. From zero, it adds one fair proposal and selects uniformly between the two candidates. Starting at stationarity, the probability of one after a step is $1/2+(1/2)(1/2)(1/2)=5/8$. The corresponding invariant-kernel theorem assumes a fixed count. The distinction between invariance at each fixed setting and convergence under adaptation also arises in adaptive MCMC @roberts2007coupling. Here the discrepancy occurs after a single transition from stationarity.

Windowed HMC allows the initial state to occupy different positions in the trajectory window @neal1994improved. To see the effect of fixing it at the first position, consider a deterministic transition map $Phi$ and Hamiltonian $H$ with $z_1=Phi(z_0)$, $H(z_1)!=H(z_0)$, and $Phi(z_1)!=z_0$. Selecting between $z$ and $Phi(z)$ in proportion to their Boltzmann weights leaves no route back to $z_0$ from $z_1$. This violates detailed balance, which is stronger than stationarity. For an invertible map, the discrete two-point rule restores balance by choosing the forward or backward window with equal probability.

For the radial example, let $u=c(r-r_0)$ with $c>0$. Adding $(exp(u)-1-u)/c^2$ to the identity above $r_0$ changes the second derivative from zero on the left to one on the right. Replacing the numerator by $exp(u)-1-u-u^2/2$ makes both limits zero.

Whereas the pilot example (S2) concerns a proposed shortcut, finding F-11 concerns an actual reporting rule in the implementation. For example, if the evidence routine reports a nonnegative estimate only when it is positive, its reported mean equals the unconditional mean divided by the probability of a positive estimate.

== A meeting rate arbitrarily close to one

The following example uses the lag-one correction of Jacob et al. @jacob2020. Start two two-state chains at $X_0=Y_0=0$ with transition probabilities $p$ from zero to one and $q$ from one to zero, where $p,q>0$ and $s=p+q<1$. For $h(x)=x$ and first lagged meeting time $tau$, the lag-one estimator is
$ H=h(X_0)+sum_(t=1)^(tau-1) (h(X_t)-h(Y_(t-1))). $
We track the lagged pair $(X_t,Y_(t-1))$. At $t=1$, the chains meet immediately at $(0,0)$ with probability $1-p$; otherwise $(X_1,Y_0)=(1,0)$. Until meeting, we advance $(1,0)$ to $(0,0)$, $(1,1)$, or $(1,0)$ with probabilities $q$, $p$, and $1-s$. This coupling preserves both marginal transition laws, and after meeting the chains move together at lag one. Thus $H=I G$ for independent $I$ Bernoulli with parameter $p$ and $G$ geometric on the positive integers with parameter $s$, with $tau=G+1$ whenever $I=1$.

#theorem(title: "Completion at a cap of one")[
  For the two-state construction,
  $ Prb(tau=1)=1-p, quad EE[H ∣ tau=1]=0, quad EE[H]=p/s, quad Var(H)=(p(2-s-p))/s^2. $
  For $p=q=epsilon in (0,1/2)$ the absolute conditional bias is $1/2$ and $Var(H)=1/(2 epsilon)-3/4$. For every finite $K>=0$ this bias exceeds $K Prb(tau>1)$ for some $epsilon$.
]

#proof[
  Immediate meetings contribute zero. The geometric moments are $EE[G]=1/s$ and $EE[G^2]=(2-s)/s^2$. Multiplying by $p$ gives the first two raw moments of $H$. For the last assertion choose $epsilon=1/(4(K+1))$.
]

The completed sample loses the entire stationary mean. Although $h$ lies in $[0,1]$, its correction sum is unbounded. Even the population fraction of pairs that fail to meet cannot by itself bound the bias of the completed mean by a constant times that fraction.

== Two ways of imposing a cap

To see why conditioning on completion fails more generally, let $H in L^2$ have mean $mu$ and let $E$ be a completion event of probability $rho>0$. Cauchy–Schwarz gives
$ abs(EE[H ∣ E]-mu) = abs(Cov(H, bold(1)_E))/rho
   <= sqrt(Var(H) (1-rho)/rho). $ <conditioning>
The variance here includes the replicates that the reporting rule discards. In the symmetric example it diverges as completion becomes more probable.

Alternatively, retain every run and truncate only the correction. Let $H_C$ equal an integrable base plus the corrections through time $C$, and $H_infinity$ the same base plus all corrections. A correction at time $t$ is $bold(1)_(t<tau) w_t (h(X_t)-h(Y_(t-L)))$ for lag $L$, with deterministic $0<=w_t<=1$ and zero weights before the lag. Suppose the evaluations are integrable, $tau$ is measurable, and $abs(h(x)-h(y))<=D$ for all states. If the weighted survival series converges, then
$ abs(EE[H_C]-EE[H_infinity]) <= D sum_(t>C) w_t Prb(tau>t). $ <tail>
Indeed, each omitted term has expected absolute value at most $D w_t Prb(tau>t)$. Summability permits integration of the tail. If $Prb(tau>C+k)<=Prb(tau>C)(1-eta)^k$ for every integer $k>=1$ and $0<eta<=1$, the bound reduces to
$ D Prb(tau>C) (1-eta)/eta. $
Because the first omitted time is $C+1$, unit weights for $t>=1$ attain @tail in the two-state example, where every omitted difference before meeting equals one. Whenever the full estimator is unbiased, @tail controls the posterior bias of $H_C$, though a single observed meeting rate cannot determine $eta$.

A geometric tail is sufficient for the last bound. Polynomial meeting tails can also suffice for unbiased estimation under appropriate moment conditions @middleton2020unbiased. For example, if $Prb(tau>t)<=K t^(-alpha)$ for $t>C>=1$ and $alpha>1$, comparison with an integral bounds @tail by $D K C^(1-alpha)/(alpha-1)$. This calculation concerns the mean. Finite variance of the correction requires further control.

For the symmetric chain, put $r=1-2 epsilon$. The probability of missing the cap is $epsilon r^(C-1)$. With every pair retained, the omitted mean is $epsilon sum_(t=C+1)^infinity r^(t-1)=r^C/2$. For the completed pairs we instead sum the geometric probabilities through $G=C-1$ and condition on completion. The absolute bias is
$ 1/2 - (epsilon sum_(g=1)^(C-1) g (1-r) r^(g-1))/(1-epsilon r^(C-1)). $
At $epsilon=0.01$ and $C=16$, more than 99% of pairs meet by the cap. The completed mean still has an absolute bias of about 0.48 (@figcap).

#figure(
  image("../results/fig_coupled_cap_bias.pdf", width: 100%, alt: "Bias falls faster when we truncate the correction and keep every pair. It persists longer for smaller transition probabilities."),
  caption: [Absolute bias for the symmetric two-state chain as a function of the cap $C$ on a logarithmic horizontal axis. We either average over pairs with $tau<=C$ or retain all pairs and include corrections through $C$. Both curves follow from the geometric distribution of $G$. Symbols mark powers of four and the dotted line indicates zero bias.],
) <figcap>

= Empirical evaluation

== Targets and scoring rules

Bayes-AFL applies invertible transformations to distributions we can sample directly, allowing a rotation to hide an axis-aligned hierarchy while preserving access to independent draws. We reanalyzed two adversarial campaigns built with this generator: an external panel of five sampler configurations and a self-evaluation of four methods from the research program that developed it. We define a _silent failure_ as an attempted run that passes its campaign's diagnostic checks yet fails its accuracy rule; a crash is a separate outcome.

For a mixture with weights $lambda_j$, let $r_j (x)$ be the conditional probability of component $j$ after mapping $x$ back to latent coordinates. For draws with nonnegative normalized weights $u_i$, the reported mode discrepancy is
$ D_"mode"=1/2 sum_j abs(hat(lambda)_j-lambda_j), quad
  hat(lambda)_j=sum_i u_i r_j (x_i). $
For normalized nonnegative weights, this is the total variation distance between two component probability vectors. As in the Bayes-AFL analysis, we distinguish estimation of the component probabilities from estimation of the distance. Under exact independent sampling with equal weights, empirical responsibilities have the correct means. The expected distance is positive whenever a responsibility has positive variance. With two equally likely disjoint components and one draw it is always $1/2$.

Coupled estimators can return signed estimates of the mean responsibilities; we call the resulting discrepancy the half-$ell_1$ responsibility error, which can exceed one. In our reanalysis, we retain each campaign's original thresholds.

Let $F$ denote an accuracy failure and $D$ a run with clean diagnostics. We report the number of runs in $F ∩ D$ divided first by all attempts and then by the number in $D$. The first fraction describes how often an attempt produced an inaccurate estimate without a warning. The second describes how often an estimate was inaccurate among those a user might retain. For each proportion $hat(p)=k/n$, we show the nominal 95% Wilson score interval @wilson1927
$ (k+z^2/2 plus.minus z sqrt(n hat(p)(1-hat(p))+z^2/4))/(n+z^2), quad z=1.96. $
These limits describe sampling uncertainty under an assumption of independent Bernoulli trials with a common probability. The campaigns reuse targets and select some of them adaptively. We therefore use the intervals descriptively and make no coverage claim for a population of models.

== External implementations

The external panel used BlackJAX 1.7.1 @cabezas2024blackjax, NumPyro 0.22.0 @phan2019numpyro, and JAX 0.12.1 with 64-bit arithmetic. The No-U-Turn sampler (NUTS) @hoffman2014 used a diagonal or dense metric in BlackJAX and a diagonal metric in NumPyro. Each used four chains with common standard normal initial positions across implementations, 300 warmup steps and 400 retained draws per chain. BlackJAX adaptive tempered SMC used 512 particles, five random-walk steps per temperature, initial scale 2.5, target ESS fraction 0.75, and at most 80 temperatures. The random walk used a Gaussian proposal with standard deviation $0.5/sqrt(d)$ in each of $d$ dimensions and the sampler used systematic resampling. The fifth configuration pooled 1,024 draws from eight Pathfinder fits @zhang2022pathfinder with raw importance weights. This evaluates the importance-weighted approximation. As in the evaluation of variational inference by Yao et al. @yao2018yes, the tail of the weights can reveal discrepancies between the approximation and the target. Each fit used initial scale 1.5, at most 30 optimization iterations, and 200 samples to estimate the evidence lower bound.

For clean diagnostics, the panel required a maximum folded rank-normalized split $hat(R)<=1.05$ and zero divergences for NUTS, or a finite Pareto $hat(k)<=0.50$ for the weighted methods, where $hat(k)$ assesses the upper tail of the observed weights @psis2024. For SMC, the evaluator took the maximum $hat(k)$ over stages and flagged runs that never reached the final temperature.

The panel classified a run as inaccurate if any of three errors reached 0.25: the mode discrepancy, the energy distance divided by the root mean squared radius of the reference sample, or an average standardized quantile error. For the quantile statistic, the evaluator computed the root mean square of 19 quantile differences at probabilities $0.05,0.10,dots,0.95$, divided by the reference standard deviation along each projection, and averaged over 32 directions. Each comparison used 800 resampled draws against 800 independent target draws, with the energy calculation limited to 400 observations per sample.

The ten reduced counterexamples gave 6 silent failures in 50 runs (@figfail). Four further targets passed an oracle screen that required a reference procedure to achieve error at most 0.35. This screen used a looser threshold than the evaluation and allowed a different procedure. On these targets 14 of 20 runs failed silently. The three hierarchical targets gave 6 of 15 and the six stress targets gave 21 of 30. Among runs with clean diagnostics, the corresponding fractions were 6/20, 14/15, 6/7, and 21/21. In the stress suite, every run that passed the diagnostic checks failed the accuracy check.

The separate posteriordb comparison @magnusson2025posteriordb used the larger of the root mean squared standardized mean error and the root mean squared relative error in the standard deviation. Diagonal BlackJAX NUTS used four chains with 400 warmup steps and 500 retained draws per chain. Pathfinder used eight paths and 1,024 draws. Across three models, all three Pathfinder fits failed both checks. Two NUTS fits passed both checks, and one passed only the accuracy check. We exclude these six runs from @figfail because the accuracy measure differs.

On the first reduced target, NumPyro returned $hat(R)=1.0023$, minimum ESS 1,353.92, and no divergences, yet assigning each draw to its most probable component produced no minority draws. Diagonal BlackJAX NUTS returned $hat(R)=1.5275$ and a component discrepancy of 0.0367: one chain contributed 400 minority draws and the other three contributed none, so pooling the chains gave a proportion close to the component weight.

#figure(
  image("../results/fig_redteam_silent_failures.pdf", width: 100%, alt: "Silent failures among all attempts and among runs with clean diagnostics. For the stress suite the fractions are 21/30 and 21/21. For coupled HMC both are 12/14."),
  caption: [Silent failures among all attempts (left) and among runs with clean diagnostics (right). Points show observed fractions, lines show nominal 95% Wilson intervals, and dotted lines mark 50%. The external suites include five configurations per target. The self-evaluation includes 14 common targets and, except for coupled HMC, 16 further targets per method. The left column includes 20 Jet-Sheaf crashes. Shared targets and adaptive selection limit the intervals to descriptive use.],
) <figfail>

== Self-evaluation

The self-evaluation used ten blinded three-dimensional mixtures and four rotated hierarchical targets in four or five dimensions. Methods with at least 50% accuracy passes in either suite received 16 further, method-specific mutations. The campaign ran on a Colab CPU with JAX 0.11.1 and BlackJAX 1.7.1. It used 20,000 independent reference draws and declared an accuracy failure if the maximum standardized mean or standard deviation error exceeded 0.25 or the responsibility error exceeded 0.15.

Diagnostic thresholds differed by method. Jet-Sheaf required $hat(k)<0.70$, Kish ESS of at least 30, and finite draws and weights. Compiler HMC checked $hat(R)<=1.05$, zero divergences, and minimum bulk ESS of at least 50. For Polished INLA, a clean run needed ESS of at least 30 together with either $hat(k)<0.70$ under importance sampling or an acceptance rate of at least 0.20 under its independent Metropolis fallback. Coupled HMC passed whenever replicate estimates were finite and at least 90% of pairs met.

#figure(
  tab(table(
    columns: (1.5fr, auto, auto, auto, auto, auto), align: (left, right, right, right, right, right),
    table.hline(),
    table.header([*Method*], [*Attempts*], [*Crashes*], [*Clean*], [*Clean and accurate*], [*Silent*]),
    table.hline(stroke: .5pt),
    [Jet-Sheaf], [30], [20], [9], [8], [1],
    [Compiler HMC], [30], [0], [9], [7], [2],
    [Polished INLA], [30], [0], [19], [12], [7],
    [Coupled HMC], [14], [0], [14], [2], [12],
    table.hline(),
  )),
  caption: [Self-evaluation counts. The last two columns partition the runs that passed the diagnostic checks. Among the 14 common targets alone, the four methods had 1, 1, 4, and 12 silent failures, respectively.],
) <self>

Jet-Sheaf crashed on 20 of 30 attempts (@self). Eighteen raised a missing `scatter` rule during automatic differentiation and two raised shape errors. On the first blinded mixture the method constructed one local chart and missed nearly all of a component with weight 28.6%. Its estimated Pareto $hat(k)$ was 0.271 and its Kish ESS was 934. Because both diagnostics describe only the weights at sampled locations, neither flagged the missed component.

#block(breakable: false)[
Compiler HMC failed silently twice. On one blinded mixture its maximum $hat(R)$ was 1.0203 and its minimum bulk ESS was 129, but its component discrepancy was 0.216. The compiler did not activate partial noncentering on any of the four rotated hierarchical targets. These are separate observations on different targets. Polished INLA failed silently on 7 of 30 attempts, including three of the four hierarchical cases.
]

Coupled HMC failed silently on 12 of 14 attempts. On the first blinded mixture, 30 of 32 pairs met by the 400-step cap (93.75%) and the median meeting time was four. The standardized mean error was 43.52 and the half-$ell_1$ responsibility error was 20.86. The aggregate records cannot separate effects of the cap from variability of the signed corrections. They provide no evidence that the campaign used the completed-only rule of F-11. Even with all pairs meeting, the bimodal group funnel gave a standardized error of 14.93.

== A separate comparison with finite references

The `apin` Colab benchmark evaluated Numenomics alongside external implementations. On the single-core CPU, the plan specified four chains, a cap of 1,000 draws, 200,000 evaluations, and 60 seconds. Each method had two replicates per target. `RefereeV2` fixed a transformation and functions on a separate calibration sample, split the evaluation sample in half, and estimated the variance of each function across individual reference draws. The 64 functions comprised 32 half-space indicators, 12 hyperbolic tangent projections, 12 products of two such projections, four radial basis functions, and four sign parities.

The benchmark also checked each completed run against an empirical reference distribution for location, rank correlation, projected Wasserstein distance, kernel discrepancy, and target-specific summaries. Each statistic had to pass its upper 99% threshold at each successive reference sample size. At a draw cap of 1,000, the four levels correspond to 15, 62, 250, and 1,000 independent draws. The benchmark calls the third level _Standard_. This decision rule differs from both Bias-ESS and the silent-failure rules above.

#figure(
  tab(table(
    columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    table.hline(),
    table.header([*Target and dimension*], [*Numenomics*], [*BlackJAX NUTS*], [*CmdStan diagonal*]),
    table.hline(stroke: .5pt),
    [Logistic-tail mixture, 8], [220.42], [162.84], [46.89],
    [Rotated multidriver funnel, 16], [1.39], [54.27], [47.84],
    [Twisted banana, 12], [119.17], [116.80], [106.24],
    table.hline(stroke: .5pt),
    [Crossed hierarchy, 20], [16.27], [46.99], [113.72],
    [Laplace mixture, 10], [203.10], [10.98], [22.24],
    [Skewed anisotropic, 64], [302.95], [227.05], [172.44],
    table.hline(),
  )),
  caption: [Minimum Bias-ESS on every single-core validation target (top) and holdout target (bottom) for three selected implementations. Higher values indicate smaller estimated worst relative error. The minimizing function can differ between methods. Each entry uses two runs.],
) <colab>

On the rotated funnel, Numenomics scored 1.39 compared with 54.27 for BlackJAX NUTS (@colab), and neither Numenomics run passed the first level. On the crossed hierarchy, both Numenomics runs reached the second level, scoring 16.27 compared with 113.72 for diagonal CmdStan. That ordering reversed on the Laplace mixture. Reporting a median of ratios across targets, as in the original comparison, obscures these target-level reversals. The archived summaries also omit the paired run-level functional estimates needed to compute uncertainty for the risk contrasts.

On the separate Friends applied panel, Numenomics reached Standard on 0 of 14 attempts across seven models. Four attempts ended in abstention. For the breast cancer Bayesian neural network, median classification accuracy on 114 test cases was 96.1% and Bias-ESS was 0.70. To avoid parameter symmetries, the evaluator computed Bias-ESS on posterior draws of the positive-class probabilities for the first 40 test inputs. Classification can remain unchanged when these probabilities vary substantially. This comparison therefore concerns predictive functionals of the posterior and cannot diagnose the full weight distribution.

The applied runs differed in budget enforcement. On the digits network, median wall times were 58.1 seconds for Numenomics, 940.3 for NumPyro, and 1,191.1 for BlackJAX NUTS. We exclude these results from equal-time comparisons, and we omit the eight-core holdout because its calibration time drifted by 5.46%, exceeding the prespecified 5% limit.

#block(breakable: false)[
Reference construction varied across targets. For each synthetic CPU target in @colab, the reference builder used 4,000 direct draws for calibration and 8,000 for evaluation. Five applied models used stored MCMC pools. On the T4 GPU, the logistic and hierarchical regression references used systematic resampling of importance weights. The evaluator generated separate calibration and evaluation pools but split a single resampled evaluation pool for scoring. Both halves thus depended on the same proposed values and normalized weights. The covariance term in @contamination may therefore persist even if we draw many resamples. The raw batches in Theorem 3 offer an alternative for future runs.
]

A subsequent four-threaded, multi-engine follow-up sweep applied the Section 3 controls across 32 models and nine engines (1,152 runs over four seeds), alongside a 26-model direct-native sweep of 104 runs. The 32 models separated 23 development models from a nine-model out-of-loop canary split containing two held-out `posteriordb` models and seven unsalted orthogonal models.

Three implementation caveats distinguish this descriptive summary from the idealized protocol of Section 3. First, the combined 32-model $times$ 9-engine summary merges separately executed plans: the base competitor sweep, a two-model `nutpie` extraction refresh, and refreshed Cascade dual-mode runs. Because each plan has its own identifier, the merged summary uses distinct benchmark salts and randomized referee draws, unlike a single monolithic nine-method Latin-square execution. Second, although full three-way reference disjointness is the recommended protocol, the sweep's reference builder kept documented exceptions: `posteriordb` targets concatenated null and evaluation chains when forming paired risk contrasts, legacy single-pool targets reused all chains, and `friends` targets permitted overlapping calibration and null populations.

Third, unlike the prescribed `>5%` calibration-drift shard exclusion protocol, this inclusive descriptive summary retains 292/1,152 main runs and 4/104 direct-native runs from shards whose calibration probes exceeded 5% drift. Those retained shards include the BYM2 shard at 8.66% drift, which carries the eight peer timeouts. Excluding quarantined shards leaves the two Cascade modes (91.7% and 90.6%) and `cmdstan_diag_e` (78.1%) as the top three engines by Standard+ attainment. It moves `cmdstan_dense_e` from 67.2% (seventh) to 76.0% (tied fourth alongside `numpyro` and `stanli`, ahead of `nutpie` at 72.8%), shifts `walnutpie` Standard+ attainment from 28.9% to 31.25%, and shifts direct-native median compile time from 0.0286 s to 0.0302 s. Exclusion also removes the single `walnutpie` silent failure, drops silent failures to zero for `cmdstan_diag_e`, `cmdstan_dense_e`, `numpyro`, and `stanli`, and reduces `blackjax_smc` silent failures from 25 to 15.

Within those disclosed boundaries, the controls directly altered interpretation relative to the archived single-core study in @colab. Separating one-time setup from sampling on the 26-model direct-native subset distinguished zero-C++ native compilation (0.0286 s median compile, 0.42 s total) from C++-backed engines (14.6--17.6 s median compile). Keeping unrecorded divergence diagnostics null, never coercing them to zero, prevented `walnutpie` from passing the diagnostic cleanliness gate. Across all 32 models, `walnutpie` reached Standard+ on 37/128 (28.9%) runs yet recorded 0/128 verified diagnostically clean runs. Of the 128 runs, 92 were flagged for failing explicit recorded diagnostic checks (`diag_clean = False`), while the remaining 36 converged runs (35 reliable runs and 1 silent failure) had unknown diagnostic cleanliness because divergence counts are not reported.

Timeout enforcement was not uniform across all 1,152 runs. Five initial suite plans executed with uncapped `peer_timeout_seconds = 0`. In contrast, the explicit 1,800 s per-run peer safety cap (preserved under `package_defaults = True` while `max_seconds` is cleared) was active on the high-dimensional BYM2 (`v08_posteriordb`) and BNN (`v08_bnn`) peer runs and on the refreshed sweeps. That cap cleanly terminated all four replicates of `cmdstan_dense_e` and `blackjax_smc` on the 3,845-dimensional BYM2 spatial target without stalling the shard.

= Discussion and limitations

In the first mixture, NumPyro returned no draws assigned to the minority component. The small $hat(R)$ is consistent with the agreement of the four chains @vehtari2021. A rank check over simulated data would answer a different question @talts2018 @modrak2025sbc. For this particular mixture, we would estimate the error of the posterior mean responsibility for the minority component. We would choose that component by its known mixture weight before inspecting the chains. Choosing the component with the largest observed discrepancy would require accounting for selection.

A reference can be precise enough to compare samplers even when it is too noisy to estimate either risk precisely. The reason is the shared product in @paired. If two methods have similar biases, the reference contribution to their difference can be small. For a method that misses a component and another that recovers it, the difference in biases may instead dominate the variance. In that case more runs against the same reference have diminishing value.

For a benchmark with stored reference draws @magnusson2025posteriordb, we first establish how those draws were generated, since dividing one Markov chain into consecutive batches need not remove their covariance. When independent posterior draws are available, we allocate disjoint subsets to calibration and evaluation, prespecify the test functions and a practically relevant risk difference, and organize the comparison into independent blocks.

In each block $j$, we draw a fresh pair of reference batches, run both methods under the same budget, and compute the paired contrast $Delta_j$ in @paired. For $J$ independent, identically distributed blocks with finite variance, a large-sample 95% confidence interval is $macron(Delta) plus.minus 1.96 s_Delta / sqrt(J)$, where $s_Delta$ is the sample standard deviation across blocks. This block design propagates reference uncertainty, whereas resampling sampler runs against a single fixed reference pair produces only a conditional assessment. When exact draws are unavailable, independent raw importance batches provide a contrast on the common $Z^2$ scale.

The precision depends on the number of independent blocks. For example, 16 runs per method in eight blocks give only eight independent contrasts. Given a pilot estimate $s_Delta$ and a desired half-width $h$, the normal approximation suggests $J approx (1.96 s_Delta/h)^2$ blocks at the same block size. This approximation can be poor for small $J$ or heavy-tailed contrasts. We would report intervals for the prespecified contrasts before converting risks to ESS. For a function chosen after inspection, independent evaluation data allow us to estimate its risk conditional on selection @taylor2015statistical.

Jet-Sheaf gave one silent failure in 30 attempts, one in ten completed runs, and one in nine runs with clean diagnostics. None of these fractions estimates the prevalence of silent failures among models used in practice. The campaigns selected difficult targets and applied different diagnostic criteria. They provide no controlled comparison of coverage-guided and random search. The Colab results likewise describe individual runs and targets. We recommend reporting predictive performance separately from posterior accuracy and applying the four Section 3 controls: disjoint reference allocation, practitioner parity, phase-split timing, and orthogonal holdouts. Benchmarks should also record computation spent on compilation, adaptation, and sampling separately for each method.

For coupled estimators we recommend retaining replicate estimates, observed meeting times, and censoring indicators. If a pair has yet to meet at the cap, we know only that its meeting time exceeds the cap. Substituting the cap for the meeting time in an $L$-lag convergence bound @biswas2019estimating can underestimate the contribution of the unobserved tail. The replicate estimates permit an assessment of dispersion and the influence of individual pairs. The missing fraction alone cannot justify dropping pairs. When a bound on the survival tail is available, @tail gives an explicit cost of truncation. Without such information the bias from a fixed cap remains unresolved.

== Reproducibility

Run `make pdf` in the paper directory to compile the manuscript with Typst 0.15.1. The command `make analyze` regenerates the figures with R 4.6.1 and ggplot2 4.0.3; the two analytical figures require no simulation, while the R script sources `shared/R/scholz_theme.R` and calls `python3 code/verify.py --counts` to reproduce the historical Bayes-AFL counts.

Two Bayes-AFL snapshot files remain in the papers repository under `03-bayes-afl/results/`: `sota_posteriordb.csv` and `panel_programs.json` (whose first entry supplies the mixture weight). Reproducing the full historical counts requires restoring `bayes_afl_self_redteam.json` from commit `db47e0e^` of the papers repository and `data/colab_runs/` from commit `5bfc558` of the evaluation (`apin`) repository before running `verify.py`. Running `make verify` invokes `code/verify.py` against that restored `data/colab_runs/` snapshot from commit `5bfc558` of `apin` to reproduce @colab along with the historical single-core validation and holdout, eight-core holdout, and Friends applied summaries.

The external generator uses base seeds 10000, 80000, 90000, and 50000 in the suite order of @figfail, adding 1000 per zero-based target index. For posteriordb, the base seeds are 5000 for initialization, 5100 for NUTS, and 6000 for Pathfinder, plus the zero-based model index. The script `run_sota_posteriordb.py` specifies the remaining offsets. The CPU reference builder uses seed 17.

The self-evaluation archive lacks a complete seed schedule. We can reproduce the analysis of the recorded runs but cannot replay their generation exactly.

The command `make audit` rebuilds the imported modules in the companion Lean 4 formalization and prints their axiom dependencies. Within the formalization, `Cascade.Certificates.RefereeRisk` verifies the expectation identities of @estimand, `Cascade.Certificates.RefereeWeightedRisk` checks @variance, @paired, @contamination, the raw importance identities, and the four-outcome example, and `Cascade.Bridges.CoupledCensoring` verifies the two-state construction and both cap policies. The audit file `code/Audit.lean` lists the individual declarations for @audit.
