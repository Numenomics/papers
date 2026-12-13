# Latent Gaussian models and joint importance correction

## Choosing a block

In Eight Schools (Rubin 1981), a change in the group scale changes the curvature of all eight school effects. Reparameterization can ease sampling on this funnel (Neal 2003, Betancourt & Girolami 2015, Papaspiliopoulos, Roberts & Sköld 2007, Gorinova, Moore & Hoffman 2020). HMC and NUTS still sample the joint vector (Hoffman & Gelman 2014, Carpenter et al. 2017, Cabezas et al. 2024). PosteriorDB provides reference draws for comparing parameterizations (Magnusson et al. 2025).

INLA uses the conditional mode and precision of a latent Gaussian field to approximate the hyperparameter marginal (Rue & Held 2005, Rue, Martino & Chopin 2009, Rue et al. 2017). Low-rank variational corrections can improve latent means (Van Niekerk et al. 2023, Van Niekerk & Rue 2024). The nested Gaussian baseline in Paper 08 omits those corrections.

TMB lets the user name the random effects (Skaug & Fournier 2006, Kristensen et al. 2016). Adaptive Gauss–Hermite quadrature integrates over the remaining coordinates (Tierney & Kadane 1986, Liu & Pierce 1994, Stringer, Brown & Stafford 2023). Large-sample quadrature results (Bilodeau, Stringer & Tang 2024) leave a separate question about error when the latent dimension grows with sample size (Shun & McCullagh 1995).

## Which density determines the answer?

Embedded Laplace differentiates an approximate marginal for HMC (Margossian, Vehtari, Simpson & Agrawal 2020, Margossian 2023). MCMC-INLA and IS-INLA call INLA while exploring a subset of parameters (Gómez-Rubio & Rue 2018, Berild et al. 2022). An accurate outer integral can still inherit conditional approximation error.

Importance corrections for Gaussian latent approximations predate this work (Shephard & Pitt 1997, Durbin & Koopman 1997, Richard & Zhang 2007). Here the solver freezes a proposal $q(θ,x)=q(θ)q(x∣θ)$ and evaluates the original joint density at each draw. With full support and exact proposal marginals, the average raw weight estimates the normalizing constant without bias. Taking its logarithm, smoothing weights or normalizing them changes the estimator.

Pseudo-marginal MCMC (Andrieu & Roberts 2009) and delayed acceptance (Christen & Fox 2005) offer other ways to use approximations. The paper’s IMH comparison uses a single acceptance ratio with fresh candidates.

## Assessing the proposal

Variational inference and Pathfinder also construct proposals from derivatives (Kucukelbir et al. 2017, Giordano et al. 2018, Zhang et al. 2022). Pareto smoothing measures tail behavior among observed weights (Yao et al. 2018, Vehtari et al. 2024). A small fitted shape cannot exclude an unvisited mode or establish that the weight variance is finite.

Defensive mixtures (Owen & Zhou 2000) broaden coverage. A Student component alone cannot bound the density ratio for every target. Multiple importance sampling can combine proposals centered in different basins (Veach & Guibas 1995, Cornuet et al. 2012, Elvira et al. 2019). Scrambled quadrature (Owen 1995) and Stein control variates (Oates, Girolami & Chopin 2017, Briol et al. 2019) address integration error within the region the draws reach.

See the [bibliography](../manuscript/references.bib) and [paper](https://papers.numenomics.com/html/08-polished-blackbox-inla.html).
