# Related methods and benchmark scope

Citation keys refer to the manuscript bibliography and the two BibTeX collections in this directory.

## Step size and trajectory length

WALNUTS (`bou-rabee2026walnuts`, `bourabee2025walnuts`) chooses dyadic leapfrog steps within an orbit. Tran et al. (`tran2026locally`) study local error criteria. GIST (`bou-rabee2026gist`, `bou-rabee2024localgist`) treats the tuning choice as an auxiliary variable and accounts for its conditional probability in reverse. Delayed rejection (`modi2024delayed`, `turok2024sampling`) tries a finer step after rejection. Kleppe (`kleppe2022connecting`) instead uses state-dependent events in continuous time.

The two-level control in Paper 02 uses an endpoint energy guard and a reverse check. The NUTS comparisons use BlackJAX (`cabezas2024blackjax`), nutpie and CmdStan. The experiments did not run WALNUTS or the published delayed-rejection kernels.

## Stiffness and splitting

Chao et al. (`chao2015exponential`) integrate a global Gaussian approximation. RMHMC and SoftAbs (`girolami2011riemann`, `betancourt2013general`) use position-dependent metrics. Dense factorizations can cost O(d³) per step. For background on splitting and processing see `blanes2014numerical`, `blanes2021symmetrically` and `bou-rabee2018geometric`.

Paper 02 freezes the quadratic term for one segment. Building the basis costs m Hessian-vector products, O(m²d) orthogonalization and an O(m³) eigensolve. Each modal rotation costs O(md). The residual still needs full-precision gradients. The oscillator isolates a fixed stiff subspace. The wall and gated funnel test whether the same strategy works when curvature changes along the path.

## Precision and parallel chains

Solinas et al. (`solinas2026neural`) study finite-precision Metropolis bias. Paper 02 proves a real-arithmetic statement for a quantized force. Its L4 experiment measures native bf16 matrix products on dense logistic regression. The standard CPU suite quantizes inputs and gradients around an fp64 density, so its quarter-cost assumption needs separate validation for each workload.

For accelerator scheduling see `sountsov2024running` and `dance2025efficiently`. ChEES and SNAPER (`hoffman2021chees`, `sountsov2022snaper`) adapt trajectory lengths across parallel chains. Paper 02 uses a ChEES heuristic during warmup and freezes the distribution of segment counts before sampling.
