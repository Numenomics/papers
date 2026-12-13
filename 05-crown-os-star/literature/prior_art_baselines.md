# Prior work on piecewise rejection sampling

## Which bounds can the sampler reuse?

Gilks and Wild (1992), Hörmann (1995), Hörmann, Leydold and Derflinger (2004), and Martino and Míguez (2010, 2011) build univariate rejection envelopes. Multivariate tangent methods include Leydold (1998), Evans and Swartz (1998), and Görür and Teh (2011). The logistic active-subspace experiments use this last idea for the upper plane. Concavity makes a tangent valid everywhere.

OS\* (Dymetman, Bouchard and Carter, 2012) refines a proposal that dominates the target. In Paper 05 the partition freezes before sampling. The same mixture can then supply many independent proposals, even when each child has a different slope from its parent. A\* sampling (Maddison, Tarlow and Minka, 2014) couples regional maxima through a Gumbel process on a fixed base measure. Changing that base within a search would require a separate coupling argument.

## How does a slope affect the proposal?

The Moore rejection sampler (Sainudiin and York, 2006, 2013) uses interval enclosures on compact boxes. Repeated occurrences of the same variable can widen the interval (Neumaier, 1990, Kearfott, 1996, Moore, Kearfott and Cloud, 2009). Beutner, Ong and Zaiser (2022) use interval and linear bounds for probabilistic programs.

CROWN (Zhang et al., 2018), DeepPoly (Singh et al., 2019) and auto_LiRPA (Xu et al., 2020) propagate affine bounds through supported operations. For a factorized Gaussian prior, multiplying by $\exp(a^\top x+c)$ shifts each mean by $\sigma_j^2 a_j$. The conditional proposal on an axis-aligned box consists of independent truncated normals (Robert, 1995). With a uniform base the corresponding factors are truncated exponentials. On an unbounded domain the evidence upper bound must also include the mass of the exterior envelope.

## What do the comparisons measure?

NUTS (Hoffman and Gelman, 2014) estimates posterior expectations using correlated draws. The paper compares its effective sample size with the number of accepted proposals. Nested sampling (Skilling, 2006) and SunBURST (Wolfson, 2026) address evidence estimation. The benchmark uses tempered SMC for a stochastic estimate of log evidence.

Other routes to exact simulation require different model information. Coupling from the past (Propp and Wilson, 1996, Murdoch and Green, 1998, Kendall, 2004) needs a suitable coupling. Exact diffusion simulation and ScaLE (Beskos and Roberts, 2005, Pollock et al., 2020) use bounds on diffusion quantities. See the [manuscript bibliography](../manuscript/references.bib) and [additional references](prior_art_baselines.bib).
