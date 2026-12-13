# Reading guide for model comparison graphs

## Ratios across dimensions

Meng and Wong (1996) derive the optimal bridge function for two densities on a common space. Chen and Shao (1997) treat ratios across dimensions. Carlin and Chib (1995), Godsill (2001), and Barker and Link (2013) explain how auxiliary variables connect models. Here each edge needs only the two endpoints' private coordinates. Integrating out a proper conditional pseudo-prior preserves each normalizer. Its tails and fit still affect overlap, and direct importance weights can have infinite variance.

Green (1995) and Karagiannis and Andrieu (2013) use dimension-matching moves within a chain. Gelman and Meng (1998), Zhou et al. (2016), and Mlikota and Schorfheide (2022) describe paths between distributions. In the graph, tempering is one way to estimate a difficult edge. Independent bridge sampling (Gronau et al., 2020) and nested sampling (Skilling, 2006) estimate each model's evidence separately.

## Cycles and uncertainty

Bennett (1976) and Shirts and Chodera (2008) derive two-state and multistate estimators. Wang et al. (2013, 2015) use redundant paths to check free-energy differences. Xu (2019) studies allocation across edges, Yang et al. (2020) study network design, and Ding and Drohan (2024) impose cycle consistency in Bayesian MBAR.

For an edge from $i$ to $j$, the target is $\log Z_j-\log Z_i$. The weighted projection in Jiang et al. (2011) fits these differences to a single set of vertex values. Cook (1977) and Belsley, Kuh, and Welsch (1980) give the regression diagnostics behind edge deletion. With diagonal precision, the reduction in weighted residual sum of squares is $w_e r_e^2/(1-H_{ee})$ when $H_{ee}<1$. Shared draws can correlate edge errors, so the manuscript also derives the profile score for a full covariance matrix.

## What the controls test

A spanning tree estimates all contrasts without a redundant path. Adding chords makes cycle checks possible. Edges in a two-edge cut still tie, and a common shift on one side of the cut leaves every cycle sum unchanged. The independent Warp-III comparator tests whether the cost of those checks pays off in estimation accuracy. The factored bridge tests whether an analytically removable block accounts for the gain. Pilot selection and independent execution address the reuse of noise in adaptive decisions (Taylor and Tibshirani, 2015).
