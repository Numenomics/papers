# Reading notes for Paper 09

Citation keys refer to `manuscript/references.bib`.

## Moment constraints

The generalized moment problem provides the positive semidefinite moment and localizing matrices. On a cube, summing the localizers gives $d-\|x\|^2$, the Archimedean condition used in the convergence proof. For disconnected components, products of feasible truncated moment vectors preserve additive objectives. For overlapping cliques, the finite-order bound can widen when a Stein equation needs moments outside the retained supports.

`schmudgen1991kmoment`, `putinar1993positive`, `curto1996solution`, `lasserre2001global`, `lasserre2002bounds`, `parrilo2003semidefinite`, `laurent2009sums`, `lasserre2009moments`, `blekherman2012semidefinite`, `nie2014optimality`, `henrion2020moment`, `lasserre2018optimal`, `lasserre2006convergent`, `waki2006sums`, `magron2023sparse`, `bertsimas2005optimal`.

## Integration by parts

A Stein test in coordinate $i$ needs to vanish on the faces $x_i=\pm1$. This gives the same kind of linear constraints used in Stokes volume calculations (`tacchi2022stokes`). The matrix bootstrap also combines integration by parts with positivity (`lin2020bootstraps`, `kazakov2022analytic`). Here the odd-power tests rule out mass on the faces, which lets the interior distributional identity determine the entire probability law.

Stein discrepancies and control variates use related identities to assess samples or reduce variance. A chain can miss a mode even when its local diagnostics look satisfactory (`hoffman2014no`). Variational inference (`blei2017variational`) measures approximation quality through an optimization objective.

`stein1972bound`, `barbour1990stein`, `assaraf1999zero`, `gorham2015measuring`, `liu2016kernelized`, `chwialkowski2016kernel`, `gorham2017measuring`, `oates2017control`, `ley2017stein`, `barp2019minimum`, `anastasiou2023stein`, `south2023regularised`.

## Stationary measures

For a polynomial diffusion, the expectation of the generator applied to a test function vanishes at stationarity under the appropriate integrability conditions. For the posterior on a cube we instead integrate a first derivative against the unnormalized density. The boundary factor contributes to the polynomial degree.

`kuntz2016bounding`, `fantuzzi2016bounds`, `ghusinga2017exact`, `dowdy2018bounds`, `kuntz2019bounding`, `kuntz2021stationary`, `holtorf2024tighter`.

## Numerical verification

A solver supplies candidate multipliers and factors. Rebuilding $BB^\top$ exactly ensures positive semidefiniteness. Each monomial has magnitude at most one on the cube, so the coefficient norm bounds the residual contribution. For a surrogate with uniform log-density error $\delta$, the Hilbert metric bound gives an additional $\operatorname{osc}(f)\tanh(\delta/2)$ (`atar1997exponential`). An observed maximum over finitely many test points cannot establish this uniform error.

`andersen2000mosek`, `boyd2004convex`, `jansson2008rigorous`, `peyrl2008computing`, `odonoghue2016conic`, `diamond2016cvxpy`, `roux2018validating`, `magron2019algorithms`, `odonoghue2021operator`, `goulart2024clarabel`, `makino2003taylor`, `moore2009introduction`, `tucker2011validated`, `trefethen2013approximation`.
