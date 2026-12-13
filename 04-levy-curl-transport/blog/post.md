# Why subordinated Lévy steps and curl drifts didn't help our SMC bridges

On the first Rosenbrock run, we knew the answer was $\log Z = 0$. Our bridge returned $-2.557$ nats. The final weights gave an effective sample size (ESS) of 20.7% and a Pareto $\hat{k}$ of 0.488, comfortably below the usual single-step importance sampling guideline. Of the 1,024 particles we started with, only 90 had descendants.

## What the weights forget

Our bridge can copy particles with high weights. At each resampling step it selects parents in proportion to $w^{\lambda_k}$ and leaves each copy with $w^{1-\lambda_k}$, where $\lambda_k \in [0, 0.75]$. That spreads weight across copies. Counting how many original particles still have descendants tells us how much of the starting population those copies represent.

On `rosenbrock_10d`, the combined adaptive Lévy-curl bridge resampled an average of 22.8 times in 24 steps. We disabled resampling on the last step. Across four seeds the minimum pre-clone ESS averaged 5.5%, the maximum pre-clone $\hat{k}$ averaged 0.88 and ancestor survival averaged 6.7%.

Terminal ESS averaged 12.5%, about $68\times$ the plain Gaussian bridge's $0.18\%$. Mean terminal $\hat{k}$ was 0.6669, just below the 0.668 guideline at $N = 1024$. Two of the four runs exceeded it. Across the 160 main runs, a modest terminal tail estimate sometimes accompanied a large error.

All 16 adaptive Rosenbrock runs underestimated $\log Z$. The four runs with both Lévy noise and curl averaged $-2.153$ nats of error. On `neals_funnel_10d` the same configuration averaged $-0.543$ nats with $8.5\%$ ancestor survival. We now read the terminal weights alongside the pre-clone diagnostics and the ancestry counts.

## Did either change help?

With $K = 24$ steps and $N = 1024$ particles, we ran a matched $2 \times 2$ experiment on nine 10D targets. We paired runs by seed and counted how often each change lowered $|\log \hat{Z}|$. Four seeds and two settings of the other factor gave 72 comparisons per change.

Capped $\alpha_k$-stable subordination beat Gaussian noise ($\alpha_k \equiv 2$) in 24/72 pairs (33%), 12/36 each with and without curl. It won 0/4 on `student_t_far6_10d` with curl and 0/4 on both `twisted_banana_10d` and `neals_funnel_10d` without it. Curl won 36/72 (50%), split between 17/36 under Gaussian noise and 19/36 under subordination.

## Why the typical step got smaller

We used Chambers–Mallows–Stuck to draw a random scale. In whitened coordinates the conditional variance was

$$\sigma_k^2 = 2 (\Delta t_k)^{2/\alpha_k} \tau_k^{\text{cap}}, \qquad \tau_k^{\text{cap}} = \text{clip}(\tau_k, 10^{-4}, \tau_{\max})$$

The planner blended the initial cap of 8.0 toward values in $[3.5, 6.0]$. At $\Delta t_k = 1/24$, the factor $(\Delta t_k)^{2/\alpha_k - 1}$ is $0.30$ at $\alpha_k = 1.45$ and $0.51$ at $\alpha_k = 1.65$. For those indices and illustrative caps of 3.5 and 6.0, $P(\tau > \tau_{\max})$ ranges from $5.0\%$ to $14.7\%$. Median conditional variance is only $0.27\times$–$0.45\times$ Brownian variance, with means of $0.41\times$–$0.72\times$.

The cap removes the power-law tail. We'd need a Gaussian control with matched step variance to separate the effect of smaller steps from the effect of random scales. On `aniso_rot_gauss_10d` ($\kappa = 400$), `Adapt. Lévy (No Curl)` beat the control on $4/4$ seeds, with RMSE $0.057$ versus $0.196$. Curl alone also won all four pairs. Together they scored $0.212$.

## What curl cancels

For a spatially constant skew matrix $\tilde{J}_k = -\tilde{J}_k^\top$ and the true score $s_k = \nabla \log \tilde{\gamma}_k$, the trace of the skew matrix times the symmetric Hessian vanishes. Hence $\nabla \cdot (\tilde{J}_k s_k) \equiv 0$. Since $(\tilde{J}_k s_k)^\top s_k \equiv 0$, we get

$$\nabla \cdot (\tilde{\gamma}_k \tilde{J}_k s_k) \equiv 0.$$

For smooth untamed scores this cancels the leading curl contribution in the small-$h$ expansion of $\mathbb{E}[\log G_k \mid x_{k-1}, \tau_k]$. Our code scales down steep scores by a factor that depends on position. Its derivative introduces another term. The identity alone can't explain the four-seed results.

## Why the log scale matters

With a frozen plan and full-support densities, the path weights and resampling correction give $\mathbb{E}[\hat{Z}_N] = Z$ at finite $K$ and even $N$. Taking logs changes that guarantee.

On `cauchy_shifted_10d` ($\nu = 1.0$), the adaptive base has $\nu_0 \in [2.2, 3.5]$, so $\nu_0 \ge 2\nu = 2.0$. With bounded drift and capped scales, too few paths reach the far tail. Those that do must carry enough weight to recover its mass in expectation. The path weight has $\mathbb{E}[W^2] = \infty$. Even after resampling, the estimated mass beyond radius $r$ has mean of order $r^{-\nu}$ but is positive with probability at most $O(r^{-\nu_0})$ for fixed particle and step counts. By Cauchy–Schwarz, its second moment grows at least as fast as $r^{\nu_0-2\nu}$. Since $\nu_0 > 2\nu$ here, the full evidence estimate has infinite variance.

Mean terminal $\hat{k}$ ranged from 0.46 to 0.71. The four-seed RMSEs of 0.077 for `t-Base Gauss (No Curl)` and 0.152 for dynamic $\alpha_k < 2$ without curl measure **log** evidence error. The second-moment argument doesn't apply to those errors.

## Where accuracy improved

The four adaptive variants shared a fitted Student-$t$ base, an energy-spread $\beta_k$ schedule, antithetic pairs and partial resampling. Compared with the plain Gaussian bridge, they cut Rosenbrock RMSE from $5.213$ to $1.978$–$2.331$ and Gaussian mixture RMSE from $0.553$ to $0.202$–$0.305$. Fitting and running the bridge took an average of $0.28$–$0.69$ s across adaptive configurations on CPU after warm-up. The first Gaussian runs took $6.7$–$10.7$ s including XLA compilation.

On Neal's funnel the combined bridge trailed BlackJAX random-walk SMC on evidence RMSE ($0.896$ for SMC) and NUTS on sliced distance. The budgets differed, and SMC used an untuned $0.5/\sqrt{d}$ proposal.

On `blr`, the Laplace configuration reduced RMSE from $256.5$ to $0.108$ nats. It also changed the initial base scale and degrees of freedom. Direct `Laplace t5 IS` ($K = 0$) did better still at $0.015$ with $1/50$ as many rollout evaluations ($1{,}024$ densities versus $51{,}200$ values and gradients).

On `eight_schools_noncentered` ($\log Z = -32.004$), direct IS scored $0.857$ RMSE with ESS $0.8\%$ and $\hat{k} = 1.22$. The Laplace Lévy-curl bridge scored $0.474$ versus $1.359$ for its Gaussian counterpart. Each won two pairs. Dropping Gaussian seed 1 from both leaves Gaussian ahead on the other three seeds, $0.42$ versus $0.54$.

## What could we change about the base?

For the shifted Cauchy, we'd try starting from a Cauchy too. A Student-$t$ reference with the same tail decay as the target would remove the mismatch behind the infinite-variance argument. We'd still need to check whether the variance is finite.

When modes are far apart, we could centre a radial map on each mode we find and include a broad component in the mixture $q$ in case we miss one. We'd then temper the difference $\log \pi - \log q$ between the target and mixture log densities. Replicas could propose swaps between neighbouring temperatures, alternating even and odd pairs in a fixed order.

A particle could also jump from one mode to another by keeping its latent coordinates and switching maps. With symmetric proposals, the Metropolis rule applied to the chart probabilities at those coordinates gives detailed balance. We can also make each map twice continuously differentiable, even at its centre, by using a $C^2$ scale function of squared distance. Neither calculation tells us how often particles would change modes. Our JAX experiment tested capped noise and curl with the same adaptive base in all four variants.
