# When eight guesses beat a tree of 31 proposals

On a Tesla T4, one chain took 2.743 seconds to run 1,750 transitions on a 1.15M-row meta-regression. We cut that to 0.812 seconds by guessing the next eight decisions and checking the proposals together. A tree that covered every possible decision for five steps took 1.335 seconds.

On logistic regression with $N = 100{,}000$ rows, the tree won. The difference comes down to how many of those guesses we could use and what each batch cost.

## What the GPU checks

We fit a Laplace approximation once. Each Hamiltonian Monte Carlo (HMC) proposal takes $L_{\text{draft}} = 12$–$16$ leapfrog steps with the frozen approximation, so it needs zero target gradients after fitting. The endpoint still faces a Metropolis test using the true Hamiltonian. This correction gives detailed balance in real arithmetic.

Linear lookahead drafts $K$ steps along one path. If we assume every proposal succeeds, the first rejection ends the batch. We record the unchanged position and throw away the later proposals because they started from the wrong state.

In the timed runs we let the surrogate predict rejections too. For a change $\Delta \tilde H$ in surrogate potential plus kinetic energy, we predict acceptance if a uniform draw $u$ falls below $\min(1,\exp(-\Delta \tilde H))$. We check the proposals in order against $\min(1,\exp(-\Delta H))$ using the true energy change and the same $u$. When both tests reject, the draft and the chain stay put, so we can use the next proposal. At the first disagreement we keep the true outcome and restart. Each transition index has its own momentum and uniform draw, so we can reuse the draws for the discarded steps.

The binary tree drafts both outcomes at every level. All nodes at a given depth use the same draws. A depth-$D$ tree checks $2^D - 1$ proposals together and follows the verified branches for $D$ transitions per full batch. At $D = 5$ that costs 31 evaluations even if every prediction would have been right.

## Where the time went

We ran four JAX chains one after another in single precision. Each warm time includes 350 discarded transitions and 1,400 retained draws per chain, excluding compilation and setup. We screened runs for a maximum $\hat R < 1.02$ and a minimum pooled bulk effective sample size (ESS) of at least 100. We divided the smallest bulk ESS across coordinates by the total sampling time for all four chains.

On the four large targets in our six-model suite, switching to serial surrogate HMC already gave 5.86×–8.50× the speed of tuned unbatched BlackJAX HMC and 19.68×–56.42× the speed of the No-U-Turn Sampler (NUTS). To see what batching added, we kept the surrogate fixed.

On the 100,000-row logistic regression with 128 parameters, the tree took 0.328 seconds per warm chain, a 1.58× speedup over serial. Linear ($K = 8$) reached 1.31×. Including compilation, the four chains took 17.19 seconds for the tree, 14.13 for serial and 13.63 for linear. The cold tree still ran 1.85× faster than HMC and 4.97× faster than NUTS.

Across those four large targets the tree ranged from 0.91× to 1.58×. On the 100,000-row Poisson mixed model with 64 parameters, evaluating one log density was cheap enough that drafting five levels lost time. Linear managed 0.30×–0.76× on the three large targets besides logistic regression. On the neural network and Eight Schools controls it fell to 0.11× and 0.08×. Neither speculative method passed our diagnostic screen on those controls or Covertype.

On logistic regression the tree produced 2,570.7 minimum bulk effective samples per second, 15.7× HMC and 20.3× NUTS. On the 100,000-row curved Student-$t$ model with 32 parameters, it reached only 0.36× HMC. That target passed our study screen but had $\hat R = 1.017$ and tail ESS of just 82–83 for the speculative runs. I would want longer chains before trusting that comparison.

## Why the larger run favored linear lookahead

We fit a logistic regression to predict whether an interval covered the simulated effect. The OSF simulation archive (xgkzv) has $N = 1{,}152{,}000$ rows and $d = 60$ columns, a 276.5 MB design matrix. Linear accepted 96.45% of proposals. Its predictions agreed with the final decisions even more often ($\hat{q}_{\text{post}} = 0.9679$). We kept 7.11 steps per batch on average. A standalone check at $B = 31$ cost $1.25\times$ as much as one at $B = 8$.

That gave linear a 3.38× warm gain over the serial surrogate and the tree 2.05×. Against unbatched NUTS the linear time ratio was 112.76×. The effective sample rate was 94.4 per second, or 23.3× NUTS. Even with 96% acceptance, the surrogate methods yielded only about 5% effective draws in the slowest coordinate (291–312 / 5,600).

## Where replay diverges

Our matched-arithmetic `float64` CPU tests gave `0.00e+00` position difference. Even in double precision, a dense batched matrix product can round differently. On the T4, matrix–vector and matrix–matrix products can sum in different orders. At $N = 10^5$–$10^6$ and $|\log \tilde{p}|$ around $10^5$, one `float32` ULP is about $8 \times 10^{-3}$ nats, rising to $0.03$–$0.06$ on OSF.

We saw 1-ULP coordinate differences from step 0. The first different decisions came at steps 18–57 on Covertype and 72 on logistic regression. After that the chains could be testing different proposals. The 132–168 disagreements in 7,000 OSF transitions include those downstream effects. The largest coordinate gap was 1.98 on Covertype. On the three large suite targets passing our screen, independent NUTS comparisons gave maximum absolute z-scores of 2.05–2.94 and median SD errors of 1.0%–2.6%. OSF used the timed NUTS run as its reference.

## What I would benchmark next

For throughput across many chains, I would first batch independent chains. On logistic regression, evaluating log densities and gradients together took 0.449 ms at $B = 1$ and 1.088 ms at $B = 31$. At $L = 5$ that suggests about 5,700 transitions/s or 2,000 bulk ESS/s compared with the tree's measured 2,571. If 31 serial surrogate chains cost one tree batch, they could reach about 33,000 transitions/s. Both projections need a timed run.

If $A$ maps centered position and momentum through one quadratic leapfrog step, we can precompute $A^L$ and replace 12–16 updates with one $2d \times 2d$ matrix product. A Laplace independence sampler could check $B$ proposals without discarding branches, though its acceptance could differ from the 90%–96% we saw with HMC. I would also compare our diagonal mass $M^{-1} = \text{diag}(H_{\text{MAP}})^{-1}$ (with curvature floors where needed) with a dense Cholesky factor of $H_{\text{MAP}}$, where $H_{\text{MAP}}$ is the potential’s Hessian at the fitted mode. I’d start with Covertype ($\hat{R} = 1.180$ for the tree).

## What happens if a discarded proposal fails?

Suppose the second prediction is wrong and the eighth proposal gives a non-finite log density. The serial chain would never have evaluated that eighth proposal. A separate Rust implementation checks results as it reaches them. If a batch fails, it retries one endpoint at a time through the first disagreement. In this example it keeps the corrected second step without ever retrying the eighth.

The Rust version also checks that both log densities and both kinetic energies are finite. It computes the log acceptance ratio as
$$
(\ell_{\text{prop}} - \ell_{\text{curr}}) + (K_0 - K_1),
$$
where $K_0$ and $K_1$ are the initial and final kinetic energies. The timed JAX runs used $(\ell_{\text{prop}}-K_1)-(\ell_{\text{curr}}-K_0)$. When $|\ell| \approx 10^5$ dwarfs the kinetic energies, rounding those two large totals can wipe out a small kinetic difference. Subtracting the kinetic energies separately avoids that loss.

## Which results apply to other samplers?

A window sampler can advance independent chains in lockstep. One GPU call gets the initial log density and gradient for every chain. Each window of $L$ positions reuses the gradient at the selected position and needs $L-1$ new calls. That gives $1 + T(L-1)$ batched calls over $T$ windows. Choosing a position from a window changes the sampling rule, so the T4 timings above do not tell us how fast this sampler runs.

A Lean 4 proof covers a different schedule for delayed acceptance, where a proposal must pass a cheap screen and a correction test. It assumes each proposal will fail and drafts from the same position until verification finds an acceptance. All preceding rejections leave the chain there, so the serial sampler would test the same proposals. We keep the accepted step and start over from its new position. For any positive batch size and finite run, the proof gives the same sequence and final state, or the same first error, as serial execution. It assumes both schedules use the same function of state and step index. It doesn't prove that the T4 kernels round alike or that the two HMC schedules above replay exactly.
