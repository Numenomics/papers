# When eight guesses beat a tree of 31 proposals

On a Tesla T4, one chain took 2.743 seconds to run 1,750 transitions on a 1.15M-row meta-regression. We cut that to 0.812 seconds by guessing the next eight decisions and checking the proposals together. A tree that covered every possible decision for five steps took 1.335 seconds.

On logistic regression with $N = 100{,}000$ rows, the tree won. The difference comes down to how many of those guesses we could use and what each batch cost.

## What the GPU checks

We fit a Laplace approximation once. Each Hamiltonian Monte Carlo proposal takes $L_{\text{draft}} = 12$–$16$ leapfrog steps with the frozen approximation, so it needs zero target gradients after fitting. The endpoint still faces a Metropolis test using the true Hamiltonian. This correction gives detailed balance in real arithmetic.

With linear lookahead we draft $K$ steps in sequence. The approximation and the target use the same uniform draw to decide whether to accept. When they disagree, we keep the corrected step and start a new batch. A correctly predicted rejection lets us continue.

The binary tree drafts both outcomes at every level. A depth-$D$ tree checks $2^D - 1$ proposals together in `log_prob_batch` and returns $D$ transitions per full batch. At $D = 5$ that costs 31 evaluations even if every prediction would have been right.

## Where the time went

We ran four chains one after another in `float32`. On the four large targets in our six-model suite, switching to serial surrogate HMC already gave 5.86×–8.50× the speed of tuned unbatched BlackJAX HMC and 19.68×–56.42× the speed of NUTS. To see what batching added, we kept the surrogate fixed.

On `logreg_100k_d128` the tree took 0.328 seconds per warm chain, a 1.58× speedup over serial. Linear ($K = 8$) reached 1.31×. Including compilation, the four chains took 17.19 seconds for the tree, 14.13 for serial and 13.63 for linear. The cold tree still ran 1.85× faster than HMC and 4.97× faster than NUTS.

Across those four large targets the tree ranged from 0.91× to 1.58×. On `poisson_glmm_100k_d64` a single `log_prob` call was cheap enough that drafting five levels lost time. Linear managed 0.30×–0.76× on the three large targets besides logistic regression. On the neural network and Eight Schools controls it fell to 0.11× and 0.08×. Neither speculative method passed our diagnostic screen on those controls or Covertype.

On logistic regression the tree produced 2,570.7 minimum bulk effective samples per second, 15.7× HMC and 20.3× NUTS. On `curved_student_t_100k_d32` it reached only 0.36× HMC. That target passed our study screen but had $\hat R = 1.017$ and tail ESS of just 82–83 for the speculative runs. I would want longer chains before trusting that comparison.

## Why the larger run favored linear lookahead

The OSF simulation archive has $N = 1{,}152{,}000$ rows and $d = 60$ columns, a 276.5 MB design matrix. Linear accepted 96.45% of proposals. Its predictions agreed with the final decisions even more often ($\hat{q}_{\text{post}} = 0.9679$). We kept 7.11 steps per batch on average. A standalone check at $B = 31$ cost $1.25\times$ as much as one at $B = 8$.

That gave linear a 3.38× warm gain over the serial surrogate and the tree 2.05×. Against unbatched NUTS the linear time ratio was 112.76×. The effective sample rate was 94.4 per second, or 23.3× NUTS. Even with 96% acceptance, the surrogate methods yielded only about 5% effective draws in the slowest coordinate (291–312 / 5,600).

## Where replay diverges

Our matched-arithmetic `float64` CPU tests gave `0.00e+00` position difference. Even in double precision, a dense batched matrix product can round differently. On the T4, `sgemv` and `sgemm` can sum in different orders. At $N = 10^5$–$10^6$ and $|\log \tilde{p}|$ around $10^5$, one `float32` ULP is about $8 \times 10^{-3}$ nats, rising to $0.03$–$0.06$ on OSF.

We saw 1-ULP coordinate differences from step 0. The first different decisions came at steps 18–57 on Covertype and 72 on logistic regression. After that the chains could be testing different proposals. The 132–168 disagreements in 7,000 OSF transitions include those downstream effects. The largest coordinate gap was 1.98 on Covertype. On the three large suite targets passing our screen, independent NUTS comparisons gave maximum absolute z-scores of 2.05–2.94 and median SD errors of 1.0%–2.6%. OSF used the timed NUTS run as its reference.

## What I would benchmark next

For throughput across many chains, I would try `vmap` first. On logistic regression, `vmap(value_and_grad)` took 0.449 ms at $B = 1$ and 1.088 ms at $B = 31$. At $L = 5$ that suggests about 5,700 transitions/s or 2,000 bulk ESS/s compared with the tree's measured 2,571. If 31 serial surrogate chains cost one tree batch, they could reach about 33,000 transitions/s. Both projections need a timed run.

A quadratic draft lets us precompute $A^L$ and replace 12–16 updates with one $2d \times 2d$ matrix product. A Laplace independence sampler could check $B$ proposals without discarding branches, though its acceptance could differ from the 90%–96% we saw with HMC. I would also compare our diagonal mass $M^{-1} = \text{diag}(H_{\text{MAP}})^{-1}$ (with curvature floors where needed) with a dense Cholesky factor of $H_{\text{MAP}}$, especially on Covertype ($\hat{R} = 1.180$ for the tree).

## What the Rust implementation does

In `crates/numenomics-gpu/src/speculative_hmc.rs`, `compute_neg_delta_h` checks four finite inputs before computing `(lp_prop - lp_curr) + (k0 - k1)`. This protects small kinetic differences when $|\ell| \approx 10^5$ dwarfs kinetic energy $K$. If `log_density_batch` fails, the engine retries rows one by one until the first disagreement. A bad proposal in the discarded suffix cannot invalidate an earlier step.

The [Harlequin Atlas](https://atlas.numenomics.com) uses the CPU/WebAssembly variant that predicts acceptance until the first rejection. The coupled Rust variant can predict rejections too. For many chains, `RowMhmcSoa` batches gradients across chains in lockstep. Pudding's Lean proof concerns a different delayed-acceptance schedule with identical indexed decisions. Harlequin's two MALA experiments and APIN's `gpu-T4` targets are separate from the [JAX benchmarks in Paper 11](https://papers.numenomics.com/html/11-speculative-parallel-hmc.html).
