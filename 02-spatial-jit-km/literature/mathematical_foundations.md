# Mathematical foundations

## Frozen harmonic flow

Lanczos iteration (`lanczos1950iteration`) projects a symmetric operator onto a small tridiagonal matrix. Saad (`saad1992analysis`), Sidje (`sidje1998expokit`) and Moler and Van Loan (`moler2003nineteen`) discuss approximation and roundoff in matrix exponentials. The Magnus expansion (`magnus1954exponential`, `blanes2009magnus`) concerns time-dependent operators. Paper 02 holds the operator fixed at one anchor throughout the segment.

Strang splitting (`strang1968construction`) places a residual half-kick on each side of the harmonic flow. The same projected quadratic appears with opposite signs in the two Hamiltonians. Projection error can reduce acceptance even though the sum still equals the target Hamiltonian. For geometric and exponential integration see `hairer2006geometric` and `hochbruck2010exponential`.

## Reversal and refreshment

The HMC construction (`duane1987hybrid`, `neal2011mcmc`) uses volume preservation and momentum reversal. Rasmussen (`rasmussen2003gaussian`) uses a surrogate trajectory with an endpoint correction. A measurable force suffices for the shear argument because each kick translates the momentum at fixed position.

Tierney (`tierney1998note`), Neklyudov et al. (`neklyudov2020involutive`) and Cusumano-Towner et al. (`cusumanotowner2020automating`) give the general MH and involution framework. For a random anchor the reverse proposal keeps the same anchor and evaluates its conditional density at the flipped endpoint. Horowitz (`horowitz1991generalized`) treats partial momentum refreshment. The refreshed kernel preserves the target, but the proof of ordinary detailed balance applies to the flipped MH proposal before refreshment.

## Test distributions

Neal's funnel (`neal2003slice`) and centered Eight Schools (`rubin1981estimation`) change scale with a latent variable. Rosenbrock distributions (`pagani2022ndim`) have curved ridges. The reference comparisons use NUTS (`hoffman2014nouturn`) and Eight Schools from posteriordb (`magnusson2025posteriordb`). The differential-equation examples (`carpenter2018predator`, `kidger2022neural`) motivate the stiffness question and were outside the benchmark suite.
