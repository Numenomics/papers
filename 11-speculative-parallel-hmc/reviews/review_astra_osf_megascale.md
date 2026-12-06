# OSF mega-scale benchmark review

**Verdict — Minor Revision**

The five CSV and JSON method records agree on their shared measurements, and the table reproduces them at its displayed precision. At 91.9% surrogate acceptance, Linear-Lookahead K=8 committed 5.988 steps per batch and took 0.618 s per chain. Binary-Tree D=5 committed 5 and took 0.958 s. The respective 2.31× and 1.49× speedups over serial support the crossover interpretation of Theorem 2 for this workload. The stated float32 design occupies 250.965 MB at 1,028,544 × 61 entries, and the JSON records MAP-centered likelihood evaluation.

Four manuscript details need correction or clarification.

- In the posterior-agreement paragraph, all five methods pass the z-test, but the stated ranges cover only the four fixed-trajectory methods. Including benchmark NUTS gives maximum |z| values of 1.88–2.66 and median relative SD errors of 1.3%–2.5%.
- The four ESS/s asterisks identify the correct rows. Give their exact maximum R-hat range, 1.0416–1.0469, or label 1.042–1.047 as rounded. State both study criteria, maximum R-hat below 1.02 and pooled minimum bulk ESS of at least 100. Tuned exact HMC also misses the ESS threshold at 71.9. Only benchmark NUTS clears both. The proposed two- to threefold increase in run length is an extrapolation with unverified convergence.
- The cold four-chain NUTS speedups are 19.06× for Tree and 20.85× for Linear, from 1,119.7476 s divided by 58.74084 s and 53.70564 s. Replace the reported 18.9×–20.9× range.
- In the batching paragraph, attach the 4.877 ms gradient timing to B=1. The JSON gives 14.805 ms for value_and_grad at B=31.
