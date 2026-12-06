# Table 5 verification

**Verdict — Minor Revision**

The CSV and JSON agree on the 72 NUTS runs. All 24 Table 5 rows reproduce from three seeds per target and engine, using means for throughput, wall time and ESS/1kG, sums for divergences, and maxima for Rhat. The separate compilation ranges agree with the records. The abstract and conclusion correctly describe the six warmed-throughput comparisons.

All quoted warmed ESS/s ratios round correctly. In table order they are 273×, 35.8×, 4.5×/18.3×, 1.06×, 15.9×/39.9×/57.1×, and 3.85×/4.94×, against the baselines named in the subsection. Nutpie leads on noncentered Eight Schools in bulk ESS/1kG (50.22 versus 38.03). The compiler records 13 divergences on Linespots and 271 on centered Eight Schools. The latter count warrants caution when interpreting its 4.5× throughput gain.

Three prose corrections are needed:

- In the end-to-end paragraph, “without JIT reuse” implies a cold run. The quoted compiler rates charge Phase 1 but omit XLA compilation. Dividing each seed’s minimum bulk ESS by its JIT-inclusive total time and averaging gives 200.6, 228.7, 220.5 and 41.4 ESS/s on the funnel, Rosenbrock, Bodyfat and Linespots, respectively. All four still beat the quoted nutpie and CmdStan cold rates.
- In the caption, specify 600 retained draws **per chain per seed**. Four chains yield 2,400 draws per seed.
- On noncentered Eight Schools, the records show variable BlackJAX wall times. Describe the variation as observed unless independent host telemetry supports attributing it to hypervisor jitter.
