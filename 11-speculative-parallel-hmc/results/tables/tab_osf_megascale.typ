// Generated from results/osf_megascale_bench.json (NVIDIA Tesla T4, N=1,152,000, d=60).
#table(
  columns: 10,
  align: (left, right, right, right, right, right, right, right, right, right),
  stroke: none,
  inset: (x: 2.3pt, y: 2.5pt),
  table.hline(stroke: 1.0pt),
  table.header([*Method*], [*1-Ch (s)*], [*4-Ch W (s)*], [*vs. Surr*], [*vs. HMC*], [*vs. NUTS*], [*ESS/s*], [*Max R-hat*], [*Div.*], [*Max |z| (SD)*]),
  table.hline(stroke: 0.6pt),
  [Spec. Binary-Tree HMC (D=5)], [1.335 +/- 0.006], [5.42], [2.05x], [19.63x], [68.59x], [58.4], [1.0068], [--], [2.62 (1.3%)],
  [Spec. Linear-Lookahead (K=8)], [0.812 +/- 0.009], [3.33], [3.38x], [32.27x], [112.76x], [94.4], [1.0065], [--], [2.87 (1.5%)],
  [Serial Surrogate HMC], [2.743 +/- 0.020], [11.05], [1.00x], [9.56x], [33.39x], [26.5], [1.0069], [--], [2.56 (1.5%)],
  [BlackJAX Tuned Exact HMC], [26.213 +/- 1.850], [107.89], [0.10x], [1.00x], [3.49x], [4.8], [1.0053], [0], [2.89 (1.8%)],
  [BlackJAX NUTS], [91.593 +/- 1.375], [375.24], [0.03x], [0.29x], [1.00x], [4.1], [1.0033], [0], [--],
  table.hline(stroke: 1.0pt),
)
