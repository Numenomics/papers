// Generated from results/osf_megascale_bench.json (NVIDIA Tesla T4, N=1,028,544, d=105).
#table(
  columns: 10,
  align: (left, right, right, right, right, right, right, right, right, right),
  stroke: none,
  inset: (x: 2.3pt, y: 2.5pt),
  table.hline(stroke: 1.0pt),
  table.header([*Method*], [*1-Ch (s)*], [*4-Ch W (s)*], [*vs. Surr*], [*vs. HMC*], [*vs. NUTS*], [*ESS/s*], [*Max R-hat*], [*Div.*], [*Max |z| (SD)*]),
  table.hline(stroke: 0.6pt),
  [Spec. Binary-Tree HMC (D=5)], [0.958 +/- 0.001], [4.06], [1.49x], [20.49x], [269.22x], [26.3\*], [1.0462], [--], [2.57 (2.5%)],
  [Spec. Linear-Lookahead (K=8)], [0.618 +/- 0.025], [2.70], [2.31x], [31.77x], [417.48x], [41.0\*], [1.0469], [--], [2.60 (2.5%)],
  [Serial Surrogate HMC], [1.426 +/- 0.013], [5.93], [1.00x], [13.77x], [180.94x], [17.9\*], [1.0467], [--], [2.59 (2.5%)],
  [BlackJAX Tuned Exact HMC], [19.634 +/- 0.067], [83.55], [0.07x], [1.00x], [13.14x], [0.9\*], [1.0416], [0], [2.66 (2.3%)],
  [BlackJAX NUTS], [257.964 +/- 1.893], [1053.39], [0.01x], [0.08x], [1.00x], [1.6], [1.0082], [0], [1.88 (1.3%)],
  table.hline(stroke: 1.0pt),
)
