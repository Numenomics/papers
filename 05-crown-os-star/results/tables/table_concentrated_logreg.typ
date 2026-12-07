#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right, right),
  stroke: none,
  table.hline(stroke: 1pt),
  table.header(
    [*Target*], [*$lambda(H)$*], [*Prior-IS ESS*], [*Prior-IS err*], [*$log Z_"ref"$*], [*Cert. $[log L, log U]$*], [*Width*], [*Accept (%)*],
  ),
  table.hline(stroke: 0.5pt),
  [Conc. LogReg 4D (N=40)], [[3.0, 9.3]], [1.33%], [0.00], [-24.66], [[-26.39, -24.14]], [2.25], [59.51],
  [Conc. LogReg 8D (N=80)], [[6.3, 21.2]], [0.02%], [+0.05], [-47.49], [[-324.38, -37.96]], [286.41], [0.02],
  [Conc. LogReg 12D (N=120)], [[2.8, 21.4]], [0.0004%], [-1.52], [-46.14], [[-1808.70, -31.92]], [1776.77], [0.00],
  [Conc. LogReg 16D (N=160)], [[5.3, 34.9]], [0.0004%], [-8.41], [-78.00], [[-5032.12, -55.51]], [4976.59], [0.00],
  table.hline(stroke: 1pt),
)
