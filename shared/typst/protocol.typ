// Shared baseline protocol and algebraic cross-reference helpers for Numenomics manuscripts.
#import "notation.typ": *

#let smc-protocol(
  particles: 512,
  ess: "0.75",
  kernel: "8 RMH steps",
  init: [$Normal(0, 2.5^2 I)$],
  extra: none,
) = [BlackJAX Adaptive Tempered SMC (#particles particles, target ESS #ess, #kernel, init #init#if extra != none [, #extra])]

#let hodge-loeo-xref(peer-label) = [shares the weighted Graph Laplacian Hodge projection $hat(s)_W = L_W^+ B^top W hat(r)$ and Sherman-Morrison leave-one-edge-out blame identity $Delta Q_e = w_e epsilon_e^2 / (1 - H_(e e))$ with #peer-label]
