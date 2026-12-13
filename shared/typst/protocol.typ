// Shared baseline protocol helpers for Numenomics manuscripts.
#import "notation.typ": *

#let smc-protocol(
  particles: 512,
  ess: "0.75",
  kernel: "8 RMH steps",
  init: [$Normal(0, 2.5^2 I)$],
  extra: none,
) = [BlackJAX Adaptive Tempered SMC (#particles particles, target ESS #ess, #kernel, init #init#if extra != none [, #extra])]
