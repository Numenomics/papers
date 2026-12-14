# Prior Art & Empirical Baselines Notes for Paper 16

`manuscript/main.typ` currently has `bib-path: none` (line 29) and **zero citations**. To wire these references into the manuscript, set `bib-path: "../literature/prior_art_baselines.bib"` in `paper.with(...)` and insert Typst `@key` citations at the locations mapped below.

All 28 entries in `literature/prior_art_baselines.bib` are verified against primary sources.

---

## Mapping of Citation Keys to `manuscript/main.typ`

### Abstract & Section 1 — *Planning and execution* (lines 16–42)
- **WALNUTS–NUTS** (line 39): `@bourabee2026walnuts` (Bou-Rabee, Carpenter, Kleppe & Liu 2026) and `@hoffman2014nuts` (Hoffman & Gelman 2014).
- **BlackJAX NUTS / Tempered SMC** (line 17): `@cabezas2024blackjax` (Cabezas et al. 2024), `@delmoral2006smc` (Del Moral, Doucet & Jasra 2006).

### Section 2 — *Basin search and conditional transport* (lines 43–81)
- **§2.1 Finding separated modes** (lines 45–50):
  - Multipath Pathfinder (line 47): `@zhang2022pathfinder` (Zhang, Carpenter, Gelman & Vehtari 2022).
  - Pareto $\hat{k}$ diagnostic (line 47): `@vehtari2024psis` (Vehtari, Simpson, Gelman, Yao & Gabry 2024).
- **§2.2 Choosing a driver frame & §2.3 Fitting and checking the fibers** (lines 51–81):
  - Conditional Gaussian triangular transport (CGTT), orthogonal driver/fiber frame $[W_a, F]$, Hessian-difference subspace discovery:
    - `@constantine2015active` (Constantine 2015) — active subspaces / gradient-outer-product dimension reduction.
    - `@cui2014likelihood` (Cui, Martin, Marzouk, Solonen & Spantini 2014) and `@cui2016dimension` (Cui, Law & Marzouk 2016) — likelihood-informed dimension reduction via Hessian/prior structure.
    - `@spantini2018inference` (Spantini, Bigoni & Marzouk 2018) — low-dimensional triangular transport couplings and conditional Gaussian/nonlinear maps.

### Section 3 — *Choosing the production kernel* (lines 82–113)
- **§3.1 Checking the Gaussian prediction** (lines 84–93):
  - Pathfinder restart & Pareto $\hat{k} > 0.45$ tail routing (lines 90, 92): `@zhang2022pathfinder`, `@vehtari2024psis`.
- **§3.2 WALNUTS inside NUTS** (lines 94–99):
  - Dyadic microstepping & forward/reverse level compatibility inside NUTS: `@bourabee2026walnuts`, `@hoffman2014nuts`.
- **§3.3 Split-harmonic windows** (lines 100–113):
  - Splitting $U = U_0 + R$ with exact harmonic rotation and half-kicks (line 102): `@beskos2011hybrid` (Beskos, Pinski, Sanz-Serna & Stuart 2011), `@shahbaba2014split` (Shahbaba, Lan, Johnson & Neal 2014), `@chao2015exponential` (Chao, Solomon, Michels & Sha 2015).
  - Windowed HMC / uniform origin along an orbit & direct multinomial/antithetic selection without a second Metropolis test (lines 106–112): `@neal1994improved` (Neal 1994, windowed HMC acceptance procedure), `@betancourt2017conceptual` (Betancourt 2017, multinomial trajectory sampling).

### Section 4 — *Multi-chart bridge and readout* (lines 114–143)
- **§4.1 Expanding the tails** (lines 116–123):
  - Radial $C^2$ tail-lightening diffeomorphism $f(r)$ (lines 118–120): `@johnson2012variable` (Johnson & Geyer 2012, radial variable transformations for heavy-tailed targets).
  - ELBO-weighted Pathfinder mixture charts and Pareto $\hat{k}$ threshold $0.35$ (line 122): `@zhang2022pathfinder`, `@vehtari2024psis`.
- **§4.2 Moving between charts and temperatures** (lines 124–135):
  - Deterministic even–odd (DEO) adjacent replica exchange and round-trip rate (line 132, Appendix A line 231): `@syed2022nonreversible` (Syed, Bouchard-Côté, Deligiannidis & Doucet 2022), `@okabe2001replica` (Okabe, Kawata, Okamoto & Mikami 2001).
- **§4.3 What the worker returns** (lines 136–143):
  - Lag-one coupled burn-in diagnostic & empirical TV bound (line 138): `@jacob2020unbiased` (Jacob, O'Leary & Atchadé 2020), `@biswas2019estimating` (Biswas, Jacob & Vanetti 2019).
  - Zero-variance Stein controls (lines 140–142): `@oates2017control` (Oates, Girolami & Chopin 2017).

### Section 6 — *Paired external bake-off* & Table 1 (lines 161–216)
- **§6.1 Evaluation protocol** (lines 163–196):
  - BridgeStan C-ABI proxy (line 169): `@roualdes2023bridgestan` (Roualdes et al. 2023).
  - Table 1 (`bakeoff_pending.json`) external engines:
    - `nutpie 0.16.11 (C-ABI)`: `@seyboldt2023nutpie`, `@seyboldt2026preconditioning`.
    - `CmdStan 2.40.0 (diag_e / dense_e / Pathfinder-8)`: `@carpenter2017stan`, `@hoffman2014nuts`, `@zhang2022pathfinder`.
    - `walnutpie`: `@carpenter2025walnutpie`, `@bourabee2026walnuts`.
    - `BlackJAX 1.7.1 (NUTS / Tempered SMC)`: `@cabezas2024blackjax`, `@delmoral2006smc`.
    - `NumPyro 0.22.0`: `@phan2019numpyro`.
- **§6.2 CPU runs, §6.3 Tesla T4, §6.4 Applied models and limits** (lines 197–216):
  - Split $\hat{R}$ diagnostic (line 209): `@vehtari2021rank` (Vehtari, Gelman, Simpson, Carpenter & Bürkner 2021).
  - External engine citations as above (`@cabezas2024blackjax`, `@carpenter2017stan`, `@phan2019numpyro`, `@seyboldt2023nutpie`).

### Appendix A — *Formal verification scope* (lines 217–234)
- **Conditional transport** (line 221): `@cui2014likelihood`, `@spantini2018inference`.
- **Split-harmonic windows** (line 223): `@shahbaba2014split`, `@chao2015exponential`, `@neal1994improved`.
- **Tail charts and readout** (line 225): `@johnson2012variable`, `@oates2017control`.
- **Adaptive integration** (line 229): `@bourabee2026walnuts`, `@hoffman2014nuts`.
- **Replica exchange** (line 231): `@syed2022nonreversible`, `@okabe2001replica`.
