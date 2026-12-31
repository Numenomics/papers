# History

Append-only, reverse-chronological log of manuscript releases, promotions, statement-preserving fixes, withdrawals/supersedures, archive dispositions, and Lean 4 formalization coverage for `Numenomics/papers`.

Modeled on the release/withdrawal discipline of `openai/math`'s `history.md`. Entries cite verifiable repository commits, PRs, release tags, and open issues. Archived drafts are kept on disk with a concise root-cause note rather than deleted silently.

## Entry Conventions

- **Release / Promotion** — New manuscript drafts, tier promotions, and version alignments, pinned to `Numenomics/numenomics` and `Numenomics/pudding` commits or tags when known.
- **Statement-preserving fix** — Proof, exposition, citation, numerical, or metric-labeling corrections that leave headline claims unchanged (distinguished from claim-changing revisions).
- **Withdrawn / Superseded / Shelved** — Drafts moved out of active submission tracks, with archived directory links and root-cause notes.
- **Versions** — Every entry that changes a published manuscript also adds a version to that paper's `versions.json` and a row to [Published Versions](#published-versions). See "Paper versions" in the [README](README.md#paper-versions).

## Formalization Coverage Snapshot

Recorded directly from manuscript texts and audit commits in this repository (`Numenomics/pudding`). Entries list verified Lean 4 declarations/theorems as stated in each paper rather than unverified ratios.

> **Shared `pudding` corpus (`e79621dc`, 2026-12-28):** Papers 25 and 27 cite a 4,490-declaration attribute-aware Lean 4 corpus (`4,375` core on Lean 4.37.0 + `115` overlap on Lean 4.24.0; `4,483` line-leading), with `0` `sorry` across `lean/src` and `overlap` (excluding statement-only challenge stubs in `lean/challenges`) and `0` custom axioms. Paper 23 (`v3`) cites the updated lockstep `pudding v0.9.0` (`5e8217f7`) corpus of **4,647 combined declarations** (`4,532` Lean 4.37.0 + `115` overlap).

| Paper | Directory | Lean 4 Version | Documented Coverage / Scope | Pinned Audit Note |
| :-: | :--- | :--- | :--- | :--- |
| 27 | `27-verified-fp64-ppl-kernels/` | 4.37.0 (+ 4.24.0 overlap) | **167 declarations** directly backing core kernel, bijector, and integrator theorems (within 4,490-declaration corpus; analytic gaps itemized in README/manuscript) | Drafted 2026-12-29 ([`d2c50fd`](https://github.com/Numenomics/papers/commit/d2c50fd)) |
| 26 | `26-spectral-neck-pencils/` | 4.37.0 | **37 core lemmas** (algebraic, measure-theoretic, and linear-invariance) under standard axioms; no unproved admissions | Drafted 2026-12-29 ([`527c8b6`](https://github.com/Numenomics/papers/commit/527c8b6)) |
| 25 | `25-proof-carrying-ppl/` | 4.37.0 (+ 4.24.0 overlap) | **299 axiom-audited compiler declarations** (within 4,490-declaration corpus; 8 certified constrained-frame passes) | Drafted 2026-12-29 ([`902a0eb`](https://github.com/Numenomics/papers/commit/902a0eb)) |
| 23 | `23-cascade/` | 4.37.0 (+ 4.24.0 overlap) | Lockstep `pudding v0.9.0` (`5e8217f7`): **4,647 combined audited declarations** (`4,532` Lean 4.37.0 across five `*Audit.lean` manifests—`Cascade` `3,058`, `Foundations` `690`, `Sbi` `131 + 61`, `NumenomicsPPL` `592`—plus `115` Lean 4.24.0 `overlap/`); `0` `sorry`, strictly standard axioms; `31` comparator specs / `755` pinned theorems replayed across 6 kernels (`18/18` green) | Updated 2026-12-31 (`v3`, Cascade `v0.9.0`) |
| 22 | `22-posterior-batch-selection/` | 4.37.0 + 4.24.0 | **65 core declarations** (`42` in `Posterior.LogDelete` + `23` in `Posterior.LogProject`) + **115 overlap declarations** (`pudding/overlap`, 12 modules) | Audited 2026-12-19 on `pudding` `b3ae422` ([`f8922d4`](https://github.com/Numenomics/papers/commit/f8922d4)) |
| 20 | `20-quantitative-sbc/` | 4.37.0 | **37 audited theorems** in `Foundations/QuantitativeSbc.lean` (`0` warnings, `0` `sorry`/`native_decide`, standard axioms only) | Audited 2026-12-19 on `pudding` `b3ae422` ([`f8922d4`](https://github.com/Numenomics/papers/commit/f8922d4)) |
| 19 | `19-product-pinsker/` | 4.24.0 + 4.37.0 | **115 overlap declarations** (`pudding/overlap`, 12 modules on `Overlap.exact_all` from `arXiv:2612.24469v1`) + **8 declarations** in `Foundations/Posterior/Poisson.lean` | Audited 2026-12-19 on `pudding` `b3ae422` ([`f8922d4`](https://github.com/Numenomics/papers/commit/f8922d4)) |
| 18 | `18-split-reference-evaluation/` | 4.37.0 | Named modules: `Cascade.Certificates.RefereeRisk`, `Cascade.Certificates.RefereeWeightedRisk`, `Cascade.Bridges.CoupledCensoring` (audited via `code/Audit.lean`) | Updated 2026-12-29 ([`e5b4da8`](https://github.com/Numenomics/papers/commit/e5b4da8)) |
| 17 | `17-epistemic-pfn/` | — | **26 PFN theorems** (`Sbi/Pfn/Core.lean`, `Sbi/Pfn/V2.lean`) audited alongside **17 SBI calibration theorems** (`Sbi/PfnAudit.lean`) | Synced 2026-12-14 ([`befb508`](https://github.com/Numenomics/papers/commit/befb508)) |
| 14 | `14-psis-hurwitz-concentration/` | 4.37.0 | **4 formal statements** in `Cascade/Certificates/PsisFiniteSample.lean` (standard axioms only; asymptotics/concentration proved analytically) | Recorded in manuscript |
| 09 | `09-stein-sos-moments/` | 4.37.0 | Named univariate 1D certificate in `Cascade/Certificates/SteinSosCert.lean` (does not cover multidimensional Python hierarchy or NumPy elementaries) | Recorded in manuscript; see [#4](https://github.com/Numenomics/papers/issues/4) |
| 06 | `06-fep-model-graph/` | 4.37.0 | Named finite-dimensional algebra in `Cascade/Bridges/StateGraphGls.lean` and `Cascade/Bridges/CycleGraphHolonomy.lean` (standard axioms only; asymptotics/HAC not formalized) | Recorded in manuscript; see [#4](https://github.com/Numenomics/papers/issues/4) |

> Papers without a row above either have no Lean 4 theorem count documented in their current README/manuscript or are archived/empirical notes. No counts are estimated or extrapolated.

## Published Versions

One row for each entry in a paper's `versions.json`, which holds the public changelog shown on `papers.numenomics.com`. This table adds the internal source of each entry. `scripts/build_site.py --check` fails when the two differ.

- **Kinds** — `release` (initial release), `minor` (statement-preserving fix), `major` (claim-changing revision), `status` (withdrawn, superseded, absorbed, or shelved; no new PDF).
- **Dates** — A version with an archived PDF has the day its text last changed. A `v1` from before the archive has the day it was first drafted.
- **Baseline** — Archived PDFs start with the versions current on 2026-12-29: `v2` for Papers 06, 09, 14, 18, and 23, and `v1` for the other 22 papers.

| Paper | Version | Date | Kind | Source |
| :-: | :-: | :-: | :-- | :-- |
| 27 | v1 | 2026-12-29 | release | `d2c50fd` |
| 26 | v1 | 2026-12-29 | release | `527c8b6` |
| 25 | v1 | 2026-12-29 | release | `902a0eb` |
| 24 | v1 | 2026-12-29 | release | `2664320` |
| 23 | v3 | 2026-12-31 | major | Cascade `v0.9.0` (`ca804b87`) / `pudding v0.9.0` (`5e8217f7`) |
| 23 | v2 | 2026-12-29 | major | `e5b4da8` |
| 23 | v1 | 2026-12-21 | release | `3fd7511` |
| 22 | v1 | 2026-12-24 | release | `14fa1b6` |
| 21 | v1 | 2026-12-24 | release | `14fa1b6` |
| 20 | v1 | 2026-12-27 | release | `72f25de` |
| 19 | v1 | 2026-12-24 | release | `14fa1b6` |
| 18 | v2 | 2026-12-29 | major | `e5b4da8` |
| 18 | v1 | 2026-12-15 | release | `d5a8eed` |
| 17 | v1 | 2026-12-24 | release | `14fa1b6` |
| 16 | v1 | 2026-12-24 | release | `14fa1b6` |
| 16 | v1 | 2026-12-15 | status | `d5a8eed` |
| 15 | v1 | 2026-12-15 | release | `bff6689` |
| 14 | v2 | 2026-12-24 | major | `14fa1b6` (rewrite `d5a8eed`) |
| 14 | v1 | 2026-12-06 | release | `5d42f43` |
| 13 | v1 | 2026-12-24 | release | `14fa1b6` |
| 12 | v1 | 2026-12-24 | release | `14fa1b6` |
| 12 | v1 | 2026-12-15 | status | `d5a8eed` |
| 11 | v1 | 2026-12-13 | release | `e93ade4` |
| 10 | v1 | 2026-12-24 | release | `14fa1b6` |
| 10 | v1 | 2026-12-15 | status | `d5a8eed` |
| 09 | v2 | 2026-12-24 | major | `14fa1b6` (rewrite `d5a8eed`) |
| 09 | v1 | 2026-12-06 | release | `b5a5945` |
| 08 | v1 | 2026-12-24 | release | `14fa1b6` |
| 08 | v1 | 2026-12-15 | status | `d5a8eed` |
| 07 | v1 | 2026-12-24 | release | `14fa1b6` |
| 06 | v2 | 2026-12-24 | major | `14fa1b6` (rewrite `d5a8eed`) |
| 06 | v1 | 2026-12-05 | release | `df80058` |
| 05 | v1 | 2026-12-24 | release | `14fa1b6` |
| 04 | v1 | 2026-12-13 | release | `e93ade4` |
| 03 | v1 | 2026-12-13 | release | `e93ade4` |
| 02 | v1 | 2026-12-24 | release | `14fa1b6` |
| 02 | v1 | 2026-12-15 | status | `d5a8eed` |
| 01 | v1 | 2026-12-24 | release | `14fa1b6` |
| 01 | v1 | 2026-12-15 | status | `d5a8eed` |

## Open Archive & Provenance Audit ([#4](https://github.com/Numenomics/papers/issues/4))

Four provenance, deprecation, and floating-point kernel verification items remain open and are tracked in [`#4`](https://github.com/Numenomics/papers/issues/4):

1. **Paper 05 (`05-crown-os-star/`):** `results/bench_summary.json` and `results/sota_posteriordb.json` record sampler SHA-256 `c6e23b39…` while current `code/python/` hashes to `29e73f45…` after post-benchmark cleanups; `code/python/certified_ieee754.py:46` assumes `glibc` ULP margins without runtime SIMD/SVML verification.
2. **Paper 06 (`06-fep-model-graph/`):** `code/python/run_sota_posteriordb.py:997` saves only the maximum unsigned directional discrepancy across graph edges, so signed per-edge holonomy residuals cannot be reconstructed without rerunning; older SMC archives predate the current pool splitter.
3. **Paper 07 (`07-compiler-reparam-hmc/`):** `compiler_reparam.py:164` builds a synthetic `Jaxpr` without `DebugInfo` (19 deprecation warnings on current JAX); `run_cmdstan_bench.py:39` hardcodes a workstation-specific CmdStan path.
4. **Paper 09 (`09-stein-sos-moments/`):** `code/python/stein_sos.py:1195` relies on an unverified 2-ULP transcendental error bound on 33 rows (marked conditional in the manuscript; CRlibm/CORE-MATH or MPFR outward rounding would make the Python certificate unconditional).

---

## Log

### 2026-12-31

- **Release / Claim-changing revision (Paper 23 `v3`, Cascade `v0.9.0`):** Updated Paper 23 ([`23-cascade/`](23-cascade/)) to `v3` (archiving published `v2` verbatim in `23-cascade/versions/v2/`). Replaced the empirical evaluation with the flat-2,270 MHz thermal-audited Cascade `v0.9.0` (`ca804b87`) benchmark across 52 models / 1,860 cells (`1,720/1,720` public cells across 8 public splits: 32 Stan/BNN models on 10 active engines + 13 Cross-PPL community models in `v09_pymc_jax` + aggregate 7-model off-repo holdout cohort of 140 cells), added `cross_ppl_summary.csv` and `fig_cross_ppl_paired.pdf`, disclosed the Three-Regime HMM seed-0 silent failure and 4/8 package-temperature spread heuristic deltas at zero clock throttling, and aligned verification counts with lockstep `pudding v0.9.0` (`5e8217f7`: `4,647` combined audited Lean 4 declarations, `31` comparator specs / `755` pinned theorems, 6-kernel `bwrap` replay `18/18` green).

### 2026-12-29

- **Site / Versioning (PR #71):** Gave each of the 27 papers a public version, changelog, and permanent address on `papers.numenomics.com`, sourced from `<slug>/versions.json` and recorded in [Published Versions](#published-versions). Published PDFs, HTML articles, and figures are now reproducible and checked by hash, and a published paper cannot be removed. Undated manuscripts take the date of their version instead of the date of the build. Removed the repository link and commit hash from the site footer.
- **Release / Draft (`d2c50fd`, PR #66):** Drafted Paper 27 ([`27-verified-fp64-ppl-kernels/`](27-verified-fp64-ppl-kernels/)) on machine-checked FP64 stabilization, bijectors, and exact HVP AD. Pinned against `numenomics` `v0.8.0` (`bcc17712b67ab388d3b0549c4423fd178e53cc90`) and `pudding` (`e79621dc30e04a24b1338d8988fc2d64d86740b0`).
- **Statement-preserving fix (`d2c50fd`, PR #66):** Updated Paper 27 to report true split-reference Bias-ESS/s, clarified the Lean 4 census convention (4,490 attribute-aware / 4,483 line-leading; 167 directly backing), and resolved 17 adversarial review findings plus IEEE-754/HVP qualifications.
- **Release / Revision (`e5b4da8`, PR #64):** Updated Papers 23 ([`23-cascade/`](23-cascade/)) and 18 ([`18-split-reference-evaluation/`](18-split-reference-evaluation/)) with new methods, `v0.8.0` follow-up benchmark numbers, and added [`PROPOSALS.md`](PROPOSALS.md).
- **Statement-preserving fix (`e5b4da8`, PR #64):** Applied adversarial review fixes across Papers 18 and 23: true split-reference Bias-ESS/s, archive commits, quarantine sensitivity, package-default schedules, Takahashi/precision wording, Radon medians, and `walnutpie` iteration notes (50–1,000 adaptive sampling iterations per chain).
- **Release / Draft (`902a0eb`, PR #67):** Drafted Paper 25 ([`25-proof-carrying-ppl/`](25-proof-carrying-ppl/)) on proof-carrying PPL compilation (299 axiom-audited compiler declarations).
- **Statement-preserving fix (`902a0eb`, PR #67):** Replaced mislabeled throughput metric with true split-reference Bias-ESS/s, fixed Pass 3 HMM attribution, qualified IEEE-754/fuzzer checks, clarified Lean census, and attributed 11 verifier-crate checks to the 58 typed assertions.
- **Release / Draft (`527c8b6`, PR #65):** Added standalone Paper 26 ([`26-spectral-neck-pencils/`](26-spectral-neck-pencils/)) on Spectral Neck Pencils and neck-mass discrimination (37 core Lean 4 lemmas).
- **Statement-preserving fix (`527c8b6`, PR #65):** Replaced mislabeled `n_rel/wall_s` with true split-reference Bias-ESS/s in Section 8, tightened Table 2 stage cost wording and `walnutpie` divergence note, and resolved Round-2 typographic/math findings.
- **Release / Draft (`2664320`, PR #63):** Added Paper 24 ([`24-numenomics-methodology-report/`](24-numenomics-methodology-report/)) technical report and blog draft.
- **Statement-preserving fix (`2664320`, PR #63):** Replaced mislabeled `n_rel/wall_s` with true split-reference Bias-ESS/s in lockstep across Typst and Markdown, corrected 175D Radon native time, BNN HMC peer range, and canary/dense CmdStan context.

### 2026-12-28

- **Site / Display fix (`3b01711`, PR #62):** Hid target journal names on the public site index and pinned the footer to the page bottom.

### 2026-12-27

- **Site (`72f25de`, PR #61):** Redesigned `papers.numenomics.com` around the Numenomics watercolor identity and added Docs navigation.

### 2026-12-26

- **CI (`03f5ade`, PR #59):** Parallelized Typst PDF and HTML5 compilation across CPU cores in [`scripts/build_site.py`](scripts/build_site.py).

### 2026-12-24

- **Release / Rename (`83e2b9c`, PR #58):** Dropped the `v06` slug from Paper 23 (`23-cascade-v06/` -> [`23-cascade/`](23-cascade/)) and restructured the manuscript in standard sampler-paper style.
- **Release / Claim-changing revision (`14fa1b6`, PR #57):** Aligned manuscripts with Cascade 0.8 and Lean 4.37.0 and polished Paper 23 readability. Updated Paper 23's headline results and formalization inventory: white-box median Bias-ESS gain vs `nutpie` `5.61× → 6.31×`, median Bias-ESS/s `20.66× → 31.17×`, comparator theorems `327 → 395` (`777 → 886` audited declarations across `16 → 19` Lean 4 specifications), and `cargo-anneal` units `16 → 20`.
- **Housekeeping (`db47e0e`, PR #56):** Removed ~44k lines of unused result files.
- **Statement-preserving fix (`187cbc7`, PR #55):** Clarified the black-box HMM failure mode in Paper 23 as single-basin concentration.

### 2026-12-22

- **Promotion (`1c22fab`, PR #54):** Updated Paper 23 to a timeless Cascade methods manuscript and promoted it from **In Progress** to **Manuscripts**.

### 2026-12-21

- **Release / Draft (`3fd7511`, PR #53):** Added Paper 23 (Cascade) under **In Progress** with v0.6.2 evaluation.

### 2026-12-19

- **Formalization audit (`f8922d4`, PR #50):** Recorded live local Lean 4 audits against `pudding` commit `b3ae422` for Papers 19 (`pudding/overlap`, 12 modules / 115 declarations + 8 declarations in `Foundations/Posterior/Poisson.lean`), 20 (`Foundations/QuantitativeSbc.lean`, 37 audited theorems), and 22 (`Deletion.lean` 42 + `Projection.lean` 23 + `pudding/overlap` 115 declarations). Zero forbidden tokens, zero `sorry`, standard axioms only.
- **Release / Draft (`590f4f9`, PR #49):** Added Papers 19–22 under **In Progress** ([`19-product-pinsker/`](19-product-pinsker/), [`20-quantitative-sbc/`](20-quantitative-sbc/), [`21-bridge-minimax/`](21-bridge-minimax/), [`22-posterior-batch-selection/`](22-posterior-batch-selection/)), splitting the initial Paper 19 draft into Papers 19 (product Pinsker) and 22 (posterior batch selection).

### 2026-12-15

- **Literature / Figures (`2cf836a`, PR #12):** Integrated verified literature (43–45 refs/paper) and redrew figures in ggplot2 style.
- **Release / Taxonomy / Archive (`d5a8eed`, PR #11):** Added Paper 18 ([`18-split-reference-evaluation/`](18-split-reference-evaluation/)), revised Papers 06, 09, and 14, and adopted the 4-tab site taxonomy (**Manuscripts**, **In Progress**, **Technical Notes**, **Archive**). Six working drafts were archived rather than deleted:
  - **Superseded — Paper 16 ([`16-sota-posterior-engine/`](16-sota-posterior-engine/)):** Held as an internal engineering snapshot; split-reference evaluation extracted to Paper 18.
  - **Absorbed — Paper 12 ([`12-aegis-amortized-exact/`](12-aegis-amortized-exact/)):** Coherent-shift kernel and broad-reference anchor results absorbed into Paper 06.
  - **Shelved — Paper 01 ([`01-jet-sheaf-atlas/`](01-jet-sheaf-atlas/)):** Inactive pipeline machinery and unresolved curved-chart evidence bias.
  - **Shelved — Paper 02 ([`02-spatial-jit-km/`](02-spatial-jit-km/)):** Ablations show single-tier primitives outperform the three-tier cascade.
  - **Shelved — Paper 08 ([`08-polished-blackbox-inla/`](08-polished-blackbox-inla/)):** Pending comparisons against R-INLA, TMB, and corrected integrated Laplace.
  - **Superseded — Paper 10 ([`10-coalescence-unbiased-hmc/`](10-coalescence-unbiased-hmc/)):** Censoring bias limits and self-red-team failure analysis moved to Paper 18.
- **Housekeeping / Licensing (`bff6689`, PR #10):** Added verified literature reviews for Papers 07–17, retired top-level `results/`, and added Apache-2.0 [`LICENSE`](LICENSE).

### 2026-12-14

- **Formalization / Release (`befb508`, PR #9):** Synced Paper 17 ([`17-epistemic-pfn/`](17-epistemic-pfn/)) with the Epistemic PFN v2 engine, 26 Lean 4 theorems (`Sbi/Pfn/Core.lean`, `Sbi/Pfn/V2.lean`) alongside 17 SBI calibration theorems (`Sbi/PfnAudit.lean`), and 14-family benchmark.
- **Release / Draft (`561a64d`, PR #8):** Added Paper 17 on joint posterior predictive approximation with epistemic PFNs.

### 2026-12-13

- **Site (`1400d68`, PR #7):** Unified Papers navigation header and academic styling with `numenomics.com`.
- **Housekeeping (`e93ade4`, PR #6):** Made all 16 manuscripts self-contained and retired internal repo memos.
- **Statement-preserving fix (`9a592db`, PR #5):** Reconciled all 16 manuscripts with `v0.5.1`, removed review drafts, and fixed HTML5 export.
- **Release / Wiring (`c0062b5`):** Populated 3-lane Colab bake-off table for Paper 16 and wired 16-paper site build.

### 2026-12-12

- **Statement-preserving fix (`96a9e32`):** Aligned Paper 16 formulas, signs, and theorem citations with Lean 4, Rust `sota`, and `referee_v2`.
- **Release / Draft (`c64c59d`):** Added Paper 16 ([`16-sota-posterior-engine/`](16-sota-posterior-engine/)) `<=10p` SOTA shell alongside `protocol.typ` and Phase-2 condensation of Papers 01–14.
- **Statement-preserving fix (`f8f9431`):** Applied Phase-1 `pudding` truthfulness qualifiers, folded the coupled-moves note into [`15-cascade/`](15-cascade/), and removed duplicate v1 archives.

### 2026-12-11

- **Release / Draft (`c7ae923`):** Recovered Paper 15 ([`15-cascade/`](15-cascade/)) working paper and reproduced its completion table.

### 2026-12-07

- **Editorial (`f84864e`, `fa041d5`, `742a534`):** Condensed 10 long manuscripts to 13–16 page preprints, rewrote all 14 abstracts, and reorganized into tiered portfolio tracks (Flagships, Surgery, Blog cuts).
- **Site fix (`ac31b8f`):** Fixed double `1024` division in `human_size` MB display in [`scripts/build_site.py`](scripts/build_site.py).

### 2026-12-05 – 2026-12-06

- **Initial portfolio (`57129a7` – `b509f3c`):** Initialized `Numenomics/papers` template, shared Typst/R/Python infrastructure, Cloudflare Workers CI, HTML5 + MathML web reader build ([`scripts/build_site.py`](scripts/build_site.py)), and initial manuscripts 01–14.
