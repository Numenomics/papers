#!/usr/bin/env python3
"""Compile all Typst manuscripts to PDF + HTML5 and generate site/index.html."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

_PRINT_LOCK = threading.Lock()

TABS = [
    (
        "manuscripts",
        "Manuscripts",
        "Peer-review candidates with audited mathematics, verified code, and explicit failure boundaries.",
    ),
    (
        "in-progress",
        "In Progress",
        "Promising specialist methods awaiting specific verification or baseline comparisons before submission.",
    ),
    (
        "notes",
        "Technical Notes",
        "Focused empirical studies, negative results, and engineering reports not intended as journal submissions.",
    ),
    (
        "archive",
        "Archive",
        "Superseded, absorbed, or shelved drafts preserved for provenance and reproducibility.",
    ),
]

PAPERS = [
    # Manuscripts: Peer-review candidates
    (
        23,
        "manuscripts",
        "Manuscript",
        "23-cascade",
        "Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo",
        "JCGS / JMLR / Bayesian Analysis",
        "White-box affine peeling, first-order Schur and Woodbury marginalization, audited compiled densities, basin-evidence screening, coordinate symmetry, heavy-tail IMH, bounded WALNUTS, and Lean 4 / compiler-IR verification boundaries.",
    ),
    (
        18,
        "manuscripts",
        "Manuscript",
        "18-split-reference-evaluation",
        "Split-Reference Risk Estimation, Formal Auditing, and Adversarial Evaluation of Posterior Samplers",
        "JCGS / Statistics & Computing",
        "Split-reference risk and variance identities, Lean 4 bug-finding audit, and red-team evaluation.",
    ),
    (
        14,
        "manuscripts",
        "Manuscript",
        "14-psis-hurwitz-concentration",
        "Midpoint Bias and Clipping in Pareto-Smoothed Importance Sampling",
        "JMLR / Bayesian Analysis",
        "Finite-sample Pareto order-statistic bias, max-clipping Fréchet variance, and self-normalized ratio limits.",
    ),
    (
        6,
        "manuscripts",
        "Manuscript",
        "06-fep-model-graph",
        "Estimating and Checking Bayes Factors on a Graph",
        "Bayesian Analysis / JCGS",
        "Cycle-closure GLS reconciliation, coherent-shift invisibility, and imperfect-anchor detectability bounds.",
    ),
    (
        9,
        "manuscripts",
        "Manuscript",
        "09-stein-sos-moments",
        "Sampling-Free Certified Global Posterior Expectations via Stein-Constrained Moment-SOS Hierarchies",
        "SIAM/ASA JUQ / Statistics & Computing",
        "Compact polynomial posterior enclosures with exact dyadic rational dual Gram certificates.",
    ),
    # In Progress: Working preprints and specialist methods with open gates
    (
        22,
        "in-progress",
        "In Progress",
        "22-posterior-batch-selection",
        "Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion",
        "Annals of Statistics / JRSS-B",
        "Parameter-free projected log-weight deletion under reverse KL, 12mD oracle regret, VAROPT separation, and a Bayesian logistic-Laplace study.",
    ),
    (
        21,
        "in-progress",
        "In Progress",
        "21-bridge-minimax",
        "Minimax Optimality of Bridge Sampling under Adaptive Allocation",
        "Annals of Statistics / Biometrika / Bayesian Analysis",
        "All-estimator adaptive lower bound matching Bennett's constant, unequal-cost allocation dichotomy, and reversible-chain spectral-gap extension.",
    ),
    (
        20,
        "in-progress",
        "In Progress",
        "20-quantitative-sbc",
        "What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration",
        "JRSS-B / JASA / JMLR",
        "Normalizer-free TV brackets, adaptive oracle 2a - a^2 testing boundary, mixing-free paired-branch audit, and 30,720-run Cascade replay.",
    ),
    (
        19,
        "in-progress",
        "In Progress",
        "19-product-pinsker",
        "Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence",
        "IEEE TIT / Bernoulli",
        "Exact finite-m product Pinsker curve, Poisson limit with O(1/m) correction, quantitative stability, and fixed-divergence batch selection.",
    ),
    (
        17,
        "in-progress",
        "In Progress",
        "17-epistemic-pfn",
        "Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks",
        "NeurIPS / ICML / JMLR",
        "Working preprint on projective predictive laws and integer certificates; pending full editorial audit.",
    ),
    (
        5,
        "in-progress",
        "In Progress",
        "05-crown-os-star",
        "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
        "SISC / Statistics & Computing",
        "Needs end-to-end outward-rounded constants (no ULP slack) and a direct A* sampling baseline.",
    ),
    (
        13,
        "in-progress",
        "In Progress",
        "13-single-pass-genbayes",
        "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
        "Bayesian Analysis / Statistics & Computing",
        "Needs asymptotic inverse-covariance repair and comparison against modern SMC/bootstrap calibration.",
    ),
    # Technical Notes: Engineering reports, negative results, prototypes
    (
        15,
        "notes",
        "Engineering Report",
        "15-cascade",
        "Cascade for Budgeted Posterior Inference (+ Coupled Final Moves)",
        "Technical Note",
        "Historical Cascade evaluation and companion variance-reduction / post-acceptance counterexample note.",
    ),
    (
        7,
        "notes",
        "Prototype Note",
        "07-compiler-reparam-hmc",
        "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
        "Technical Note",
        "Traced-graph reparameterization study; needs fresh held-out families and manual noncentering controls.",
    ),
    (
        3,
        "notes",
        "Tooling Note",
        "03-bayes-afl",
        "Fuzzing Bayesian Samplers with Invertible Pushforward ASTs",
        "Technical Note / Blog Draft",
        "Adversarial target generator and red-team tooling; evaluation findings consolidated into Paper 18.",
    ),
    (
        4,
        "notes",
        "Negative Result",
        "04-levy-curl-transport",
        "Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges",
        "Negative-Result Note / Blog Draft",
        "Documents null empirical gains and particle-genealogy collapse behind clean terminal weight diagnostics.",
    ),
    (
        11,
        "notes",
        "Systems Note",
        "11-speculative-parallel-hmc",
        "Speculative Parallel-in-Time HMC on a T4 GPU",
        "Systems Engineering Note / Blog Draft",
        "Isolates surrogate-kernel speedups from speculative tree scheduling on a single GPU.",
    ),
    # Archive: Superseded, absorbed, or shelved working drafts
    (
        16,
        "archive",
        "Superseded",
        "16-sota-posterior-engine",
        "A Two-Phase Posterior Engine with Split-Reference Evaluation",
        "Archived Snapshot",
        "Held as an internal engineering snapshot; split-reference evaluation extracted to Paper 18.",
    ),
    (
        12,
        "archive",
        "Absorbed",
        "12-aegis-amortized-exact",
        "Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison",
        "Archived Draft",
        "Coherent-shift kernel and broad-reference anchor results absorbed into Paper 06.",
    ),
    (
        1,
        "archive",
        "Shelved",
        "01-jet-sheaf-atlas",
        "Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling",
        "Archived Draft",
        "Shelved due to inactive pipeline machinery and unresolved curved-chart evidence bias.",
    ),
    (
        2,
        "archive",
        "Shelved",
        "02-spatial-jit-km",
        "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
        "Archived Draft",
        "Shelved; ablations show single-tier primitives outperform the three-tier cascade.",
    ),
    (
        8,
        "archive",
        "Shelved",
        "08-polished-blackbox-inla",
        "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
        "Archived Draft",
        "Shelved pending comparisons against R-INLA, TMB, and corrected integrated Laplace.",
    ),
    (
        10,
        "archive",
        "Superseded",
        "10-coalescence-unbiased-hmc",
        "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
        "Archived Draft",
        "Shelved; censoring bias limits and self-red-team failure analysis moved to Paper 18.",
    ),
]

HEADER_HTML = """<header class="num-header">
  <nav class="num-nav" aria-label="Numenomics sites">
    <a class="num-brand" href="https://numenomics.com/">
      <svg class="num-mark" width="32" height="28" viewBox="0 0 40 36" fill="none" aria-hidden="true">
        <g stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
          <path d="M2 28C12 28 8 9 16 9S22 28 38 28"/>
          <path d="M2 24C10 24 6 4 16 4S22 24 38 24"/>
          <path d="M2 32C15 32 11 15 16 15S20 32 38 32"/>
        </g>
        <circle cx="30" cy="10" r="3.6" fill="var(--num-signal, #ba4021)"/>
      </svg>
      <span>Numenomics</span>
    </a>
    <div class="num-tabs">
      <a href="https://apin.numenomics.com/">apin</a>
      <a href="https://atlas.numenomics.com/">Atlas</a>
      <a href="https://eval.numenomics.com/">Eval</a>
      <a href="https://papers.numenomics.com/" aria-current="page">Papers</a>
    </div>
    <div class="num-util">
      <a class="num-gh" href="https://github.com/Numenomics">GitHub <span aria-hidden="true">↗</span></a>
    </div>
  </nav>
</header>"""

SITE_CSS = """
@font-face {
  font-family: Alegreya;
  src: url("https://numenomics.com/assets/fonts/alegreya-roman.woff2") format("woff2");
  font-weight: 400 900;
  font-display: swap;
}

@font-face {
  font-family: Alegreya;
  src: url("https://numenomics.com/assets/fonts/alegreya-italic.woff2") format("woff2");
  font-weight: 400 900;
  font-style: italic;
  font-display: swap;
}

@font-face {
  font-family: "Alegreya Sans";
  src: url("https://numenomics.com/assets/fonts/alegreya-sans-400.woff2") format("woff2");
  font-display: swap;
}

@font-face {
  font-family: "Alegreya Sans";
  src: url("https://numenomics.com/assets/fonts/alegreya-sans-500.woff2") format("woff2");
  font-weight: 500;
  font-display: swap;
}

:root {
  color-scheme: light;
  --num-paper: #fafbf7;
  --num-ink: #172f49;
  --num-body: #364959;
  --num-line: #c4d2cc;
  --num-blue: #204e79;
  --num-green: #427769;
  --num-signal: #ba4021;
  --serif: Alegreya, Georgia, serif;
  --sans: "Alegreya Sans", "Trebuchet MS", sans-serif;
  --surface: #eaf3ef;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --num-paper: #101f28;
    --num-ink: #e7f0ef;
    --num-body: #c4d4d8;
    --num-line: #3a5258;
    --num-blue: #a4cdf2;
    --num-green: #8cc9b5;
    --num-signal: #ff916a;
    --surface: #192e37;
  }
}
.num-header {
  background: var(--num-paper);
  border-bottom: 1px solid var(--num-line);
}
.num-nav {
  width: min(89%, 74rem);
  margin-inline: auto;
  min-height: 4.25rem;
  display: flex;
  align-items: stretch;
  gap: clamp(1rem, 2.5vw, 2.25rem);
  font-family: "Alegreya Sans", "Trebuchet MS", sans-serif;
  font-size: 1.0625rem;
  font-weight: 500;
  line-height: 1.5;
  color: var(--num-ink);
}
.num-brand {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  margin-right: auto;
  font-family: Alegreya, Georgia, serif;
  font-weight: 650;
  font-size: 1.4rem;
  line-height: 1;
  letter-spacing: -0.025em;
  color: var(--num-ink);
  text-decoration: none;
}
.num-tabs {
  display: flex;
  align-items: stretch;
  gap: clamp(1rem, 2.4vw, 2rem);
}
.num-tabs a {
  display: inline-flex;
  align-items: center;
  position: relative;
  color: var(--num-body);
  text-decoration: none;
  padding-inline: 0.1rem;
}
.num-tabs a:hover,
.num-tabs a[aria-current="page"] {
  color: var(--num-ink);
}
.num-tabs a[aria-current="page"]::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  bottom: -1px;
  height: 2px;
  background: var(--num-signal);
}
.num-util {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  padding-left: clamp(1rem, 2.2vw, 1.75rem);
  position: relative;
}
.num-util::before {
  content: "";
  position: absolute;
  left: 0;
  height: 1.15rem;
  border-left: 1px solid var(--num-line);
}
.num-gh {
  color: var(--num-body);
  text-decoration: none;
  white-space: nowrap;
}
.num-brand:hover, .num-gh:hover {
  color: var(--num-ink);
}
.num-nav :focus-visible {
  outline: 2px solid var(--num-signal);
  outline-offset: 2px;
}
@media (width < 42.5rem) {
  .num-nav {
    flex-wrap: wrap;
    gap: 0 0.5rem;
  }
  .num-brand { min-height: 3.5rem; }
  .num-util { padding-left: 0; gap: 0.5rem; }
  .num-util::before { display: none; }
  .num-tabs {
    order: 1;
    width: 100%;
    justify-content: space-between;
    min-height: 2.6rem;
    gap: 0.5rem;
  }
}

* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--num-paper);
  color: var(--num-ink);
  font: 1.125rem/1.45 var(--sans);
}
h1, h2, h3, h4 {
  font-family: var(--serif);
  font-weight: 550;
  line-height: 1.2;
  letter-spacing: -0.02em;
}
a { color: var(--num-blue); text-underline-offset: 0.18em; }
main a:hover, .paper-nav a:hover { color: var(--num-signal); }
:focus-visible { outline: 2px solid var(--num-signal); outline-offset: 2px; }
"""

READER_CSS = """
  html { scroll-padding-top: 4rem; }
  main {
    width: min(89%, 46rem);
    margin-inline: auto;
    padding-block: 2rem 4rem;
    font: 1.1875rem/1.55 var(--serif);
    overflow-wrap: anywhere;
  }
  .paper-nav {
    position: sticky;
    top: 0;
    z-index: 1;
    background: var(--surface);
    border-bottom: 1px solid var(--num-line);
    font-size: 1rem;
  }
  .paper-nav-inner {
    width: min(89%, 46rem);
    margin-inline: auto;
    padding-block: 0.6rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
  }
  .paper-nav a { text-decoration: none; font-weight: 500; white-space: nowrap; }
  .nav-title { color: var(--num-body); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  h1, h2, h3, h4 { margin-top: 1.8em; margin-bottom: 0.6em; }
  h1 { font-size: 1.8rem; }
  h2 { font-size: 1.35rem; border-bottom: 1px solid var(--num-line); padding-bottom: 0.25rem; }
  p { text-align: justify; hyphens: auto; }
  figure { margin: 1.6rem 0; text-align: center; }
  figure img, main svg { max-width: 100%; height: auto; background: #fff; border-radius: 6px; padding: 4px; }
  figcaption { font-size: 0.9rem; color: var(--num-body); margin-top: 0.5rem; text-align: left; }
  table { width: 100%; border-collapse: collapse; margin: 1.4rem 0; font-size: 0.88rem; font-family: var(--sans); display: block; overflow-x: auto; }
  th, td { padding: 0.45rem 0.65rem; border-bottom: 1px solid var(--num-line); }
  thead th { border-top: 2px solid var(--num-ink); border-bottom: 1.5px solid var(--num-ink); font-weight: 600; }
  tbody tr:last-child td { border-bottom: 2px solid var(--num-ink); }
  pre, code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.88em; }
  pre { overflow-x: auto; }
  math { max-width: 100%; overflow-x: auto; }
  math[display="block"] { padding: 0.35rem 0; }
  .paper-header { border-top: 2px solid var(--num-ink); border-bottom: 1px solid var(--num-line); padding: 1.1rem 0 1rem; margin-bottom: 1.4rem; text-align: center; }
  .paper-venue { font-family: var(--sans); font-size: 1rem; color: var(--num-body); margin: 0 0 0.55rem; text-align: center; }
  .paper-title { margin: 0 0 0.35rem; font-size: 1.85rem; line-height: 1.25; }
  .paper-subtitle { font-style: italic; color: var(--num-body); margin: 0 0 0.65rem; text-align: center; }
  .paper-authors { font-family: var(--sans); font-size: 0.92rem; font-weight: 600; margin: 0; text-align: center; }
  .paper-abstract { background: var(--surface); border: 1px solid var(--num-line); border-radius: 6px; padding: 0.9rem 1.2rem; margin: 0 0 1.8rem; font-size: 1.0625rem; }
  .paper-abstract h2 { font-size: 1.0625rem; border-bottom: none; margin: 0 0 0.45rem; padding: 0; text-align: center; }
  .paper-keywords { font-size: 0.88rem; margin: 0.6rem 0 0; }
"""


def human_size(path: Path) -> str:
    size = float(path.stat().st_size)
    for unit in ("B", "K", "M"):
        if size < 1024 or unit == "M":
            return f"{size:.0f}{unit}" if unit != "M" else f"{size:.1f}M"
        size /= 1024
    return f"{size:.0f}B"


def _compile_paper(
    root: Path,
    pdfs_dir: Path,
    html_dir: Path,
    entry: tuple[int, str, str, str, str, str, str],
) -> tuple[int, str, str]:
    """Compile a single manuscript to PDF + HTML5 and return (index_num, tab_id, card_html)."""
    num, tab_id, badge, slug, title, venues, summary = entry
    src = root / slug / "manuscript" / "main.typ"
    pdf_out = pdfs_dir / f"{slug}.pdf"
    html_raw = html_dir / f"{slug}.raw.html"
    html_out = html_dir / f"{slug}.html"

    pdf_out.unlink(missing_ok=True)
    html_raw.unlink(missing_ok=True)
    html_out.unlink(missing_ok=True)

    with _PRINT_LOCK:
        print(f"Compiling {slug} (PDF + HTML5)...", flush=True)
    try:
        pdf_proc = subprocess.Popen(
            ["typst", "compile", "--root", str(root), str(src), str(pdf_out)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        html_proc = subprocess.Popen(
            [
                "typst",
                "compile",
                "--features",
                "html",
                "--format",
                "html",
                "--root",
                str(root),
                str(src),
                str(html_raw),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        pdf_stdout, pdf_stderr = pdf_proc.communicate()
        html_stdout, html_stderr = html_proc.communicate()
        if pdf_proc.returncode != 0 or not pdf_out.exists():
            if pdf_stderr:
                print(pdf_stderr, file=sys.stderr)
            raise subprocess.CalledProcessError(
                pdf_proc.returncode or 1, pdf_proc.args, pdf_stdout, pdf_stderr
            )
        if html_proc.returncode != 0 or not html_raw.exists():
            if html_stderr:
                print(html_stderr, file=sys.stderr)
            raise subprocess.CalledProcessError(
                html_proc.returncode or 1, html_proc.args, html_stdout, html_stderr
            )
    except Exception:
        pdf_out.unlink(missing_ok=True)
        html_raw.unlink(missing_ok=True)
        html_out.unlink(missing_ok=True)
        raise

    html = html_raw.read_text(encoding="utf-8")
    paper_nav = (
        '<nav class="paper-nav" aria-label="Paper navigation">'
        '<div class="paper-nav-inner">'
        f'<a href="../#{tab_id}">&larr; All papers</a>'
        f'<span class="nav-title">{title}</span>'
        f'<a href="../pdfs/{slug}.pdf">PDF</a>'
        "</div></nav>"
    )
    styles = f'<style id="numenomics-reader">{SITE_CSS}{READER_CSS}</style>'
    html = html.replace("</head>", styles + "</head>", 1)
    html = html.replace("<body>", f"<body>{HEADER_HTML}{paper_nav}<main>", 1)
    html = html.replace("</body>", "</main></body>", 1)
    html_out.write_text(html, encoding="utf-8")
    html_raw.unlink(missing_ok=True)

    size_str = human_size(pdf_out)
    badge_cls = "badge badge-archive" if tab_id == "archive" else "badge"
    card_html = (
        f'<article class="card">'
        f'<div class="meta"><span class="{badge_cls}">Paper {num:02d} &middot; {badge}</span><span class="venue">{venues}</span></div>'
        f"<h2>{title}</h2>"
        f'<p class="summary">{summary}</p>'
        f'<div class="actions"><a href="html/{slug}.html">Read HTML</a><a href="pdfs/{slug}.pdf">PDF ({size_str})</a></div>'
        f"</article>"
    )
    return num, tab_id, card_html


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    site = root / "site"
    pdfs_dir = site / "pdfs"
    html_dir = site / "html"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    active_papers = [
        entry for entry in PAPERS if (root / entry[3] / "manuscript" / "main.typ").exists()
    ]
    # Each paper spawns PDF + HTML5 typst compiles concurrently, so cap paper-level
    # workers at half the CPU count (min 1) to saturate all cores without thrashing.
    max_workers = max(1, (os.cpu_count() or 2) // 2)
    compiled: dict[int, tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_compile_paper, root, pdfs_dir, html_dir, entry): idx
            for idx, entry in enumerate(active_papers)
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            _, tab_id, card_html = fut.result()
            compiled[idx] = (tab_id, card_html)

    cards_by_tab: dict[str, list[str]] = {tab_id: [] for tab_id, _, _ in TABS}
    for idx in range(len(active_papers)):
        tab_id, card_html = compiled[idx]
        cards_by_tab[tab_id].append(card_html)
    total_papers = len(active_papers)

    tab_buttons: list[str] = []
    tab_panels: list[str] = []
    for idx, (tab_id, label, desc) in enumerate(TABS):
        count = len(cards_by_tab[tab_id])
        selected = "true" if idx == 0 else "false"
        hidden = "" if idx == 0 else " hidden"
        tab_buttons.append(
            f'<button type="button" class="tier-tab" role="tab" id="tab-{tab_id}" '
            f'aria-controls="panel-{tab_id}" aria-selected="{selected}" data-tab="{tab_id}">'
            f'{label} <span class="tier-count">{count}</span></button>'
        )
        tab_panels.append(
            f'<section class="tier-panel" role="tabpanel" id="panel-{tab_id}" '
            f'aria-labelledby="tab-{tab_id}"{hidden}>'
            f'<p class="tier-desc">{desc}</p>'
            f'{"".join(cards_by_tab[tab_id])}'
            f"</section>"
        )

    build_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    short_sha = os.environ.get("GITHUB_SHA", "local")[:7]

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Numenomics Research Papers</title>
  <style>
{SITE_CSS}
    main {{ width: min(89%, 55rem); margin: 0 auto; padding: 2.25rem 0 3rem; }}
    main header {{ border-bottom: 1px solid var(--num-ink); padding-bottom: 1rem; }}
    h1 {{ margin: 0 0 0.35rem; font-size: clamp(2rem, 3.8vw, 3.25rem); }}
    .sub {{ color: var(--num-body); margin: 0; }}
    .tier-tabs {{ display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 1.25rem 0 0.5rem; padding-bottom: 0.85rem; border-bottom: 1px solid var(--num-line); }}
    .tier-tab {{ appearance: none; background: transparent; border: 1px solid var(--num-line); color: var(--num-body); font: 500 0.96rem/1.2 var(--sans); padding: 0.45rem 0.9rem; border-radius: 999px; cursor: pointer; display: inline-flex; align-items: center; gap: 0.4rem; }}
    .tier-tab:hover {{ color: var(--num-ink); border-color: var(--num-ink); }}
    .tier-tab[aria-selected="true"] {{ background: var(--num-ink); color: var(--num-paper); border-color: var(--num-ink); }}
    .tier-count {{ font-size: 0.82rem; opacity: 0.8; }}
    .tier-desc {{ color: var(--num-body); font-size: 1rem; margin: 0.85rem 0 0.35rem; }}
    footer {{ color: var(--num-body); margin-top: 1.5rem; font-size: 1rem; }}
    .card {{ border-bottom: 1px solid var(--num-line); padding-block: 1.4rem; }}
    .meta {{ display: flex; justify-content: space-between; gap: 0.25rem 1rem; flex-wrap: wrap; font-size: 1rem; }}
    .badge {{ color: var(--num-green); font-weight: 500; }}
    .badge-archive {{ color: var(--num-body); }}
    .venue {{ color: var(--num-body); }}
    h2 {{ font-size: 1.55rem; margin: 0.35rem 0 0.45rem; text-wrap: pretty; }}
    .summary {{ color: var(--num-body); font-size: 0.98rem; margin: 0 0 0.7rem; }}
    .actions {{ display: flex; gap: 1.25rem; font-weight: 500; }}
  </style>
</head>
<body>
  {HEADER_HTML}
  <main>
    <header>
      <h1>Numenomics Research Papers</h1>
      <p class="sub">Organized by maturity: peer-review manuscripts, work in progress, technical notes, and archived drafts.</p>
    </header>
    <div class="tier-tabs" role="tablist" aria-label="Manuscript maturity tiers">
      {"".join(tab_buttons)}
    </div>
    {"".join(tab_panels)}
    <footer>Compiled from Typst sources &middot; Commit <code>{short_sha}</code> &middot; {build_time}</footer>
  </main>
  <script>
    (function () {{
      var buttons = Array.prototype.slice.call(document.querySelectorAll(".tier-tab"));
      var panels = Array.prototype.slice.call(document.querySelectorAll(".tier-panel"));
      function activate(tabId, updateHash) {{
        var matched = buttons.some(function (b) {{ return b.dataset.tab === tabId; }});
        var activeId = matched ? tabId : buttons[0].dataset.tab;
        buttons.forEach(function (btn) {{
          btn.setAttribute("aria-selected", btn.dataset.tab === activeId ? "true" : "false");
        }});
        panels.forEach(function (panel) {{
          panel.hidden = panel.id !== "panel-" + activeId;
        }});
        if (updateHash && window.history && window.history.replaceState) {{
          window.history.replaceState(null, "", "#" + activeId);
        }}
      }}
      buttons.forEach(function (btn) {{
        btn.addEventListener("click", function () {{ activate(btn.dataset.tab, true); }});
      }});
      window.addEventListener("hashchange", function () {{
        activate(window.location.hash.replace(/^#/, ""), false);
      }});
      activate(window.location.hash.replace(/^#/, ""), false);
    }})();
  </script>
</body>
</html>
"""
    (site / "index.html").write_text(index_html, encoding="utf-8")
    not_found_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>404 · Numenomics Research Papers</title>
  <style>
{SITE_CSS}
    main {{ padding-block: 15vh; text-align: center; }}
    h1 {{ font-size: clamp(2rem, 3.8vw, 3.25rem); margin: 0; }}
    p {{ color: var(--num-body); }}
  </style>
</head>
<body>
  {HEADER_HTML}
  <main>
    <h1>404 · Manuscript not found</h1>
    <p>The requested path does not match a published manuscript.</p>
    <p><a href="/">&larr; Return to Numenomics Research Papers</a></p>
  </main>
</body>
</html>
"""
    (site / "404.html").write_text(not_found_html, encoding="utf-8")
    print(f"Built site with {total_papers} papers across {len(TABS)} tabs.")


if __name__ == "__main__":
    main()
