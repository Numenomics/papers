#!/usr/bin/env python3
"""Compile all Typst manuscripts to PDF + HTML5 and generate site/index.html."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from html import escape
from pathlib import Path

_PRINT_LOCK = threading.Lock()

# Tab id, label, and a description where the label and badges leave something unsaid.
TABS = [
    (
        "manuscripts",
        "Manuscripts",
        "Working preprints in preparation for peer review.",
    ),
    (
        "in-progress",
        "In Progress",
        "Specialist methods awaiting verification or baseline comparisons before submission.",
    ),
    (
        "notes",
        "Technical Notes",
        "Empirical studies, negative results, and engineering notes.",
    ),
    (
        "archive",
        "Archive",
        "",
    ),
]

# Number, tab id, badge, directory, title, target venues, and summary.
# Leave badge empty when the tab already names the category. Target venues stay
# internal to this script and do not appear on the site.
PAPERS = [
    # Manuscripts: Peer-review candidates
    (
        27,
        "manuscripts",
        "",
        "27-verified-fp64-ppl-kernels",
        "Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation",
        "Working Preprint",
        "Lean 4–verified binary64 probabilistic kernels, curvature-bounded OrderedSoftplus and tail-stable bijectors, tail-stabilized forward-over-reverse HVPs, 23-value IEEE-754 matrix audits, and 32-model MCMC evaluation.",
    ),
    (
        26,
        "manuscripts",
        "",
        "26-spectral-neck-pencils",
        "Spectral Neck Pencils and Neck-Mass Discrimination: Affine-Invariant Black-Box Discovery of Scale Funnels without Prior–Likelihood Confusion",
        "Working Preprint",
        "Two-point Hessian pencil discovery of rotated multi-driver scale funnels, affine-invariant neck-mass discrimination separating priors from likelihood blocks, unimodular complement shear, and 37 machine-checked Lean 4 lemmas.",
    ),
    (
        25,
        "manuscripts",
        "",
        "25-proof-carrying-ppl",
        "Proof-Carrying Compilation for Probabilistic Programming: Exact Measure-Preserving Structural Passes with Minimal-TCB Certificate Replay",
        "Working Preprint",
        "Exact unnormalized-measure soundness for eight constrained-frame structural passes mechanized in Lean 4, SHA-256-sealed Farkas certificate replay with a minimal Rust TCB, and two-layer differential verification.",
    ),
    (
        23,
        "manuscripts",
        "",
        "23-cascade",
        "Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo",
        "JCGS / JMLR / Bayesian Analysis",
        "White-box affine peeling, first-order Schur and Woodbury marginalization, audited compiled densities, basin-evidence screening, coordinate symmetry, heavy-tail IMH, bounded WALNUTS, and Lean 4 / compiler-IR verification boundaries.",
    ),
    (
        18,
        "manuscripts",
        "",
        "18-split-reference-evaluation",
        "Split-Reference Risk Estimation, Formal Auditing, and Adversarial Evaluation of Posterior Samplers",
        "JCGS / Statistics & Computing",
        "Split-reference risk and variance identities, Lean 4 bug-finding audit, and red-team evaluation.",
    ),
    (
        14,
        "manuscripts",
        "",
        "14-psis-hurwitz-concentration",
        "Midpoint Bias and Clipping in Pareto-Smoothed Importance Sampling",
        "JMLR / Bayesian Analysis",
        "Finite-sample Pareto order-statistic bias, max-clipping Fréchet variance, and self-normalized ratio limits.",
    ),
    (
        6,
        "manuscripts",
        "",
        "06-fep-model-graph",
        "Estimating and Checking Bayes Factors on a Graph",
        "Bayesian Analysis / JCGS",
        "Cycle-closure GLS reconciliation, coherent-shift invisibility, and imperfect-anchor detectability bounds.",
    ),
    (
        9,
        "manuscripts",
        "",
        "09-stein-sos-moments",
        "Sampling-Free Certified Global Posterior Expectations via Stein-Constrained Moment-SOS Hierarchies",
        "SIAM/ASA JUQ / Statistics & Computing",
        "Compact polynomial posterior enclosures with exact dyadic rational dual Gram certificates.",
    ),
    # In Progress: Working preprints and specialist methods with open gates
    (
        22,
        "in-progress",
        "",
        "22-posterior-batch-selection",
        "Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion",
        "Annals of Statistics / JRSS-B",
        "Parameter-free projected log-weight deletion under reverse KL, 12mD oracle regret, VAROPT separation, and a Bayesian logistic-Laplace study.",
    ),
    (
        21,
        "in-progress",
        "",
        "21-bridge-minimax",
        "Minimax Optimality of Bridge Sampling under Adaptive Allocation",
        "Annals of Statistics / Biometrika / Bayesian Analysis",
        "All-estimator adaptive lower bound matching Bennett's constant, unequal-cost allocation dichotomy, and reversible-chain spectral-gap extension.",
    ),
    (
        20,
        "in-progress",
        "",
        "20-quantitative-sbc",
        "What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration",
        "JRSS-B / JASA / JMLR",
        "Normalizer-free TV brackets, adaptive oracle 2a - a^2 testing boundary, mixing-free paired-branch audit, and 30,720-run Cascade replay.",
    ),
    (
        19,
        "in-progress",
        "",
        "19-product-pinsker",
        "Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence",
        "IEEE TIT / Bernoulli",
        "Exact finite-m product Pinsker curve, Poisson limit with O(1/m) correction, quantitative stability, and fixed-divergence batch selection.",
    ),
    (
        17,
        "in-progress",
        "",
        "17-epistemic-pfn",
        "Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks",
        "NeurIPS / ICML / JMLR",
        "Working preprint on projective predictive laws and integer certificates; pending full editorial audit.",
    ),
    (
        5,
        "in-progress",
        "",
        "05-crown-os-star",
        "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
        "SISC / Statistics & Computing",
        "Needs end-to-end outward-rounded constants (no ULP slack) and a direct A* sampling baseline.",
    ),
    (
        13,
        "in-progress",
        "",
        "13-single-pass-genbayes",
        "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
        "Bayesian Analysis / Statistics & Computing",
        "Needs asymptotic inverse-covariance repair and comparison against modern SMC/bootstrap calibration.",
    ),
    # Technical Notes: Engineering reports, negative results, prototypes
    (
        24,
        "notes",
        "Technical Report",
        "24-numenomics-methodology-report",
        "Proof-First, Zero-Trust, Human-Steered: Transferable Practices from Agent-Assisted Scientific Software Research",
        "Technical Report / Blog Draft",
        "Five transferable engineering, verification, evaluation, and multi-model orchestration principles distilled from building Numenomics, Cascade, Pudding, APIN, and bayesgrove.",
    ),
    (
        15,
        "notes",
        "Engineering Report",
        "15-cascade",
        "Cascade for Budgeted Posterior Inference (+ Coupled Final Moves)",
        "",
        "Historical Cascade evaluation and companion variance-reduction / post-acceptance counterexample note.",
    ),
    (
        7,
        "notes",
        "Prototype Note",
        "07-compiler-reparam-hmc",
        "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
        "",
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
        "",
        "Held as an internal engineering snapshot; split-reference evaluation extracted to Paper 18.",
    ),
    (
        12,
        "archive",
        "Absorbed",
        "12-aegis-amortized-exact",
        "Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison",
        "",
        "Coherent-shift kernel and broad-reference anchor results absorbed into Paper 06.",
    ),
    (
        1,
        "archive",
        "Shelved",
        "01-jet-sheaf-atlas",
        "Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling",
        "",
        "Shelved due to inactive pipeline machinery and unresolved curved-chart evidence bias.",
    ),
    (
        2,
        "archive",
        "Shelved",
        "02-spatial-jit-km",
        "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
        "",
        "Shelved; ablations show single-tier primitives outperform the three-tier cascade.",
    ),
    (
        8,
        "archive",
        "Shelved",
        "08-polished-blackbox-inla",
        "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
        "",
        "Shelved pending comparisons against R-INLA, TMB, and corrected integrated Laplace.",
    ),
    (
        10,
        "archive",
        "Superseded",
        "10-coalescence-unbiased-hmc",
        "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
        "",
        "Censoring bias limits and self-red-team failure analysis moved to Paper 18.",
    ),
]

SITE_URL = "https://papers.numenomics.com"

HEAD_HTML = """  <meta name="color-scheme" content="light dark">
  <script>
    // Apply the saved theme before the first paint.
    try {
      const theme = localStorage.getItem("starlight-theme");
      if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
    } catch {}
  </script>
  <link rel="icon" href="/favicon.ico" sizes="16x16 32x32 48x48">
  <link rel="icon" type="image/png" sizes="32x32" href="/assets/brand/favicon-32.png">
  <link rel="apple-touch-icon" href="/assets/brand/apple-touch-icon.png">
  <link rel="preload" href="https://numenomics.com/assets/fonts/alegreya-roman.woff2" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="/assets/tokens.css">
  <link rel="stylesheet" href="/assets/chrome.css">
  <link rel="stylesheet" href="/assets/papers.css">
  <script defer src="/assets/theme.js"></script>
"""

HEADER_HTML = """<header class="num-header">
    <div class="num-nav">
      <a class="num-brand" href="https://numenomics.com/">
        <img src="/assets/brand/logo-80.webp" width="40" height="40" alt="">
        <span>Numenomics</span>
      </a>
      <nav class="num-tabs" aria-label="Numenomics sites">
        <a href="https://numenomics.com/docs/">Docs</a>
        <a href="https://apin.numenomics.com/">apin</a>
        <a href="https://atlas.numenomics.com/">Atlas</a>
        <a href="https://eval.numenomics.com/">Eval</a>
        <a href="https://papers.numenomics.com/" aria-current="page">Papers</a>
        <a class="num-gh" href="https://github.com/Numenomics">GitHub</a>
      </nav>
      <label class="theme" hidden>
        <span class="sr-only">Theme</span>
        <select autocomplete="off">
          <option value="">Auto</option>
          <option value="light">Light</option>
          <option value="dark">Dark</option>
        </select>
      </label>
    </div>
  </header>"""


def social_meta(title: str, description: str, path: str, og_type: str) -> str:
    """Return the description, canonical link and Open Graph tags for one page."""
    title, description = escape(title), escape(description)
    url = f"{SITE_URL}{path}"
    return f"""  <meta name="description" content="{description}">
  <link rel="canonical" href="{url}">
  <meta property="og:type" content="{og_type}">
  <meta property="og:site_name" content="Numenomics">
  <meta property="og:title" content="{title}">
  <meta property="og:description" content="{description}">
  <meta property="og:url" content="{url}">
  <meta property="og:image" content="{SITE_URL}/assets/brand/og.png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="Numenomics, with a watercolor of a snail pulling a plow under the Big Dipper">
  <meta name="twitter:card" content="summary_large_image">
"""


def footer_html(stamp: bool = True) -> str:
    """Return the shared footer, by default stamped with the commit and time of this build."""
    stamp_html = ""
    if stamp:
        build_time = datetime.now(timezone.utc).strftime("%Y-%m-%d at %H:%M UTC")
        sha = os.environ.get("GITHUB_SHA", "")[:7]
        commit = f" from commit <code>{sha}</code>" if sha else ""
        stamp_html = f"\n    <p>Compiled with Typst{commit} on {build_time}.</p>"
    return f"""<footer class="num-footer">
    <p>Logo painted by my <a href="https://www.artandfun.net/">lovely mom</a>.</p>{stamp_html}
    <nav aria-label="Project">
      <a href="https://github.com/Numenomics/papers/blob/main/LICENSE">Apache-2.0</a>
      <a href="https://github.com/Numenomics">GitHub</a>
    </nav>
  </footer>"""


def copy_assets(root: Path, site: Path) -> None:
    """Copy the tracked styles, scripts, math font and brand images into the built site."""
    shutil.rmtree(site / "assets", ignore_errors=True)
    shutil.copytree(
        root / "assets", site / "assets", ignore=shutil.ignore_patterns("favicon.ico")
    )
    shutil.copy2(root / "assets" / "favicon.ico", site / "favicon.ico")


def human_size(path: Path) -> str:
    size = path.stat().st_size
    return f"{size / 1e6:.1f} MB" if size >= 999_500 else f"{size / 1e3:.0f} KB"


def link_papers(summary: str) -> str:
    """Escape a summary and link each "Paper NN" in it to that paper."""
    slugs = {f"{num:02d}": slug for num, _, _, slug, *_ in PAPERS}

    def link(match: re.Match[str]) -> str:
        slug = slugs.get(match[1])
        return f'<a href="/html/{slug}.html">{match[0]}</a>' if slug else match[0]

    return re.sub(r"Paper (\d\d)", link, escape(summary, quote=False))


def extract_figures(html: str, slug: str, figures_dir: Path) -> str:
    """Move the SVGs that Typst inlines into files and link each one for full-size viewing."""
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        name = f"{slug}-{count}.svg"
        (figures_dir / name).write_bytes(base64.b64decode(match["data"]))
        url = f"/figures/{name}"
        caption = re.match(r"\s*<figcaption[^>]*>(Figure\W\d+)", html[match.end() :])
        label = caption[1] if caption else "figure"
        return (
            f'{match["before"]}{url}{match["after"]}'
            f'<a class="figure-link" href="{url}" aria-label="Open {label} full size">Open full size</a>'
        )

    return re.sub(
        r'(?P<before><img src=")data:image/svg\+xml;base64,(?P<data>[^"]+)(?P<after>"[^>]*>)',
        replace,
        html,
    )


def _compile_paper(
    root: Path,
    pdfs_dir: Path,
    html_dir: Path,
    figures_dir: Path,
    entry: tuple[int, str, str, str, str, str, str],
    footer: str,
) -> tuple[int, str, str]:
    """Compile a single manuscript to PDF + HTML5 and return (index_num, tab_id, card_html)."""
    num, tab_id, badge, slug, title, _venues, summary = entry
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

    html = extract_figures(html_raw.read_text(encoding="utf-8"), slug, figures_dir)
    html = html.replace("<table", '<div class="scroll"><table').replace("</table>", "</table></div>")
    title_html = escape(title, quote=False)
    reader_nav = (
        '<nav class="reader-nav" aria-label="Paper navigation"><div>'
        f'<a href="/#{tab_id}">&larr; All papers</a>'
        f'<p><span class="running-title">{title_html}</span>'
        f'<span class="running-number">Paper {num:02d}</span></p>'
        f'<a href="/pdfs/{slug}.pdf">PDF</a>'
        "</div></nav>"
    )
    head = (
        social_meta(title, summary, f"/html/{slug}", "article")
        + HEAD_HTML
        + '  <script defer src="/assets/reader.js"></script>\n'
    )
    html = html.replace("</head>", f"\n{head}</head>", 1)
    html = html.replace(
        "<body>", f'<body>\n  {HEADER_HTML}\n  {reader_nav}\n  <main class="reader">', 1
    )
    html = html.replace("</body>", f"</main>\n  {footer}\n</body>", 1)
    html_out.write_text(html, encoding="utf-8")
    html_raw.unlink(missing_ok=True)

    status = f'\n          <p class="paper-status">{badge}</p>' if badge else ""
    card_html = f"""
      <article class="paper">
        <div class="paper-label">
          <p class="paper-number">Paper {num:02d}</p>{status}
        </div>
        <div>
          <h2><a href="/html/{slug}.html">{title_html}</a></h2>
          <p class="summary">{link_papers(summary)}</p>
        </div>
        <p class="paper-links"><a href="/html/{slug}.html">Read HTML</a> <a href="/pdfs/{slug}.pdf">PDF ({human_size(pdf_out)})</a></p>
      </article>"""
    return num, tab_id, card_html


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    site = root / "site"
    pdfs_dir = site / "pdfs"
    html_dir = site / "html"
    figures_dir = site / "figures"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(figures_dir, ignore_errors=True)
    figures_dir.mkdir()
    copy_assets(root, site)
    footer = footer_html()

    active_papers = [
        entry for entry in PAPERS if (root / entry[3] / "manuscript" / "main.typ").exists()
    ]
    # Each paper spawns PDF + HTML5 typst compiles concurrently, so cap paper-level
    # workers at half the CPU count (min 1) to saturate all cores without thrashing.
    max_workers = max(1, (os.cpu_count() or 2) // 2)
    compiled: dict[int, tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_compile_paper, root, pdfs_dir, html_dir, figures_dir, entry, footer): idx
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
            f'<button type="button" role="tab" id="tab-{tab_id}" '
            f'aria-controls="panel-{tab_id}" aria-selected="{selected}" data-tab="{tab_id}">'
            f"{label} <span>{count}</span></button>"
        )
        desc_html = f'<p class="tier-desc">{desc}</p>' if desc else ""
        tab_panels.append(
            f'<section role="tabpanel" id="panel-{tab_id}" '
            f'aria-labelledby="tab-{tab_id}"{hidden}>'
            f"{desc_html}"
            f'{"".join(cards_by_tab[tab_id])}'
            f"</section>"
        )

    index_meta = social_meta(
        "Numenomics Research Papers",
        "Working papers and technical notes on sampling, estimation, and verification, in HTML and PDF.",
        "/",
        "website",
    )
    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Numenomics Research Papers</title>
{index_meta}{HEAD_HTML}  <script defer src="/assets/tabs.js"></script>
  <noscript><style>.tabs {{ display: none; }} [role="tabpanel"][hidden] {{ display: block; }}</style></noscript>
</head>
<body>
  {HEADER_HTML}

  <main class="index">
    <h1>Research Papers</h1>
    <div class="tabs" role="tablist" aria-label="Papers by status">
      {"".join(tab_buttons)}
    </div>
    {"".join(tab_panels)}
  </main>

  {footer}
</body>
</html>
"""
    (site / "index.html").write_text(index_html, encoding="utf-8")

    not_found_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Page not found — Numenomics</title>
  <meta name="robots" content="noindex">
{HEAD_HTML}</head>
<body>
  {HEADER_HTML.replace(' aria-current="page"', "")}

  <main class="missing">
    <img src="/assets/brand/logo-480.webp" width="480" height="480" alt="">
    <h1>Page not found</h1>
    <p>Go to the <a href="/">research papers</a> or the <a href="https://numenomics.com/">Numenomics home page</a>.</p>
  </main>

  {footer_html(stamp=False)}
</body>
</html>
"""
    (site / "404.html").write_text(not_found_html, encoding="utf-8")
    print(f"Built site with {total_papers} papers across {len(TABS)} tabs.")


if __name__ == "__main__":
    main()
