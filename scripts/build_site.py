#!/usr/bin/env python3
"""Build papers.numenomics.com from the Typst manuscripts and their versions.json files.

    build_site.py                 compile every paper, write site/, then run the checks
    build_site.py --check         check versions.json, HISTORY.md and the built site/
    build_site.py --seal          record the hashes of each new, unpublished version
    build_site.py --archive SLUG  commit a copy of the published version before revising it
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import public_safety
import versions
from public_safety import SITE_URL
from versions import Entry, Paper, VersionError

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

# Directory, title, target venues, and summary, in display order. The tab, the badge and the
# changelog come from <slug>/versions.json. Target venues stay internal to this script.
PAPERS = [
    # Manuscripts: peer-review candidates
    (
        "27-verified-fp64-ppl-kernels",
        "Machine-Checked Floating-Point Stabilization for Probabilistic Kernels, Smooth Bijectors, and Exact Second-Order Automatic Differentiation",
        "Working Preprint",
        "Lean 4–verified binary64 probabilistic kernels, curvature-bounded OrderedSoftplus and tail-stable bijectors, tail-stabilized forward-over-reverse HVPs, 23-value IEEE-754 matrix audits, and 32-model MCMC evaluation.",
    ),
    (
        "26-spectral-neck-pencils",
        "Spectral Neck Pencils and Neck-Mass Discrimination: Affine-Invariant Black-Box Discovery of Scale Funnels without Prior–Likelihood Confusion",
        "Working Preprint",
        "Two-point Hessian pencil discovery of rotated multi-driver scale funnels, affine-invariant neck-mass discrimination separating priors from likelihood blocks, unimodular complement shear, and 37 machine-checked Lean 4 lemmas.",
    ),
    (
        "25-proof-carrying-ppl",
        "Proof-Carrying Compilation for Probabilistic Programming: Exact Measure-Preserving Structural Passes with Minimal-TCB Certificate Replay",
        "Working Preprint",
        "Exact unnormalized-measure soundness for eight constrained-frame structural passes mechanized in Lean 4, SHA-256-sealed Farkas certificate replay with a minimal Rust TCB, and two-layer differential verification.",
    ),
    (
        "23-cascade",
        "Cascade: Structural Program Analysis and Conditional-Gaussian Marginalization for Adaptive Hamiltonian Monte Carlo",
        "JCGS / JMLR / Bayesian Analysis",
        "White-box affine peeling, first-order Schur and Woodbury marginalization, audited compiled densities, basin-evidence screening, coordinate symmetry, heavy-tail IMH, bounded WALNUTS, and Lean 4 / compiler-IR verification boundaries.",
    ),
    (
        "18-split-reference-evaluation",
        "Split-Reference Risk Estimation, Formal Auditing, and Adversarial Evaluation of Posterior Samplers",
        "JCGS / Statistics & Computing",
        "Split-reference risk and variance identities, Lean 4 bug-finding audit, and red-team evaluation.",
    ),
    (
        "14-psis-hurwitz-concentration",
        "Midpoint Bias and Clipping in Pareto-Smoothed Importance Sampling",
        "JMLR / Bayesian Analysis",
        "Finite-sample Pareto order-statistic bias, max-clipping Fréchet variance, and self-normalized ratio limits.",
    ),
    (
        "06-fep-model-graph",
        "Estimating and Checking Bayes Factors on a Graph",
        "Bayesian Analysis / JCGS",
        "Cycle-closure GLS reconciliation, coherent-shift invisibility, and imperfect-anchor detectability bounds.",
    ),
    (
        "09-stein-sos-moments",
        "Sampling-Free Certified Global Posterior Expectations via Stein-Constrained Moment-SOS Hierarchies",
        "SIAM/ASA JUQ / Statistics & Computing",
        "Compact polynomial posterior enclosures with exact dyadic rational dual Gram certificates.",
    ),
    # In progress: working preprints and specialist methods with open gates
    (
        "22-posterior-batch-selection",
        "Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion",
        "Annals of Statistics / JRSS-B",
        "Parameter-free projected log-weight deletion under reverse KL, 12mD oracle regret, VAROPT separation, and a Bayesian logistic-Laplace study.",
    ),
    (
        "21-bridge-minimax",
        "Minimax Optimality of Bridge Sampling under Adaptive Allocation",
        "Annals of Statistics / Biometrika / Bayesian Analysis",
        "All-estimator adaptive lower bound matching Bennett's constant, unequal-cost allocation dichotomy, and reversible-chain spectral-gap extension.",
    ),
    (
        "20-quantitative-sbc",
        "What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration",
        "JRSS-B / JASA / JMLR",
        "Normalizer-free TV brackets, adaptive oracle 2a - a^2 testing boundary, mixing-free paired-branch audit, and 30,720-run Cascade replay.",
    ),
    (
        "19-product-pinsker",
        "Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence",
        "IEEE TIT / Bernoulli",
        "Exact finite-m product Pinsker curve, Poisson limit with O(1/m) correction, quantitative stability, and fixed-divergence batch selection.",
    ),
    (
        "17-epistemic-pfn",
        "Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks",
        "NeurIPS / ICML / JMLR",
        "Working preprint on projective predictive laws and integer certificates; pending full editorial audit.",
    ),
    (
        "05-crown-os-star",
        "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
        "SISC / Statistics & Computing",
        "Needs end-to-end outward-rounded constants (no ULP slack) and a direct A* sampling baseline.",
    ),
    (
        "13-single-pass-genbayes",
        "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
        "Bayesian Analysis / Statistics & Computing",
        "Needs asymptotic inverse-covariance repair and comparison against modern SMC/bootstrap calibration.",
    ),
    # Technical notes: engineering reports, negative results, prototypes
    (
        "24-numenomics-methodology-report",
        "Proof-First, Zero-Trust, Human-Steered: Transferable Practices from Agent-Assisted Scientific Software Research",
        "Technical Report / Blog Draft",
        "Five transferable engineering, verification, evaluation, and multi-model orchestration principles distilled from building Numenomics, Cascade, Pudding, APIN, and bayesgrove.",
    ),
    (
        "15-cascade",
        "Cascade for Budgeted Posterior Inference (+ Coupled Final Moves)",
        "",
        "Historical Cascade evaluation and companion variance-reduction / post-acceptance counterexample note.",
    ),
    (
        "07-compiler-reparam-hmc",
        "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
        "",
        "Traced-graph reparameterization study; needs fresh held-out families and manual noncentering controls.",
    ),
    (
        "03-bayes-afl",
        "Fuzzing Bayesian Samplers with Invertible Pushforward ASTs",
        "Technical Note / Blog Draft",
        "Adversarial target generator and red-team tooling; evaluation findings consolidated into Paper 18.",
    ),
    (
        "04-levy-curl-transport",
        "Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges",
        "Negative-Result Note / Blog Draft",
        "Documents null empirical gains and particle-genealogy collapse behind clean terminal weight diagnostics.",
    ),
    (
        "11-speculative-parallel-hmc",
        "Speculative Parallel-in-Time HMC on a T4 GPU",
        "Systems Engineering Note / Blog Draft",
        "Isolates surrogate-kernel speedups from speculative tree scheduling on a single GPU.",
    ),
    # Archive: superseded, absorbed, or shelved working drafts
    (
        "16-sota-posterior-engine",
        "A Two-Phase Posterior Engine with Split-Reference Evaluation",
        "",
        "Held as an internal engineering snapshot; split-reference evaluation extracted to Paper 18.",
    ),
    (
        "12-aegis-amortized-exact",
        "Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison",
        "",
        "Coherent-shift kernel and broad-reference anchor results absorbed into Paper 06.",
    ),
    (
        "01-jet-sheaf-atlas",
        "Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling",
        "",
        "Shelved due to inactive pipeline machinery and unresolved curved-chart evidence bias.",
    ),
    (
        "02-spatial-jit-km",
        "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
        "",
        "Shelved; ablations show single-tier primitives outperform the three-tier cascade.",
    ),
    (
        "08-polished-blackbox-inla",
        "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
        "",
        "Shelved pending comparisons against R-INLA, TMB, and corrected integrated Laplace.",
    ),
    (
        "10-coalescence-unbiased-hmc",
        "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
        "",
        "Censoring bias limits and self-red-team failure analysis moved to Paper 18.",
    ),
]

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


def footer_html() -> str:
    """Return the shared footer with the date of this build."""
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"""<footer class="num-footer">
    <p>Logo painted by my <a href="https://www.artandfun.net/">lovely mom</a>.</p>
    <p>Built <time datetime="{built}">{built}</time></p>
    <nav aria-label="Project">
      <a href="/changelog.html">Changelog</a>
      <a href="/LICENSE">Apache-2.0</a>
      <a href="https://github.com/Numenomics">GitHub</a>
    </nav>
  </footer>"""


def copy_assets(root: Path, site: Path) -> None:
    """Copy the tracked styles, scripts, math font, brand images and license into the site."""
    shutil.copytree(
        root / "assets", site / "assets", ignore=shutil.ignore_patterns("favicon.ico")
    )
    shutil.copy2(root / "assets" / "favicon.ico", site / "favicon.ico")
    # The license has no file extension, so tell browsers to show it instead of saving it.
    shutil.copy2(root / "LICENSE", site / "LICENSE")
    (site / "_headers").write_text("/LICENSE\n  Content-Type: text/plain; charset=utf-8\n")


def human_size(size: int) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 999_500 else f"{size / 1e3:.0f} KB"


def link_papers(text: str) -> str:
    """Escape a text, link each "Paper NN" in it to that paper, and mark its dates."""
    slugs = {slug[:2]: slug for slug, *_ in PAPERS}

    def link(match: re.Match[str]) -> str:
        slug = slugs.get(match[1])
        return f'<a href="/html/{slug}.html">{match[0]}</a>' if slug else match[0]

    linked = re.sub(r"Paper (\d\d)", link, escape(text, quote=False))
    return re.sub(r"\b\d{4}-\d\d-\d\d\b", r"<time>\g<0></time>", linked)


# Snapshots


@dataclass(frozen=True)
class Snapshot:
    """The fixed content of one version. The page around it may change."""

    pdf: bytes
    article: str  # Typst's HTML, which refers to each figure as figures/<name>
    figures: dict[str, bytes]

    @property
    def hashes(self) -> dict[str, str]:
        """Return the two hashes in versions.json.

        article_sha256 is the hash of what `sha256sum article.html figures/*` prints for the
        committed copy, so it covers every figure and its name.
        """
        files = {"article.html": self.article.encode()}
        files |= {f"figures/{name}": self.figures[name] for name in sorted(self.figures)}
        listing = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
        return {
            "pdf_sha256": hashlib.sha256(self.pdf).hexdigest(),
            "article_sha256": hashlib.sha256(listing.encode()).hexdigest(),
        }

    @classmethod
    def read(cls, folder: Path) -> Snapshot:
        return cls(
            (folder / "paper.pdf").read_bytes(),
            (folder / "article.html").read_text(encoding="utf-8"),
            {file.name: file.read_bytes() for file in sorted((folder / "figures").glob("*"))},
        )

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True)
        (folder / "paper.pdf").write_bytes(self.pdf)
        (folder / "article.html").write_text(self.article, encoding="utf-8")
        self.write_figures(folder / "figures")

    def write_figures(self, folder: Path) -> None:
        if self.figures:
            folder.mkdir(parents=True, exist_ok=True)
        for name, data in self.figures.items():
            (folder / name).write_bytes(data)


def compile_paper(root: Path, slug: str, entry: Entry) -> Snapshot:
    """Compile a manuscript as the given version.

    The fixed date and the embedded fonts make the output the same on every machine that runs
    the same Typst release, so its hashes can be checked.
    """
    base = ["typst", "compile", "--root", str(root), "--ignore-system-fonts",
            "--creation-timestamp", str(entry.timestamp)]
    source = str(root / slug / "manuscript" / "main.typ")
    with tempfile.TemporaryDirectory() as tmp:
        pdf, html = Path(tmp, "paper.pdf"), Path(tmp, "paper.html")
        jobs = [
            [*base, "--input", f"version={entry.version}", source, str(pdf)],
            [*base, "--features", "html", "--format", "html", source, str(html)],
        ]
        running = [subprocess.Popen(job, stderr=subprocess.PIPE, text=True) for job in jobs]
        errors = [process.communicate()[1] for process in running]
        for process, error in zip(running, errors):
            if process.returncode:
                raise RuntimeError(f"{slug} does not compile:\n{error}")
        figures: dict[str, bytes] = {}

        def extract(match: re.Match[str]) -> str:
            name = f"{slug}-{len(figures) + 1}.svg"
            figures[name] = base64.b64decode(match[2])
            return f"{match[1]}figures/{name}"

        article = re.sub(
            r'(<img src=")data:image/svg\+xml;base64,([^"]+)', extract, html.read_text(encoding="utf-8")
        )
        return Snapshot(pdf.read_bytes(), article, figures)


def load_snapshot(root: Path, paper: Paper, entry: Entry) -> Snapshot:
    """Return the content of a version, from its committed copy or from source, and check its hashes."""
    folder = versions.snapshot_dir(root, paper.slug, entry.version)
    if folder.is_dir():
        snapshot = Snapshot.read(folder)
        hint = "The committed copy was changed. Restore it."
    elif entry is paper.current:
        snapshot = compile_paper(root, paper.slug, entry)
        hint = (
            "The manuscript, the shared template or the Typst release changed. If this version is "
            "published, archive it and add a new version. If not, run scripts/build_site.py --seal."
        )
    else:
        raise VersionError([f"{paper.slug} {entry.version} has no committed copy in {folder}"])
    problems = [
        f"{paper.slug} {entry.version}: {name} is {found}, but versions.json has {entry.hashes[name]}. {hint}"
        for name, found in snapshot.hashes.items()
        if found != entry.hashes[name]
    ]
    if problems:
        raise VersionError(problems)
    return snapshot


def for_each_paper(papers: list[Paper], task) -> list:
    """Run a task for each paper in parallel. Each one can start two Typst processes, so use half the CPUs."""
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        return list(pool.map(task, papers))


# Pages


def version_badge(entry: Entry, href: str) -> str:
    return (
        f'<a class="version" href="{href}"><span class="sr-only">Version history, </span>'
        f'{entry.version} · <time datetime="{entry.date}">{entry.date}</time></a>'
    )


def entry_html(paper: Paper, entry: Entry, heading: str, mark: str) -> str:
    """Return one changelog entry. The mark is the label in its margin."""
    notes = "".join(f"<li>{link_papers(note)}</li>" for note in entry.notes)
    notes = f"<ul>{notes}</ul>" if notes else ""
    links = ""
    if entry.archived:
        links = (
            f'<p class="entry-links"><a href="{entry.html}">Read {entry.version}</a> '
            f'<a href="{entry.pdf}">PDF of {entry.version}</a></p>'
        )
    return f"""
      <li class="entry">
        <div class="entry-mark">{mark}</div>
        <div class="entry-body">
          <{heading}>{link_papers(entry.title)}</{heading}>
          <p class="kind" data-kind="{entry.kind}">{entry.label}</p>
          <p>{link_papers(entry.summary)}</p>
          {notes}{links}
        </div>
      </li>"""


def paper_changelog(paper: Paper) -> str:
    """Return the version history that closes each paper page."""
    items = []
    for entry in paper.entries:
        name = "" if entry.kind == "status" else f'<span class="entry-version">{entry.version}</span>'
        mark = f'{name}<time datetime="{entry.date}">{entry.date}</time>'
        items.append(entry_html(paper, entry, "h3", mark))
    return f"""
    <section class="changelog" id="changelog" aria-labelledby="changelog-title">
      <h2 id="changelog-title">Version history</h2>
      <p>Archived versions keep their address, and their PDFs do not change.
        Checksums are in the <a href="/versions/{paper.slug}/versions.json">version record</a>.</p>
      <ol class="entries">{"".join(items)}
      </ol>
    </section>"""


def version_line(paper: Paper, entry: Entry, pdf_url: str, pdf_size: int, pinned: bool) -> str:
    """Return the line under the authors: this version, its files and the other versions."""
    notice = ""
    if entry is not paper.current:
        notice = (
            f'<p class="paper-notice">This is {entry.version}, an earlier version. '
            f'<a href="/html/{paper.slug}.html">Read the current version, {paper.current.version}</a>.</p>'
        )
    elif paper.tier == "archive":
        status = next((item for item in paper.entries if item.kind == "status"), None)
        reason = f" {link_papers(status.summary)}" if status else ""
        notice = f'<p class="paper-notice"><strong>{escape(paper.status_badge)}.</strong>{reason}</p>'
    permanent = (
        f'<a href="/html/{paper.slug}.html">Latest version</a>'
        if pinned
        else f'<a href="{entry.html}">Permanent link to {entry.version}</a>'
    )
    others = [item for item in paper.snapshots if item is not entry]
    switcher = ""
    if others:
        links = " ".join(f'<a href="{item.html}">{item.version}</a>' for item in others)
        switcher = f'<nav aria-label="Other versions">Other versions: {links}</nav>'
    return f"""<div class="paper-version">
      <p>{version_badge(entry, "#changelog")}
        <a href="{pdf_url}">PDF ({human_size(pdf_size)})</a>
        {permanent}
        <a href="#changelog">Version history</a></p>{switcher}{notice}
    </div>"""


def paper_page(
    paper: Paper, entry: Entry, title: str, summary: str, snapshot: Snapshot, pinned: bool
) -> str:
    """Return the page of a paper: its latest address, or the permanent one of a version."""
    address = entry.html.removesuffix(".html") if pinned else f"/html/{paper.slug}"
    pdf_url = entry.pdf if pinned else f"/pdfs/{paper.slug}.pdf"
    figures_url = f"{entry.html.rsplit('/', 1)[0]}/figures/" if pinned else "/figures/"

    def link_figure(match: re.Match[str]) -> str:
        url = figures_url + match["name"]
        caption = re.match(r"\s*<figcaption[^>]*>(Figure\W\d+)", html[match.end() :])
        label = caption[1] if caption else "figure"
        return (
            f'<img src="{url}{match["after"]}'
            f'<a class="figure-link" href="{url}" aria-label="Open {label} full size">Open full size</a>'
        )

    html = snapshot.article
    html = re.sub(r'<img src="figures/(?P<name>[^"]+)(?P<after>"[^>]*>)', link_figure, html)
    html = html.replace("<table", '<div class="scroll"><table').replace("</table>", "</table></div>")

    title_html = escape(title, quote=False)
    reader_nav = (
        '<nav class="reader-nav" aria-label="Paper navigation"><div>'
        f'<a href="/#{paper.tier}">&larr; All papers</a>'
        f'<p><span class="running-title">{title_html}</span>'
        f'<span class="running-number">Paper {paper.number:02d}</span></p>'
        f'<a href="#changelog" aria-label="{entry.version}, version history">{entry.version}</a>'
        f'<a href="{pdf_url}">PDF</a>'
        "</div></nav>"
    )
    head = (
        social_meta(title, summary, address, "article")
        + HEAD_HTML
        + '  <script defer src="/assets/reader.js"></script>\n'
    )
    version_html = version_line(paper, entry, pdf_url, len(snapshot.pdf), pinned)
    parts = [
        ("</head>", f"\n{head}</head>"),
        ("<body>", f'<body>\n  {HEADER_HTML}\n  {reader_nav}\n  <main class="reader">'),
        ("</body>", f"{paper_changelog(paper)}\n  </main>\n  {footer_html()}\n</body>"),
    ]
    if pinned:
        parts.append(("</title>", f" ({entry.version})</title>"))
    # The first header in Typst's output is the title block of shared/typst/paper.typ.
    html = html.replace("</header>", f"{version_html}</header>", 1)
    for marker, replacement in parts:
        if html.count(marker) != 1:
            raise RuntimeError(f"{paper.slug}: expected one {marker} in Typst's HTML")
        html = html.replace(marker, replacement)
    return html


def page(title: str, meta: str, main: str, header: str = HEADER_HTML) -> str:
    """Return a page of the site around its main element."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
{meta}{HEAD_HTML}</head>
<body>
  {header}

  {main}

  {footer_html()}
</body>
</html>
"""


def paper_card(paper: Paper, title: str, summary: str, pdf_size: int) -> str:
    url = f"/html/{paper.slug}.html"
    status = f'\n          <p class="paper-status">{escape(paper.status_badge)}</p>' if paper.status_badge else ""
    return f"""
      <article class="paper">
        <div class="paper-label">
          <p class="paper-number">Paper {paper.number:02d}</p>
          <p>{version_badge(paper.current, f"{url}#changelog")}</p>{status}
        </div>
        <div>
          <h2><a href="{url}">{escape(title, quote=False)}</a></h2>
          <p class="summary">{link_papers(summary)}</p>
        </div>
        <p class="paper-links"><a href="{url}">Read HTML</a> <a href="/pdfs/{paper.slug}.pdf">PDF ({human_size(pdf_size)})</a></p>
      </article>"""


def index_page(cards: list[tuple[str, str]]) -> str:
    """Return the index with one tab for each tier. Each card comes with its tier."""
    tab_buttons: list[str] = []
    tab_panels: list[str] = []
    for idx, (tab_id, label, desc) in enumerate(TABS):
        tab_cards = [card for tier, card in cards if tier == tab_id]
        selected = "true" if idx == 0 else "false"
        hidden = "" if idx == 0 else " hidden"
        tab_buttons.append(
            f'<button type="button" role="tab" id="tab-{tab_id}" '
            f'aria-controls="panel-{tab_id}" aria-selected="{selected}" data-tab="{tab_id}">'
            f"{label} <span>{len(tab_cards)}</span></button>"
        )
        desc_html = f'<p class="tier-desc">{desc}</p>' if desc else ""
        tab_panels.append(
            f'<section role="tabpanel" id="panel-{tab_id}" '
            f'aria-labelledby="tab-{tab_id}"{hidden}>'
            f"{desc_html}"
            f'{"".join(tab_cards)}'
            f"</section>"
        )
    title = "Numenomics Research Papers"
    description = "Working papers and technical notes on sampling, estimation, and verification, in HTML and PDF."
    meta = social_meta(title, description, "/", "website") + (
        '  <script defer src="/assets/tabs.js"></script>\n'
        '  <noscript><style>.tabs { display: none; } [role="tabpanel"][hidden] { display: block; }</style></noscript>\n'
    )
    main = f"""<main class="index">
    <h1>Research Papers</h1>
    <div class="tabs" role="tablist" aria-label="Papers by status">
      {"".join(tab_buttons)}
    </div>
    {"".join(tab_panels)}
  </main>"""
    return page(title, meta, main)


def changelog_page(papers: list[Paper], titles: dict[str, str]) -> str:
    """Return the changelog of all papers, newest first and grouped by day."""
    days: dict[str, list[tuple[Paper, Entry]]] = {}
    for paper in papers:
        for entry in paper.entries:
            days.setdefault(entry.date, []).append((paper, entry))
    sections = []
    for day in sorted(days, reverse=True):
        items = []
        for paper, entry in sorted(days[day], key=lambda item: -item[0].number):
            name = "" if entry.kind == "status" else f" {entry.version}"
            mark = (
                f'<a class="entry-paper" href="/html/{paper.slug}.html#changelog">Paper {paper.number:02d}{name}</a>'
                f'<span class="entry-title">{escape(titles[paper.slug], quote=False)}</span>'
            )
            items.append(entry_html(paper, entry, "h3", mark))
        sections.append(
            f'<section><h2><time datetime="{day}">{day}</time></h2>'
            f'<ol class="entries">{"".join(items)}</ol></section>'
        )
    title = "Changelog of the Numenomics papers"
    description = "Every version of every Numenomics paper: what changed, when, and whether its claims changed."
    main = f"""<main class="index changelog-all">
    <h1>Changelog</h1>
    <p class="tier-desc">{description}</p>
    {"".join(sections)}
  </main>"""
    return page(title, social_meta(title, description, "/changelog", "website"), main)


def not_found_page() -> str:
    main = """<main class="missing">
    <img src="/assets/brand/logo-480.webp" width="480" height="480" alt="">
    <h1>Page not found</h1>
    <p>Go to the <a href="/">research papers</a> or the <a href="https://numenomics.com/">Numenomics home page</a>.</p>
  </main>"""
    meta = '  <meta name="robots" content="noindex">\n'
    return page("Page not found — Numenomics", meta, main, HEADER_HTML.replace(' aria-current="page"', ""))


# Commands


def listed_papers(papers: dict[str, Paper]) -> list[Paper]:
    """Return the papers in display order, or raise if PAPERS and the directories differ."""
    slugs = [slug for slug, *_ in PAPERS]
    if sorted(slugs) != sorted(papers):
        differing = ", ".join(sorted(set(slugs) ^ set(papers))) or "a repeated entry"
        raise VersionError([f"PAPERS in scripts/build_site.py and the paper directories differ: {differing}"])
    return [papers[slug] for slug in slugs]


def paper_files(paper: Paper, title: str, summary: str, snapshots: dict[str, Snapshot]) -> dict[str, bytes]:
    """Return every file that the site has for a paper, by URL path."""
    files: dict[str, bytes] = {}

    def add(entry: Entry, pdf_url: str, html_url: str, figures_url: str, pinned: bool) -> None:
        snapshot = snapshots[entry.version]
        files[pdf_url] = snapshot.pdf
        files[html_url] = paper_page(paper, entry, title, summary, snapshot, pinned).encode()
        files.update({figures_url + name: data for name, data in snapshot.figures.items()})

    for entry in paper.snapshots:
        add(entry, entry.pdf, entry.html, f"{entry.html.rsplit('/', 1)[0]}/figures/", pinned=True)
    add(paper.current, f"/pdfs/{paper.slug}.pdf", f"/html/{paper.slug}.html", "/figures/", pinned=False)
    return files


def render_papers(root: Path) -> list[tuple[Paper, str, str, dict[str, bytes]]]:
    """Check the version data and return each paper with its title, summary and files.

    Every snapshot is compiled or read again here, and its hashes are checked.
    """
    papers = listed_papers(versions.check(root))
    details = {slug: (title, summary) for slug, title, _venues, summary in PAPERS}

    def render(paper: Paper) -> tuple[Paper, str, str, dict[str, bytes]]:
        snapshots = {entry.version: load_snapshot(root, paper, entry) for entry in paper.snapshots}
        return paper, *details[paper.slug], paper_files(paper, *details[paper.slug], snapshots)

    return for_each_paper(papers, render)


def build(root: Path, rendered: list[tuple[Paper, str, str, dict[str, bytes]]]) -> None:
    """Build site/ from scratch, so that nothing from an earlier build remains."""
    site = root / "site"
    shutil.rmtree(site, ignore_errors=True)
    site.mkdir()
    copy_assets(root, site)
    cards = []
    for paper, title, summary, files in rendered:
        for url, data in files.items():
            file = site / url.lstrip("/")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        shutil.copy2(versions.manifest_path(root, paper.slug), site / "versions" / paper.slug / "versions.json")
        cards.append((paper.tier, paper_card(paper, title, summary, len(files[paper.current.pdf]))))
    papers = [paper for paper, *_ in rendered]
    titles = {paper.slug: title for paper, title, *_ in rendered}
    (site / "index.html").write_text(index_page(cards), encoding="utf-8")
    (site / "changelog.html").write_text(changelog_page(papers, titles), encoding="utf-8")
    (site / "404.html").write_text(not_found_page(), encoding="utf-8")
    snapshots = sum(len(paper.snapshots) for paper in papers)
    print(f"Built {len(papers)} papers and {snapshots} archived versions across {len(TABS)} tabs.")


def check(root: Path, rendered: list[tuple[Paper, str, str, dict[str, bytes]]]) -> None:
    """Check the built site, or raise with every problem found."""
    site = root / "site"
    problems = public_safety.audit(site)
    built = re.compile(rb"Built <time[^>]*>[^<]*</time>")  # The date of an earlier build may differ.
    for _, _, _, files in rendered:
        for url, data in files.items():
            file = site / url.lstrip("/")
            if not file.is_file():
                problems.append(f"site{url} is missing")
            elif file.read_bytes() != data and built.sub(b"", file.read_bytes()) != built.sub(b"", data):
                problems.append(f"site{url} differs from the sealed version; build the site again")
    if problems:
        raise VersionError(problems)
    print(f"Checked {len(rendered)} papers: versions, hashes, pages, links and public text are in order.")


def seal(root: Path) -> None:
    """Record the hashes of every current version that is new or changed but not published."""
    papers = listed_papers(versions.load(root, sealed=False))
    pending = [p for p in papers if not versions.snapshot_dir(root, p.slug, p.current.version).is_dir()]
    sealed = for_each_paper(pending, lambda paper: compile_paper(root, paper.slug, paper.current).hashes)
    for paper, hashes in zip(pending, sealed):
        if versions.seal(root, paper, hashes):
            print(f"Sealed {paper.slug} {paper.current.version}")


def archive(root: Path, slug: str) -> None:
    """Commit-ready copy of a paper's published version, compiled from origin/main.

    The working copy of the manuscript may already hold the next version.
    """
    source = subprocess.run(
        ["git", "archive", versions.PUBLISHED_REF, slug, "shared"], cwd=root, capture_output=True
    )
    if source.returncode:
        raise VersionError([source.stderr.decode().strip()])
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(source.stdout)) as tar:
            tar.extractall(tmp, filter="data")
        published = versions.load(Path(tmp))[slug]
        folder = versions.snapshot_dir(root, slug, published.current.version)
        if folder.exists():
            raise VersionError([f"{folder} already exists"])
        load_snapshot(Path(tmp), published, published.current).write(folder)
    print(f"Archived {slug} {published.current.version} in {folder.relative_to(root)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and check papers.numenomics.com.")
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--check", action="store_true", help="check the version data and the built site")
    command.add_argument("--seal", action="store_true", help="record the hashes of unpublished versions")
    command.add_argument("--archive", metavar="SLUG", help="copy a paper's published version into the repository")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    try:
        if args.seal:
            seal(root)
        elif args.archive:
            archive(root, args.archive)
        else:
            rendered = render_papers(root)
            if not args.check:
                build(root, rendered)
            check(root, rendered)
    except (VersionError, RuntimeError) as error:
        print(f"Failed:\n{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
