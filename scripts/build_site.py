#!/usr/bin/env python3
"""Compile all Typst manuscripts to PDF + HTML5 and generate site/index.html."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PAPERS = [
    # Theory and Certification
    (
        16,
        "Theory & Certification",
        "16-sota-posterior-engine",
        "A Two-Phase Posterior Engine with Split-Reference Evaluation",
        "Working Preprint",
    ),
    (
        15,
        "Theory & Certification",
        "15-cascade",
        "Cascade for Budgeted Posterior Inference",
        "Working Draft",
    ),
    (
        5,
        "Theory & Certification",
        "05-crown-os-star",
        "CROWN-Accelerated Piecewise-Tilted OS* Exact Sampling",
        "NeurIPS / ICML / JMLR",
    ),
    (
        9,
        "Theory & Certification",
        "09-stein-sos-moments",
        "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies",
        "NeurIPS / ICML / JMLR",
    ),
    (
        12,
        "Theory & Certification",
        "12-aegis-amortized-exact",
        "Cycle-Regularized Pairwise Log-Bayes-Factor Graphs and Hodge Holonomy Auditing for Amortized Bayesian Model Comparison",
        "NeurIPS / ICML / JMLR",
    ),
    (
        14,
        "Theory & Certification",
        "14-psis-hurwitz-concentration",
        "Finite-Sample Concentration, Hurwitz-Zeta Bias Laws, and Regime-Gated Debiasing of Pareto-Smoothed Importance Sampling",
        "Annals of Statistics / JMLR / Bayesian Analysis",
    ),
    # Methods and Applications
    (
        1,
        "Methods & Applications",
        "01-jet-sheaf-atlas",
        "Jet-IS: Log-Radius Fourth-Order Taylor-Mode Importance Sampling",
        "Statistics & Computing / JCGS / SIAM SISC",
    ),
    (
        2,
        "Methods & Applications",
        "02-spatial-jit-km",
        "Mixed-Precision Canonical Shears and Anchored Matrix-Free Krylov-Magnus HMC",
        "SIAM SISC / Statistics & Computing",
    ),
    (
        6,
        "Methods & Applications",
        "06-fep-model-graph",
        "FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference",
        "Bayesian Analysis / JCGS",
    ),
    (
        7,
        "Methods & Applications",
        "07-compiler-reparam-hmc",
        "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
        "Statistics & Computing / Workshop",
    ),
    (
        8,
        "Methods & Applications",
        "08-polished-blackbox-inla",
        "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
        "Bayesian Analysis / JCGS",
    ),
    (
        10,
        "Methods & Applications",
        "10-coalescence-unbiased-hmc",
        "Coalescence Engineering for Unbiased Parallel Hamiltonian Monte Carlo",
        "Statistics & Computing / BayesComp",
    ),
    (
        13,
        "Methods & Applications",
        "13-single-pass-genbayes",
        "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges",
        "Computational Statistics / Workshop",
    ),
    # Technical Notes and Blog Drafts
    (
        3,
        "Technical Note",
        "03-bayes-afl",
        "Fuzzing Bayesian Samplers with Invertible Pushforward ASTs",
        "Technical Note / Blog Draft",
    ),
    (
        4,
        "Technical Note",
        "04-levy-curl-transport",
        "Why Subordinated Lévy Steps and Curl Drifts Didn't Help SMC Bridges",
        "Negative-Result Note / Blog Draft",
    ),
    (
        11,
        "Technical Note",
        "11-speculative-parallel-hmc",
        "Speculative Parallel-in-Time HMC on a T4 GPU",
        "Systems Engineering Note / Blog Draft",
    ),
]

NUM_BAR_HTML = """<nav class="num-bar" aria-label="Numenomics sites">
  <div class="num-bar-inner">
    <a href="https://numenomics.com">Numenomics</a>
    <a href="https://apin.numenomics.com">apin</a>
    <a href="https://atlas.numenomics.com">Atlas</a>
    <a href="https://eval.numenomics.com">Eval</a>
    <a href="https://papers.numenomics.com" aria-current="page">Papers</a>
    <a class="num-bar-gh" href="https://github.com/Numenomics">GitHub</a>
  </div>
</nav>"""

NUM_BAR_CSS = """
  .num-bar { background: var(--card, var(--surface)); border-bottom: 1px solid var(--border); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 0.82rem; line-height: 1.25; }
  .num-bar-inner { max-width: 880px; margin: 0 auto; padding: 0.45rem 1.25rem; min-height: 34px; display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem 1.15rem; }
  .num-bar a { color: var(--muted); text-decoration: none; font-weight: 500; white-space: nowrap; }
  .num-bar a:hover { color: var(--fg); text-decoration: underline; text-underline-offset: 0.24em; }
  .num-bar a[aria-current="page"] { color: var(--fg); font-weight: 700; text-decoration: underline; text-decoration-color: var(--fg); text-decoration-thickness: 1.5px; text-underline-offset: 0.24em; }
  .num-bar .num-bar-gh { margin-left: auto; }
  @media (max-width: 480px) { .num-bar .num-bar-gh { margin-left: 0; } }
"""

READER_CSS = """
<style id="numenomics-reader">
  :root { color-scheme: light dark; --bg: #fcfcfd; --fg: #1b222c; --muted: #5a6577; --border: #e1e6ef; --accent: #1f3a5f; --surface: #f4f6fa; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #0f141c; --fg: #e5ebf3; --muted: #9aa7bc; --border: #273245; --accent: #82b1ec; --surface: #161d29; }
  }
  * { box-sizing: border-box; }
  html { scroll-padding-top: 5.5rem; }
  body { font-family: "New Computer Modern", "Libertinus Serif", Georgia, Cambria, "Times New Roman", serif; background: var(--bg); color: var(--fg); max-width: 820px; margin: 0 auto; padding: 5.75rem 1.4rem 4rem; line-height: 1.65; font-size: 17px; }
  .num-chrome { position: fixed; top: 0; left: 0; right: 0; z-index: 100; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  .num-bar { background: var(--bg); border-bottom: 1px solid var(--border); font-size: 0.8rem; line-height: 1.2; overflow-x: auto; scrollbar-width: none; }
  .num-bar::-webkit-scrollbar { display: none; }
  .num-bar-inner { max-width: 820px; margin: 0 auto; padding: 0 1.4rem; height: 32px; display: flex; align-items: center; gap: 1.05rem; white-space: nowrap; }
  .num-bar a { color: var(--muted); text-decoration: none; font-weight: 500; }
  .num-bar a:hover { color: var(--fg); text-decoration: underline; text-underline-offset: 0.22em; }
  .num-bar a[aria-current="page"] { color: var(--fg); font-weight: 700; text-decoration: underline; text-decoration-color: var(--fg); text-decoration-thickness: 1.5px; text-underline-offset: 0.22em; }
  .num-bar .num-bar-gh { margin-left: auto; }
  .num-nav { background: var(--surface); border-bottom: 1px solid var(--border); font-size: 0.86rem; }
  .num-nav-inner { max-width: 820px; margin: 0 auto; padding: 0.5rem 1.4rem; display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
  .num-nav a { color: var(--accent); text-decoration: none; font-weight: 600; white-space: nowrap; }
  .num-nav .nav-title { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  h1, h2, h3, h4 { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.3; margin-top: 1.8em; margin-bottom: 0.6em; }
  h1 { font-size: 1.8rem; }
  h2 { font-size: 1.35rem; border-bottom: 1px solid var(--border); padding-bottom: 0.25rem; }
  p { text-align: justify; hyphens: auto; }
  figure { margin: 1.6rem 0; text-align: center; }
  figure img, svg { max-width: 100%; height: auto; background: #fff; border-radius: 6px; padding: 4px; }
  figcaption { font-size: 0.9rem; color: var(--muted); margin-top: 0.5rem; text-align: left; }
  table { width: 100%; border-collapse: collapse; margin: 1.4rem 0; font-size: 0.88rem; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; display: block; overflow-x: auto; }
  th, td { padding: 0.45rem 0.65rem; border-bottom: 1px solid var(--border); }
  thead th { border-top: 2px solid var(--fg); border-bottom: 1.5px solid var(--fg); font-weight: 600; }
  tbody tr:last-child td { border-bottom: 2px solid var(--fg); }
  pre, code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.88em; }
  a { color: var(--accent); }
  math[display="block"] { overflow-x: auto; padding: 0.35rem 0; }
  .paper-header { border-top: 2px solid var(--fg); border-bottom: 1px solid var(--border); padding: 1.1rem 0 1rem; margin-bottom: 1.4rem; text-align: center; }
  .paper-venue { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin: 0 0 0.55rem; text-align: center; }
  .paper-title { margin: 0 0 0.35rem; font-size: 1.85rem; line-height: 1.25; }
  .paper-subtitle { font-style: italic; color: var(--muted); margin: 0 0 0.65rem; text-align: center; }
  .paper-authors { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 0.92rem; font-weight: 600; margin: 0; text-align: center; }
  .paper-abstract { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; padding: 0.9rem 1.2rem; margin: 0 0 1.8rem; font-size: 0.95rem; }
  .paper-abstract h2 { font-size: 0.95rem; border-bottom: none; margin: 0 0 0.45rem; padding: 0; text-align: center; }
  .paper-keywords { font-size: 0.88rem; margin: 0.6rem 0 0; }
</style>
"""


def human_size(path: Path) -> str:
    size = float(path.stat().st_size)
    for unit in ("B", "K", "M"):
        if size < 1024 or unit == "M":
            return f"{size:.0f}{unit}" if unit != "M" else f"{size:.1f}M"
        size /= 1024
    return f"{size:.0f}B"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    site = root / "site"
    pdfs_dir = site / "pdfs"
    html_dir = site / "html"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    cards: list[str] = []
    for num, tier, slug, title, venues in PAPERS:
        src = root / slug / "manuscript" / "main.typ"
        if not src.exists():
            continue

        pdf_out = pdfs_dir / f"{slug}.pdf"
        html_raw = html_dir / f"{slug}.raw.html"
        html_out = html_dir / f"{slug}.html"

        pdf_out.unlink(missing_ok=True)
        html_raw.unlink(missing_ok=True)
        html_out.unlink(missing_ok=True)

        print(f"Compiling {slug} (PDF + HTML5)...")
        try:
            subprocess.run(
                ["typst", "compile", "--root", str(root), str(src), str(pdf_out)],
                check=True,
            )
            res = subprocess.run(
                ["typst", "compile", "--features", "html", "--format", "html", "--root", str(root), str(src), str(html_raw)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0 or not html_raw.exists():
                if res.stderr:
                    print(res.stderr, file=sys.stderr)
                raise subprocess.CalledProcessError(res.returncode or 1, res.args, res.stdout, res.stderr)
        except Exception:
            pdf_out.unlink(missing_ok=True)
            html_raw.unlink(missing_ok=True)
            html_out.unlink(missing_ok=True)
            raise

        html = html_raw.read_text(encoding="utf-8")
        nav = (
            f'<div class="num-chrome">'
            f"{NUM_BAR_HTML}"
            f'<nav class="num-nav" aria-label="Paper navigation">'
            f'<div class="num-nav-inner">'
            f'<a href="../">&larr; All Papers</a>'
            f'<span class="nav-title">{title}</span>'
            f'<a href="../pdfs/{slug}.pdf">PDF</a>'
            f"</div></nav></div>"
        )
        html = html.replace("</head>", READER_CSS + "</head>", 1)
        html = html.replace("<body>", "<body>" + nav, 1)
        html_out.write_text(html, encoding="utf-8")
        html_raw.unlink(missing_ok=True)

        size_str = human_size(pdf_out)
        cards.append(
            f'<article class="card">'
            f'<div class="meta"><span class="badge">Paper {num:02d} &middot; {tier}</span><span class="venue">{venues}</span></div>'
            f"<h2>{title}</h2>"
            f'<div class="actions"><a class="btn primary" href="html/{slug}.html">Read HTML</a><a class="btn" href="pdfs/{slug}.pdf">PDF ({size_str})</a></div>'
            f"</article>"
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
    :root {{ color-scheme: light dark; --bg: #f8f9fb; --fg: #18202c; --card: #ffffff; --border: #dfe4ec; --accent: #1f3a5f; --muted: #5a6577; }}
    @media (prefers-color-scheme: dark) {{
      :root {{ --bg: #0f141c; --fg: #e7ecf3; --card: #161d29; --border: #283347; --accent: #7aa7e0; --muted: #98a4b8; }}
    }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 0; line-height: 1.5; }}
{NUM_BAR_CSS}
    main {{ max-width: 880px; margin: 0 auto; padding: 2.25rem 1.25rem 3rem; }}
    header {{ margin-bottom: 2rem; border-bottom: 1px solid var(--border); padding-bottom: 1rem; }}
    h1 {{ margin: 0 0 0.35rem; font-size: 1.75rem; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin: 0; }}
    .grid {{ display: grid; gap: 1rem; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.15rem 1.3rem; }}
    .meta {{ display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; flex-wrap: wrap; margin-bottom: 0.45rem; font-size: 0.82rem; }}
    .badge {{ background: rgba(31, 58, 95, 0.12); color: var(--accent); font-weight: 600; padding: 0.15rem 0.55rem; border-radius: 999px; }}
    .venue {{ color: var(--muted); }}
    h2 {{ font-size: 1.08rem; margin: 0 0 0.85rem; }}
    .actions {{ display: flex; gap: 0.6rem; }}
    .btn {{ text-decoration: none; font-size: 0.88rem; padding: 0.42rem 0.85rem; border-radius: 6px; border: 1px solid var(--border); color: var(--fg); font-weight: 500; }}
    .btn.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    @media (prefers-color-scheme: dark) {{ .btn.primary {{ color: #0f141c; }} }}
  </style>
</head>
<body>
  {NUM_BAR_HTML}
  <main>
    <header>
      <h1>Numenomics Research Papers</h1>
      <p class="sub">Compiled automatically from Typst sources &middot; Commit <code>{short_sha}</code> &middot; {build_time}</p>
    </header>
    <section class="grid">
      {"".join(cards)}
    </section>
  </main>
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
    :root {{ color-scheme: light dark; --bg: #f8f9fb; --fg: #18202c; --card: #ffffff; --border: #dfe4ec; --accent: #1f3a5f; --muted: #5a6577; }}
    @media (prefers-color-scheme: dark) {{ :root {{ --bg: #0f141c; --fg: #e7ecf3; --card: #161d29; --border: #283347; --accent: #7aa7e0; --muted: #98a4b8; }} }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 0; line-height: 1.5; }}
{NUM_BAR_CSS}
    main {{ max-width: 640px; margin: 3.5rem auto; padding: 0 1.25rem; }}
    main a {{ color: var(--accent); font-weight: 600; text-decoration: none; }}
  </style>
</head>
<body>
  {NUM_BAR_HTML}
  <main>
    <h1>404 · Manuscript not found</h1>
    <p style="color: var(--muted)">The requested path does not match a published manuscript.</p>
    <p><a href="/">&larr; Return to Numenomics Research Papers</a></p>
  </main>
</body>
</html>
"""
    (site / "404.html").write_text(not_found_html, encoding="utf-8")
    print(f"Built site with {len(cards)} papers.")


if __name__ == "__main__":
    main()
