# Proof-First, Zero-Trust, Human-Steered: Transferable Practices from Agent-Assisted Scientific Software Research

This technical report distills recurring engineering, verification, evaluation, and multi-model orchestration practices observed while building the Numenomics ecosystem (`numenomics`, `pudding`, `apin`, `harlequin`, `papers`, and `bayesgrove`) across November–December 2026.

Rather than recording a chronological bug diary, the report isolates five transferable principles and a concrete operational playbook that apply to scientific software, compilers, statistical computing, and AI-assisted research loops.

## Files

- `manuscript/main.typ` — Typst technical report (compiles to PDF and HTML5 for `papers.numenomics.com`).
- `manuscript/references.bib` — Bibliography for the Typst report.
- `blog/tech_report.md` — Standalone Markdown edition for web publication.

## Build

From `24-numenomics-methodology-report/` using Typst with the repository root as `--root`:

```bash
typst compile --root .. manuscript/main.typ manuscript/main.pdf
typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html
```
