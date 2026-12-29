"""Keep internal references out of the public site, and keep its own links whole."""

from __future__ import annotations

import re
import zlib
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE_URL = "https://papers.numenomics.com"

INTERNAL = re.compile(
    r"github\.com/Numenomics/papers"
    + r"|Numenomics/" + r"planning"
    + r"|apin-private-" + r"holdouts"
    + r"|fi" + r"le://"
    + r"|/ho" + r"me/\w+"
    + r"|\.t" + r"3/"
    + r"|posterior-" + r"lab"
    + r"|\bt" + r"3-[0-9a-f]{8}"
    + r"|\bPR\s*#\s*\d*"
    + r"|\bpapers\s*#\s*\d+"
    + r"|\bround[-‐‑ ]\d+\b"
    + r"|adversarial\s+review\s+findings",
    re.IGNORECASE,
)
TEXT_SUFFIXES = {".html", ".json", ".svg", ".js", ".css", ".txt", ".xml", ""}


def internal_text(text: str) -> list[str]:
    """Return the internal references in a text, also when markup or escapes hide them."""
    plain = unquote(unescape(text))
    without_tags = re.sub(r"<[^>]*>", "", plain)
    return sorted({hit for view in (text, plain, without_tags) for hit in INTERNAL.findall(view)})


def pdf_links(data: bytes) -> str:
    """Return the link targets in a PDF, one per line."""
    chunks = [data]
    for stream in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            chunks.append(zlib.decompress(stream[1]))
        except zlib.error:
            pass  # Images and fonts may use other filters.
    links = [link for chunk in chunks for link in re.findall(rb"/URI\s*\((.*?)\)", chunk, re.S)]
    return b"\n".join(links).decode("latin-1")


def _target(site: Path, path: str) -> Path | None:
    """Return the file that serves a URL path, following Cloudflare's HTML rules."""
    base = site / unquote(path).lstrip("/")
    candidates = (base, base.with_name(base.name + ".html"), base / "index.html")
    return next((file for file in candidates if file.is_file()), None)


def audit(site: Path) -> list[str]:
    """Return every internal reference and every broken internal link in a built site."""
    problems: list[str] = []
    pages: dict[Path, tuple[set[str], list[str]]] = {}
    for file in sorted(path for path in site.rglob("*") if path.is_file()):
        name = file.relative_to(site)
        if file.suffix == ".pdf":
            hits = internal_text(pdf_links(file.read_bytes()))
        elif file.suffix in TEXT_SUFFIXES:
            text = file.read_text(encoding="utf-8")
            hits = internal_text(text)
            if file.suffix == ".html":
                # assets/tabs.js opens the index tab that a fragment names.
                ids = {unescape(value) for value in re.findall(r'\s(?:id|data-tab)="([^"]*)"', text)}
                links = [unescape(link) for link in re.findall(r'\s(?:href|src)="([^"]*)"', text)]
                pages[file] = ids, links
        else:
            continue
        problems += [f"{name} contains internal text {hit!r}" for hit in hits]

    if not pages:
        problems.append(f"{site} has no HTML pages; build the site first")
    for page, (_, links) in pages.items():
        name = page.relative_to(site)
        for link in sorted(set(links)):
            url = urlsplit(urljoin(f"{SITE_URL}/{name}", link))
            if f"{url.scheme}://{url.netloc}" != SITE_URL:
                continue
            target = _target(site, url.path)
            if target is None:
                problems.append(f"{name} links to missing {link}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target][0]:
                problems.append(f"{name} links to missing anchor {link}")
    return problems
