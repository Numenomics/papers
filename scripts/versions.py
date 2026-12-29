"""Paper versions: one `<slug>/versions.json` per paper, checked against HISTORY.md and git.

versions.json is the only source of public version data. The site never renders HISTORY.md,
which holds internal provenance. `load` and `check` fail closed: they raise VersionError with
every problem they find.

A version is published once its versions.json reaches origin/main. From then on its hashes may
not change, and its paper may not disappear. The current version is compiled from source and
must reproduce its hashes. An older version is served from the copy committed in
`<slug>/versions/<version>/`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import public_safety

PUBLISHED_REF = "origin/main"

# The hash of the PDF, and one hash for the HTML article and its figures.
HASHES = ("pdf_sha256", "article_sha256")

KINDS = {
    "release": "Initial release",
    "minor": "Statement-preserving fix",
    "major": "Claim-changing revision",
    "status": "Status update",
}
TIERS = ("manuscripts", "in-progress", "notes", "archive")


class VersionError(Exception):
    """One or more problems with the version data."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(f"- {problem}" for problem in problems))


@dataclass(frozen=True)
class Entry:
    """One line of a paper's changelog. Only entries with a snapshot have artifacts."""

    version: str
    date: str
    kind: str
    title: str
    summary: str
    notes: tuple[str, ...]
    pdf: str | None
    html: str | None
    pdf_sha256: str | None
    article_sha256: str | None

    @property
    def label(self) -> str:
        return KINDS[self.kind]

    @property
    def archived(self) -> bool:
        return self.pdf is not None

    @property
    def hashes(self) -> dict[str, str | None]:
        return {name: getattr(self, name) for name in HASHES}

    @property
    def timestamp(self) -> int:
        """Noon UTC on the version's date, so that the PDF does not depend on when it is built."""
        day = date.fromisoformat(self.date)
        return int(datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp())


@dataclass(frozen=True)
class Paper:
    number: int
    slug: str
    tier: str
    status_badge: str
    current: Entry
    entries: tuple[Entry, ...]  # newest first

    @property
    def snapshots(self) -> list[Entry]:
        return [entry for entry in self.entries if entry.archived]


def manifest_path(root: Path, slug: str) -> Path:
    return root / slug / "versions.json"


def snapshot_dir(root: Path, slug: str, version: str) -> Path:
    return root / slug / "versions" / version


def artifact_urls(slug: str, version: str) -> dict[str, str]:
    base = f"/versions/{slug}/{version}/{slug}-{version}"
    return {"pdf": f"{base}.pdf", "html": f"{base}.html"}


def _number(version: str) -> int:
    return int(version[1:])


def _schema_problems(data: object, slug: str, sealed: bool) -> list[str]:
    """Return every way in which parsed versions.json data departs from the schema."""
    problems: list[str] = []

    def fields(value: object, where: str, expected: dict[str, type]) -> bool:
        if not isinstance(value, dict):
            problems.append(f"{where} must be an object")
            return False
        if set(value) != set(expected):
            problems.append(f"{where} must have exactly the fields {', '.join(expected)}")
            return False
        wrong = [name for name, kind in expected.items() if type(value[name]) is not kind]
        problems.extend(f"{where}: {name} must be {expected[name].__name__}" for name in wrong)
        return not wrong

    top = {"paper": int, "slug": str, "current": str, "tier": str, "status_badge": str, "versions": list}
    if not fields(data, "manifest", top):
        return problems
    if data["slug"] != slug or slug[:2] != f"{data['paper']:02d}":
        problems.append("slug and paper must match the directory name")
    if data["tier"] not in TIERS:
        problems.append(f"tier must be one of {', '.join(TIERS)}")
    if data["tier"] == "archive" and not data["status_badge"]:
        problems.append("an archived paper needs a status_badge")

    text = {"version": str, "date": str, "kind": str, "title": str, "summary": str, "notes": list}
    numbered: list[dict] = []
    dates: list[str] = []
    for item in data["versions"]:
        where = f"version {item.get('version')}" if isinstance(item, dict) else "version"
        artifacts = item.get("artifacts") if isinstance(item, dict) else None
        if not fields(item, where, text | {"artifacts": type(artifacts)}):
            continue
        if not re.fullmatch(r"v[1-9]\d*", item["version"]):
            problems.append(f"{where}: version must look like v1")
            continue
        try:
            canonical = date.fromisoformat(item["date"]).isoformat() == item["date"]
        except ValueError:
            canonical = False
        if not canonical:
            problems.append(f"{where}: date must be a valid YYYY-MM-DD date")
        if item["kind"] not in KINDS:
            problems.append(f"{where}: kind must be one of {', '.join(KINDS)}")
        if not item["title"].strip() or not item["summary"].strip():
            problems.append(f"{where}: title and summary must not be empty")
        if not all(isinstance(note, str) and note.strip() for note in item["notes"]):
            problems.append(f"{where}: notes must be non-empty strings")
        dates.append(item["date"])
        if item["kind"] != "status":
            numbered.append(item)
        if artifacts is None:
            continue
        if item["kind"] == "status":
            problems.append(f"{where}: a status entry has no artifacts of its own")
        if not fields(artifacts, f"{where} artifacts", dict.fromkeys(("pdf", "html", *HASHES), str)):
            continue
        if {key: artifacts[key] for key in ("pdf", "html")} != artifact_urls(slug, item["version"]):
            problems.append(f"{where}: artifacts must use the paths {artifact_urls(slug, item['version'])}")
        for name in HASHES:
            if sealed and not re.fullmatch(r"[0-9a-f]{64}", artifacts[name]):
                problems.append(f"{where}: {name} is missing; run scripts/build_site.py --seal")

    if dates != sorted(dates, reverse=True):
        problems.append("versions must be listed newest first")
    names = [item["version"] for item in numbered]
    if not names or names != [f"v{n}" for n in range(len(names), 0, -1)]:
        problems.append("versions must count down to v1 without gaps or repeats")
    else:
        if data["current"] != names[0]:
            problems.append(f"current must be the newest version, {names[0]}")
        if numbered[0]["artifacts"] is None:
            problems.append(f"the current version {names[0]} needs artifacts")
        for item in numbered:
            if (item["kind"] == "release") != (item["version"] == "v1"):
                problems.append(f"{item['version']}: v1, and only v1, is a release")
        if any(item["version"] not in names for item in data["versions"]):
            problems.append("a status entry must name an existing version")
    return problems


def _parse(data: dict) -> Paper:
    entries = tuple(
        Entry(
            **{key: item[key] for key in ("version", "date", "kind", "title", "summary")},
            notes=tuple(item["notes"]),
            **(item["artifacts"] or dict.fromkeys(("pdf", "html", *HASHES))),
        )
        for item in data["versions"]
    )
    current = next(e for e in entries if e.version == data["current"] and e.kind != "status")
    return Paper(data["paper"], data["slug"], data["tier"], data["status_badge"], current, entries)


def load(root: Path, sealed: bool = True) -> dict[str, Paper]:
    """Read and validate the manifest of every paper directory.

    With sealed=False, a version may still lack its hashes.
    """
    papers: dict[str, Paper] = {}
    problems: list[str] = []
    for source in sorted(root.glob("[0-9][0-9]-*/manuscript/main.typ")):
        slug = source.parts[-3]
        path = manifest_path(root, slug)
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, ValueError) as error:
            problems.append(f"{slug}/versions.json: {error}")
            continue
        found = _schema_problems(data, slug, sealed)
        found += [f"contains internal text {hit!r}" for hit in public_safety.internal_text(text)]
        problems += [f"{slug}/versions.json: {problem}" for problem in found]
        if not found:
            papers[slug] = _parse(data)
    if problems:
        raise VersionError(problems)
    return papers


def history_problems(root: Path, papers: dict[str, Paper]) -> list[str]:
    """Compare every changelog entry with the "Published Versions" table in HISTORY.md."""
    text = (root / "HISTORY.md").read_text(encoding="utf-8")
    section = re.search(r"^## Published Versions$(.*?)^## ", text, re.M | re.S)
    if not section:
        return ['HISTORY.md has no "## Published Versions" section']
    row = re.compile(r"^\| (\d\d) \| (v\d+) \| (\d{4}-\d\d-\d\d) \| (\w+) \| [^|]*\S[^|]* \|$", re.M)
    recorded = sorted(row.findall(section[1]))
    declared = sorted(
        (f"{paper.number:02d}", entry.version, entry.date, entry.kind)
        for paper in papers.values()
        for entry in paper.entries
    )
    problems = []
    for item in sorted(set(recorded) | set(declared)):
        if recorded.count(item) != declared.count(item):
            place = "HISTORY.md" if recorded.count(item) < declared.count(item) else "versions.json"
            problems.append(f"Paper {item[0]} {' '.join(item[1:])} is missing from {place}")
    return problems


def _git(root: Path, *args: str) -> str:
    run = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if run.returncode:
        raise VersionError([f"git {' '.join(args)} failed: {run.stderr.strip()}"])
    return run.stdout


def published(root: Path) -> dict[str, dict[str, dict[str, str]]]:
    """Return the first hashes that origin/main recorded, by paper and version.

    The first record wins, so a later commit cannot make a changed hash legitimate. Every paper
    that main has, or ever gave a versions.json, is a key, also when it has no version yet.
    """
    if _git(root, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise VersionError(["this clone is shallow, so published versions are unknown; fetch the full history"])
    papers: dict[str, dict[str, dict[str, str]]] = {}
    for path in _git(root, "ls-tree", "-r", "--name-only", PUBLISHED_REF).splitlines():
        if re.fullmatch(r"\d\d-[^/]+/manuscript/main\.typ", path):
            papers[path.split("/")[0]] = {}
    commit = ""
    log = _git(root, "log", "--first-parent", "--reverse", "--diff-filter=AM", "--no-renames", "--name-only",
               "--format=commit %H", PUBLISHED_REF, "--", ":(glob)*/versions.json")
    for line in log.splitlines():
        if line.startswith("commit "):
            commit = line.removeprefix("commit ")
        elif line:
            recorded = papers.setdefault(line.split("/")[0], {})
            for item in json.loads(_git(root, "show", f"{commit}:{line}"))["versions"]:
                if item["artifacts"]:
                    hashes = recorded.setdefault(item["version"], {})
                    for name in HASHES:
                        if item["artifacts"].get(name):  # Early manifests have only pdf_sha256.
                            hashes.setdefault(name, item["artifacts"][name])
    return papers


def published_problems(root: Path, papers: dict[str, Paper]) -> list[str]:
    """Report published papers, versions, hashes and snapshots that were changed or removed."""
    problems = []
    for slug, recorded in published(root).items():
        if slug not in papers:
            problems.append(f"{slug} is published and must stay. Restore it, and archive it with a status entry.")
            continue
        declared = {entry.version: entry.hashes for entry in papers[slug].snapshots}
        for version, hashes in recorded.items():
            for name, sha256 in hashes.items():
                found = declared.get(version, {}).get(name)
                if found != sha256:
                    problems.append(
                        f"{slug} {version} is published with {name} {sha256}, "
                        f"but versions.json now has {found}. Restore it and add a new version."
                    )
    changed = _git(root, "diff", "--name-only", "--no-renames", "--diff-filter=a",
                   "--merge-base", PUBLISHED_REF, "--", ":(glob)*/versions/v*/**")
    problems += [f"{path} is a published snapshot and must not change" for path in changed.splitlines()]
    return problems


def check(root: Path) -> dict[str, Paper]:
    """Validate all version data and return the papers, or raise with every problem found."""
    papers = load(root)
    problems = history_problems(root, papers) + published_problems(root, papers)
    if problems:
        raise VersionError(problems)
    return papers


def seal(root: Path, paper: Paper, hashes: dict[str, str]) -> bool:
    """Record the hashes of a paper's current version, unless that version is published."""
    if paper.current.hashes == hashes:
        return False
    if paper.current.version in published(root).get(paper.slug, {}):
        raise VersionError([
            f"{paper.slug} {paper.current.version} is published and its content would change. Add a new version."
        ])
    path = manifest_path(root, paper.slug)
    data = json.loads(path.read_text(encoding="utf-8"))
    for item in data["versions"]:
        if item["version"] == paper.current.version and item["artifacts"]:
            item["artifacts"].update(hashes)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True
