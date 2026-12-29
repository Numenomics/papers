#!/usr/bin/env python3
"""Fail-closed public-repository hygiene gate for Numenomics/papers.

Scans every tracked text file (and symlink target) listed by ``git ls-files -z``
for internal workstation paths, agent worktree/task identifiers, and private
repository references. Exits non-zero with ``file:line:pattern`` diagnostics on
any match.

All forbidden regex patterns are assembled via split strings so this script
never contains a literal forbidden token and can scan 100% of tracked files
with zero path exclusions.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BINARY_SNIFF_BYTES = 8192


@dataclass(frozen=True)
class Rule:
    name: str
    regex: re.Pattern[str]
    description: str


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    match: str

    def format(self) -> str:
        return f"{self.path}:{self.line}:{self.rule}: {self.match}"


def _build_rules() -> tuple[Rule, ...]:
    """Build compiled hygiene rules without embedding literal forbidden tokens."""
    return (
        Rule(
            name="file-uri",
            regex=re.compile(r"fi" + r"le://", re.IGNORECASE),
            description="Local file URI scheme",
        ),
        Rule(
            name="local-home-path",
            regex=re.compile(r"(?:/ho" + r"me/|/Us" + r"ers/)[A-Za-z0-9._-]+"),
            description="Local Unix/macOS user home directory path",
        ),
        Rule(
            name="windows-user-path",
            regex=re.compile(r"[A-Za-z]:\\Us" + r"ers\\", re.IGNORECASE),
            description="Local Windows user directory path",
        ),
        Rule(
            name="tilde-documents-path",
            regex=re.compile(r"~/Doc" + r"uments/", re.IGNORECASE),
            description="Local user Documents directory path",
        ),
        Rule(
            name="t3-worktrees",
            regex=re.compile(r"\.t" + r"3/worktrees"),
            description="Internal agent worktree path",
        ),
        Rule(
            name="t3-dir",
            regex=re.compile(r"\.t" + r"3/(?!worktrees)"),
            description="Internal agent hidden directory path",
        ),
        Rule(
            name="t3-task-id",
            regex=re.compile(r"\bt" + r"3-[0-9a-f]{8}\b", re.IGNORECASE),
            description="Internal agent task/checkout identifier",
        ),
        Rule(
            name="private-holdouts-repo",
            regex=re.compile(r"apin-private-" + r"holdouts", re.IGNORECASE),
            description="Private holdout repository reference",
        ),
        Rule(
            name="numenomics-planning",
            regex=re.compile(r"Numenomics/" + r"planning\b", re.IGNORECASE),
            description="Private planning repository reference",
        ),
        Rule(
            name="internal-scratch-repo",
            regex=re.compile(r"\bposterior-" + r"lab\b", re.IGNORECASE),
            description="Internal scratch repository reference",
        ),
        Rule(
            name="antigravity-brain",
            regex=re.compile(r"antigravity-" + r"acp/brain/", re.IGNORECASE),
            description="Internal agent brain/scratch path",
        ),
    )


RULES: tuple[Rule, ...] = _build_rules()


def is_binary_bytes(data: bytes) -> bool:
    """Return True if data looks like a binary blob (NUL byte in prefix)."""
    return b"\x00" in data[:BINARY_SNIFF_BYTES]


def scan_text(text: str, rel_path: str, rules: tuple[Rule, ...] = RULES) -> list[Finding]:
    """Scan decoded text line by line and return all rule findings."""
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule in rules:
            for match in rule.regex.finditer(line):
                findings.append(
                    Finding(
                        path=rel_path,
                        line=line_no,
                        rule=rule.name,
                        match=match.group(0),
                    )
                )
    return findings


def git_tracked_files(repo_root: Path) -> list[str]:
    """Return all tracked paths in ``repo_root`` via ``git ls-files -z``."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-files failed (exit {proc.returncode}): {stderr}")
    raw_entries = [entry for entry in proc.stdout.split(b"\x00") if entry]
    if not raw_entries:
        raise RuntimeError(f"git ls-files returned zero tracked files in {repo_root}")
    return [entry.decode("utf-8", errors="surrogateescape") for entry in raw_entries]


def scan_repo(repo_root: Path, rules: tuple[Rule, ...] = RULES) -> tuple[int, list[Finding]]:
    """Scan every tracked text file and symlink in ``repo_root``.

    Returns ``(scanned_count, findings)``. Raises ``RuntimeError`` on git or I/O
    errors so the gate always fails closed.
    """
    tracked = git_tracked_files(repo_root)
    findings: list[Finding] = []
    scanned = 0

    for rel_path in tracked:
        full_path = repo_root / rel_path
        if full_path.is_symlink():
            target = os.readlink(full_path)
            findings.extend(scan_text(target, rel_path, rules=rules))
            scanned += 1
            continue
        if not full_path.is_file():
            raise RuntimeError(f"Tracked path missing or unreadable: {rel_path}")
        raw = full_path.read_bytes()
        if is_binary_bytes(raw):
            continue
        text = raw.decode("utf-8", errors="replace")
        findings.extend(scan_text(text, rel_path, rules=rules))
        scanned += 1

    return scanned, findings


def resolve_repo_root(explicit_root: Path | None) -> Path:
    """Resolve the git repository root."""
    if explicit_root is not None:
        return explicit_root.resolve()
    start_dir = Path(__file__).resolve().parent
    proc = subprocess.run(
        ["git", "-C", str(start_dir), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse --show-toplevel failed: {proc.stderr.strip()}")
    return Path(proc.stdout.strip()).resolve()


def run_self_test() -> None:
    """Verify every rule detects synthetic leaks and ignores clean text."""
    samples: dict[str, str] = {
        "file-uri": "See [doc](fi" + "le:///ho" + "me/alice/repo/doc.md)",
        "local-home-path": "CMDSTAN = '/ho" + "me/m0" + "hawk/.cmdstan/cmdstan-2.40.0'",
        "windows-user-path": r"C:\Us" + r"ers\alice\paper.typ",
        "tilde-documents-path": "~/Doc" + "uments/numenomics/notes.bib",
        "t3-worktrees": "/tmp/." + "t3/worktrees/numenomics/papers",
        "t3-dir": "/tmp/." + "t3/userdata/session",
        "t3-task-id": "release checkout t" + "3-53812167-3e60146e7811e91d",
        "private-holdouts-repo": "See apin-private-" + "holdouts for sealed targets",
        "numenomics-planning": "Tracked in Numenomics/" + "planning#42",
        "internal-scratch-repo": "Draft notes from posterior-" + "lab/review",
        "antigravity-brain": "path antigravity-" + "acp/brain/7fa8249a/scratch",
    }
    expected_rules = {rule.name for rule in RULES}
    if set(samples) != expected_rules:
        missing = sorted(expected_rules - set(samples))
        extra = sorted(set(samples) - expected_rules)
        raise AssertionError(f"Self-test mismatch: missing={missing}, extra={extra}")

    for rule_name, text in samples.items():
        hits = scan_text(text, "synthetic.md")
        matched_rules = {f.rule for f in hits}
        if rule_name not in matched_rules:
            raise AssertionError(f"Rule {rule_name!r} failed to trigger on synthetic sample")

    clean_text = (
        "Relative link [main.typ](../manuscript/main.typ), "
        "arXiv https://arxiv.org/abs/2502.03279, "
        "public repo https://github.com/Numenomics/papers, "
        "and benchmark output /tmp/p15.pdf.\n"
    )
    clean_hits = scan_text(clean_text, "clean.md")
    if clean_hits:
        raise AssertionError(f"Clean text triggered unexpected findings: {clean_hits}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed hygiene check for public repository tracked files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root to scan (default: git top-level containing this script).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in rule self-tests and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        try:
            run_self_test()
        except AssertionError as exc:
            print(f"SELF-TEST FAILED: {exc}", file=sys.stderr)
            return 1
        print(f"Public hygiene self-test passed ({len(RULES)} rules verified).")
        return 0

    try:
        repo_root = resolve_repo_root(args.root)
        scanned, findings = scan_repo(repo_root)
    except Exception as exc:  # noqa: BLE001 — fail closed on any unexpected error
        print(f"HYGIENE GATE ERROR: {exc}", file=sys.stderr)
        return 2

    if findings:
        for finding in findings:
            print(finding.format(), file=sys.stderr)
        print(
            f"Public hygiene check FAILED: {len(findings)} violation(s) "
            f"across {scanned} scanned tracked file(s).",
            file=sys.stderr,
        )
        return 1

    print(
        f"Public hygiene check passed: 0 violations across "
        f"{scanned} scanned tracked file(s) ({len(RULES)} rules)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
