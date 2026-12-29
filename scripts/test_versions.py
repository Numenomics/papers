#!/usr/bin/env python3
"""Tests for paper versions and the public text rules. Run with python3 scripts/test_versions.py."""

from __future__ import annotations

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import build_site
import public_safety
import versions
from versions import VersionError

SLUG = "42-example"
ROOT = Path(__file__).resolve().parent.parent


def entry(version: str, day: str, kind: str, sha256: str | None) -> dict:
    artifacts = None if sha256 is None else versions.artifact_urls(SLUG, version) | {"pdf_sha256": sha256}
    return {
        "version": version, "date": day, "kind": kind,
        "title": "Title", "summary": "Summary.", "notes": [], "artifacts": artifacts,
    }


def manifest(*entries: dict) -> dict:
    return {
        "paper": 42, "slug": SLUG, "current": entries[0]["version"],
        "tier": "manuscripts", "status_badge": "", "versions": list(entries),
    }


V1 = entry("v1", "2026-12-01", "release", "a" * 64)
V2 = entry("v2", "2026-12-02", "major", "b" * 64)


class Repository(unittest.TestCase):
    """A small repository in which v1 is published."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        source = self.root / SLUG / "manuscript" / "main.typ"
        source.parent.mkdir(parents=True)
        source.write_text('#set document(title: "Example")\nExample\n')
        (self.root / "shared").mkdir()
        (self.root / "shared" / "keep.typ").write_text("")
        self.git("init", "-q", "-b", "main")
        self.write(manifest(V1))
        self.publish()

    def git(self, *args: str) -> None:
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "core.hooksPath=/dev/null"]
        subprocess.run(["git", *identity, *args], cwd=self.root, check=True, capture_output=True)

    def write(self, data: dict) -> None:
        (self.root / SLUG / "versions.json").write_text(json.dumps(data))
        rows = "".join(f"| 42 | {v['version']} | {v['date']} | {v['kind']} | `abc` |\n" for v in data["versions"])
        (self.root / "HISTORY.md").write_text(f"## Published Versions\n\n{rows}\n## Log\n")

    def publish(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "publish")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")

    def assertProblem(self, text: str, action=None) -> None:
        with self.assertRaises(VersionError) as caught:
            (action or (lambda: versions.check(self.root)))()
        self.assertIn(text, str(caught.exception))

    def test_accepts_the_published_state_and_a_new_version(self) -> None:
        versions.check(self.root)
        self.write(manifest(V2, V1))
        self.assertEqual(versions.check(self.root)[SLUG].current.version, "v2")

    def test_rejects_a_changed_published_hash(self) -> None:
        self.write(manifest(V1 | {"artifacts": V1["artifacts"] | {"pdf_sha256": "c" * 64}}))
        self.assertProblem("is published with pdf_sha256")
        # Pushing the change does not make it legitimate.
        self.publish()
        self.assertProblem("is published with pdf_sha256")

    def test_rejects_a_dropped_published_artifact(self) -> None:
        self.write(manifest(V2, V1 | {"artifacts": None}))
        self.assertProblem("is published with pdf_sha256")

    def test_rejects_drift_from_history(self) -> None:
        self.write(manifest(V2, V1))
        (self.root / "HISTORY.md").write_text(
            "## Published Versions\n\n| 42 | v1 | 2026-12-01 | release | `abc` |\n\n## Log\n"
        )
        self.assertProblem("Paper 42 v2 2026-12-02 major is missing from HISTORY.md")

    def test_seal_refuses_a_published_version(self) -> None:
        paper = versions.load(self.root)[SLUG]
        self.assertFalse(versions.seal(self.root, paper, "a" * 64))
        self.assertProblem("is published", lambda: versions.seal(self.root, paper, "c" * 64))

    def test_archived_copy_survives_a_revision(self) -> None:
        sha256 = build_site.compile_paper(self.root, SLUG, versions.load(self.root)[SLUG].current).sha256
        # Restart the history with the hash that the source really produces.
        self.git("checkout", "-q", "--orphan", "fresh")
        v1 = entry("v1", "2026-12-01", "release", sha256)
        self.write(manifest(v1))
        self.publish()

        # The author has already started on v2 when they archive v1.
        source = self.root / SLUG / "manuscript" / "main.typ"
        source.write_text(source.read_text() + "Revised.\n")
        self.write(manifest(entry("v2", "2026-12-02", "minor", ""), v1))
        paper = versions.load(self.root, sealed=False)[SLUG]
        self.assertProblem("no committed copy", lambda: build_site.load_snapshot(self.root, paper, paper.entries[1]))
        build_site.archive(self.root, SLUG)
        self.assertEqual(build_site.load_snapshot(self.root, paper, paper.entries[1]).sha256, sha256)

        versions.seal(self.root, paper, build_site.compile_paper(self.root, SLUG, paper.current).sha256)
        paper = versions.check(self.root)[SLUG]
        self.assertNotEqual(paper.current.pdf_sha256, sha256)
        self.publish()

        copy_of_v1 = versions.snapshot_dir(self.root, SLUG, "v1") / "paper.pdf"
        copy_of_v1.write_bytes(copy_of_v1.read_bytes() + b"\n")
        self.assertProblem("must not change")
        self.assertProblem("was changed", lambda: build_site.load_snapshot(self.root, paper, paper.entries[1]))


class Schema(unittest.TestCase):
    def assertInvalid(self, data: dict, text: str) -> None:
        self.assertIn(text, "\n".join(versions._schema_problems(data, SLUG, sealed=True)))

    def test_accepts_every_kind_of_entry(self) -> None:
        status = entry("v1", "2026-12-01", "status", None)
        draft = V1 | {"artifacts": None}
        for data in (manifest(V1), manifest(V2, V1), manifest(V2, status, draft)):
            self.assertEqual(versions._schema_problems(data, SLUG, sealed=True), [])

    def test_rejects_malformed_manifests(self) -> None:
        good = manifest(V2, V1)
        self.assertInvalid([], "must be an object")
        self.assertInvalid(good | {"extra": 1}, "exactly the fields")
        self.assertInvalid(good | {"paper": 41}, "match the directory name")
        self.assertInvalid(good | {"current": "v1"}, "current must be the newest")
        self.assertInvalid(good | {"tier": "archive"}, "needs a status_badge")
        self.assertInvalid(manifest(V2), "count down to v1")
        self.assertInvalid(manifest(V1, V2), "newest first")
        self.assertInvalid(manifest(V2 | {"kind": "patch"}, V1), "kind must be one of")
        self.assertInvalid(manifest(V2 | {"date": "2026-13-02"}, V1), "valid YYYY-MM-DD")
        self.assertInvalid(manifest(V2 | {"artifacts": None}, V1), "needs artifacts")
        unsealed = copy.deepcopy(V2)
        unsealed["artifacts"]["pdf_sha256"] = ""
        self.assertInvalid(manifest(unsealed, V1), "pdf_sha256 is missing")
        self.assertEqual(versions._schema_problems(manifest(unsealed, V1), SLUG, sealed=False), [])


class PublicSafety(unittest.TestCase):
    def test_finds_internal_text(self) -> None:
        for text in (
            "https://github.com/Numenomics/papers/blob/main/LICENSE",
            "https://github.com/<wbr>Numenomics/papers",
            "https%3A%2F%2Fgithub.com%2FNumenomics%2Fpapers",
            "Numenomics/planning", "apin-private-holdouts", "file:///home/someone", "/home/someone/x",
            ".t3/worktrees", "posterior-lab", "t3-7ed51dbc", "PR #66", "PR&nbsp;#66", "papers#4", "Round-2",
        ):
            self.assertTrue(public_safety.internal_text(text), text)

    def test_leaves_public_text_alone(self) -> None:
        for text in (
            "https://github.com/Numenomics", "https://github.com/Numenomics/pudding",
            "https://papers.numenomics.com/#archive", "Adam et al. 2020", "rounding", "t3-micro",
        ):
            self.assertEqual(public_safety.internal_text(text), [], text)

    def test_audit_finds_leaks_and_broken_links(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            site = Path(folder)
            self.assertIn("no HTML pages", public_safety.audit(site)[0])
            (site / "index.html").write_text('<a href="/a.html#x">a</a><a href="/b">b</a><a href="/a">a</a>')
            (site / "a.html").write_text("<p>PR #66</p>")
            self.assertEqual(
                public_safety.audit(site),
                [
                    "a.html contains internal text 'PR #66'",
                    "index.html links to missing anchor /a.html#x",
                    "index.html links to missing /b",
                ],
            )


class Papers(unittest.TestCase):
    def test_every_listed_paper_has_a_valid_manifest(self) -> None:
        self.assertEqual(len(build_site.listed_papers(versions.load(ROOT))), len(build_site.PAPERS))


if __name__ == "__main__":
    unittest.main()
