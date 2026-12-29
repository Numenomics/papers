#!/usr/bin/env python3
"""Tests for paper versions and the public text rules. Run with python3 scripts/test_versions.py."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import build_site
import public_safety
import versions
from versions import VersionError

SLUG = "42-example"
ROOT = Path(__file__).resolve().parent.parent


def entry(version: str, day: str, kind: str, hashes: dict[str, str] | None) -> dict:
    artifacts = None if hashes is None else versions.artifact_urls(SLUG, version) | hashes
    return {
        "version": version, "date": day, "kind": kind,
        "title": "Title", "summary": "Summary.", "notes": [], "artifacts": artifacts,
    }


def same(sha256: str) -> dict[str, str]:
    return dict.fromkeys(versions.HASHES, sha256)


def altered(item: dict, name: str, sha256: str) -> dict:
    return item | {"artifacts": item["artifacts"] | {name: sha256}}


def manifest(*entries: dict) -> dict:
    return {
        "paper": 42, "slug": SLUG, "current": entries[0]["version"],
        "tier": "manuscripts", "status_badge": "", "versions": list(entries),
    }


V1 = entry("v1", "2026-12-01", "release", same("a" * 64))
V2 = entry("v2", "2026-12-02", "major", same("b" * 64))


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

    def publish_empty(self) -> None:
        self.git("commit", "-q", "--allow-empty", "-m", "empty")

    def assertProblem(self, text: str, action=None) -> None:
        with self.assertRaises(VersionError) as caught:
            (action or (lambda: versions.check(self.root)))()
        self.assertIn(text, str(caught.exception))

    def test_accepts_the_published_state_and_a_new_version(self) -> None:
        versions.check(self.root)
        self.write(manifest(V2, V1))
        self.assertEqual(versions.check(self.root)[SLUG].current.version, "v2")

    def test_rejects_changed_published_hashes(self) -> None:
        for name in versions.HASHES:
            with self.subTest(name):
                self.write(manifest(altered(V1, name, "c" * 64)))
                self.assertProblem(f"is published with {name}")
        # Pushing the change does not make it legitimate.
        self.publish()
        self.assertProblem("is published with article_sha256")

    def test_a_hash_is_fixed_from_its_first_record(self) -> None:
        # Commits before article_sha256 existed fix the PDF hash only.
        self.git("checkout", "-q", "--orphan", "fresh")
        early = {name: value for name, value in V1["artifacts"].items() if name != "article_sha256"}
        self.write(manifest(V1 | {"artifacts": early}))
        self.publish()
        self.write(manifest(V1))
        versions.check(self.root)
        self.write(manifest(altered(V1, "pdf_sha256", "c" * 64)))
        self.assertProblem("is published with pdf_sha256")

    def test_rejects_a_removed_published_paper(self) -> None:
        # The paper, its manifest and its history row all go, and so does its last trace on main.
        shutil.rmtree(self.root / SLUG)
        (self.root / "HISTORY.md").write_text("## Published Versions\n\n## Log\n")
        self.assertProblem(f"{SLUG} is published and must stay")
        self.publish()
        self.assertProblem(f"{SLUG} is published and must stay")

    def test_rejects_a_removed_paper_that_had_no_versions_yet(self) -> None:
        other = self.root / "43-unversioned" / "manuscript" / "main.typ"
        other.parent.mkdir(parents=True)
        other.write_text("Text\n")
        self.publish()
        shutil.rmtree(self.root / "43-unversioned")
        self.assertProblem("43-unversioned is published and must stay")

    def test_rejects_a_shallow_clone(self) -> None:
        self.publish_empty()
        clone = self.root / "clone"
        self.git("clone", "-q", "--depth", "1", self.root.as_uri(), str(clone))
        self.assertProblem("shallow", lambda: versions.published(clone))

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
        self.assertFalse(versions.seal(self.root, paper, same("a" * 64)))
        for name in versions.HASHES:
            changed = same("a" * 64) | {name: "c" * 64}
            self.assertProblem("is published", lambda: versions.seal(self.root, paper, changed))

    def test_archived_copy_survives_a_revision(self) -> None:
        source = self.root / SLUG / "manuscript" / "main.typ"
        (source.parent / "plot.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><rect width="9" height="9"/></svg>'
        )
        source.write_text('#set document(title: "Example")\nExample\n#image("plot.svg")\n')
        compiled = build_site.compile_paper(self.root, SLUG, versions.load(self.root)[SLUG].current)
        self.assertEqual(list(compiled.figures), [f"{SLUG}-1.svg"])
        # Restart the history with the hashes that the source really produces.
        self.git("checkout", "-q", "--orphan", "fresh")
        v1 = entry("v1", "2026-12-01", "release", compiled.hashes)
        self.write(manifest(v1))
        self.publish()

        # The author has already started on v2 when they archive v1.
        source.write_text(source.read_text() + "Revised.\n")
        self.write(manifest(entry("v2", "2026-12-02", "minor", same("")), v1))
        paper = versions.load(self.root, sealed=False)[SLUG]
        self.assertProblem("no committed copy", lambda: build_site.load_snapshot(self.root, paper, paper.entries[1]))
        with contextlib.redirect_stdout(io.StringIO()):
            build_site.archive(self.root, SLUG)
        self.assertEqual(build_site.load_snapshot(self.root, paper, paper.entries[1]), compiled)

        versions.seal(self.root, paper, build_site.compile_paper(self.root, SLUG, paper.current).hashes)
        paper = versions.check(self.root)[SLUG]
        self.assertNotEqual(paper.current.hashes, compiled.hashes)

        # Before and after publication, no file of the copy can change.
        folder = versions.snapshot_dir(self.root, SLUG, "v1")
        files = {"paper.pdf": "pdf_sha256", "article.html": "article_sha256",
                 f"figures/{SLUG}-1.svg": "article_sha256"}
        for published in (False, True):
            if published:
                self.publish()
            for name, sha256 in files.items():
                with self.subTest(name, published=published):
                    original = (folder / name).read_bytes()
                    (folder / name).write_bytes(original + b" ")
                    self.assertProblem(
                        f"v1: {sha256} is", lambda: build_site.load_snapshot(self.root, paper, paper.entries[1])
                    )
                    if published:
                        self.assertProblem(f"{name} is a published snapshot and must not change")
                    (folder / name).write_bytes(original)
        (folder / "figures" / "extra.svg").write_text("<svg/>")
        self.assertProblem("article_sha256 is", lambda: build_site.load_snapshot(self.root, paper, paper.entries[1]))


class Pages(unittest.TestCase):
    """The pages of a paper with a simulated v3, and the check of the built site."""

    def setUp(self) -> None:
        article = (
            "<html><head><title>Example</title></head><body><header></header><h1>Example</h1>"
            f'<figure><img src="figures/{SLUG}-1.svg"></figure></body></html>'
        )
        self.snapshots = {
            version: build_site.Snapshot(version.encode(), article, {f"{SLUG}-1.svg": b"<svg/>"})
            for version in ("v1", "v2", "v3")
        }
        self.paper = versions._parse(manifest(*(
            entry(version, f"2026-12-0{version[1]}", "major", self.snapshots[version].hashes)
            for version in ("v3", "v2", "v1")
        )))
        self.files = build_site.paper_files(self.paper, "Example", "Summary.", self.snapshots)

    def test_each_version_is_its_own_canonical_page(self) -> None:
        addresses = {f"/html/{SLUG}": f"/html/{SLUG}.html"}
        addresses |= {f"/versions/{SLUG}/{v}/{SLUG}-{v}": f"/versions/{SLUG}/{v}/{SLUG}-{v}.html"
                      for v in ("v1", "v2", "v3")}
        for address, file in addresses.items():
            with self.subTest(file):
                html = self.files[file].decode()
                url = f"https://papers.numenomics.com{address}"
                self.assertEqual(re.findall(r'<link rel="canonical" href="([^"]*)"', html), [url])
                self.assertEqual(re.findall(r'<meta property="og:url" content="([^"]*)"', html), [url])

    def test_only_earlier_versions_point_to_the_current_one(self) -> None:
        for version, earlier in {"v1": True, "v2": True, "v3": False}.items():
            html = self.files[f"/versions/{SLUG}/{version}/{SLUG}-{version}.html"].decode()
            self.assertEqual("Read the current version, v3" in html, earlier, version)

    def test_check_rejects_a_changed_site(self) -> None:
        with tempfile.TemporaryDirectory() as folder, \
                unittest.mock.patch.object(public_safety, "audit", return_value=[]):
            root = Path(folder)
            for url, data in self.files.items():
                file = root / "site" / url.lstrip("/")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
            rendered = [(self.paper, "Example", "Summary.", self.files)]
            with contextlib.redirect_stdout(io.StringIO()):
                build_site.check(root, rendered)
            for url in (f"/html/{SLUG}.html", f"/versions/{SLUG}/v1/{SLUG}-v1.html",
                        f"/versions/{SLUG}/v1/{SLUG}-v1.pdf", f"/versions/{SLUG}/v1/figures/{SLUG}-1.svg"):
                with self.subTest(url):
                    file = root / "site" / url.lstrip("/")
                    file.write_bytes(self.files[url] + b" ")
                    with self.assertRaisesRegex(VersionError, "differs from the sealed version"):
                        build_site.check(root, rendered)
                    file.write_bytes(self.files[url])


class PreCommitHook(unittest.TestCase):
    def test_only_archived_pdfs_may_exceed_the_limit(self) -> None:
        mib = 1024 * 1024
        cases = [
            ("23-cascade/versions/v2/paper.pdf", 2 * mib, True),
            ("23-cascade/versions/v2/paper.pdf", 6 * mib, False),
            ("23-cascade/versions/v2/article.html", 2 * mib, False),
            ("23-cascade/results/versions/v2/paper.pdf", 2 * mib, False),
            ("23-cascade/results/paper.pdf", 2 * mib, False),
            ("23-cascade/results/paper.pdf", mib, True),
        ]
        for name, size, allowed in cases:
            with self.subTest(name, size=size), tempfile.TemporaryDirectory() as folder:
                file = Path(folder, name)
                file.parent.mkdir(parents=True)
                file.write_bytes(b"x" * size)
                subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
                subprocess.run(["git", "add", "-A"], cwd=folder, check=True)
                hook = subprocess.run([ROOT / ".githooks" / "pre-commit"], cwd=folder, capture_output=True)
                self.assertEqual(hook.returncode == 0, allowed)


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
        for name in versions.HASHES:
            unsealed = manifest(altered(V2, name, ""), V1)
            self.assertInvalid(unsealed, f"{name} is missing")
            self.assertEqual(versions._schema_problems(unsealed, SLUG, sealed=False), [])


class PublicSafety(unittest.TestCase):
    def test_finds_internal_text(self) -> None:
        for text in (
            "https://github.com/Numenomics/papers/blob/main/LICENSE",
            "https://github.com/<wbr>Numenomics/papers",
            "https%3A%2F%2Fgithub.com%2FNumenomics%2Fpapers",
            "Numenomics/" + "planning",
            "apin-private-" + "holdouts",
            "fi" + "le:///ho" + "me/someone",
            "/ho" + "me/someone/x",
            ".t" + "3/worktrees",
            "posterior-" + "lab",
            "t" + "3-7ed51dbc",
            "PR #66", "PR&nbsp;#66", "papers#4", "Round-2",
            "17 adversarial review findings", "Adversarial <em>review</em>\nfindings",
        ):
            self.assertTrue(public_safety.internal_text(text), text)

    def test_leaves_public_text_alone(self) -> None:
        for text in (
            "https://github.com/Numenomics", "https://github.com/Numenomics/pudding",
            "https://papers.numenomics.com/#archive", "Adam et al. 2020", "rounding", "t3-micro",
            "adversarial evaluation", "findings of the review",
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
