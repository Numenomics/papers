"""Unit and CLI integration tests for scripts/check_public_hygiene.py.

All forbidden test strings are built via split-string concatenation so this
test module contains zero literal forbidden tokens and passes the repo-wide
hygiene gate itself.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_public_hygiene as hygiene  # noqa: E402


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)


def _commit_file(root: Path, rel_path: str, content: bytes | str) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", rel_path], cwd=root, check=True)


class TestCheckPublicHygiene(unittest.TestCase):
    def test_self_test_passes(self) -> None:
        hygiene.run_self_test()

    def test_every_forbidden_pattern_and_escaped_variant_fails_closed(self) -> None:
        cases: list[tuple[str, str]] = [
            ("file-uri", "Link [bib](fi" + "le:///ho" + "me/m0" + "hawk/papers/ref.bib)"),
            ("local-home-path", "CMDSTAN = '/ho" + "me/m0" + "hawk/.cmdstan/cmdstan-2.40.0'"),
            ("local-home-path", "Path /Us" + "ers/alice/workspace/notes.md"),
            ("windows-user-path", r"C:\Us" + r"ers\bob\papers\main.typ"),
            ("tilde-documents-path", "Bibliography at ~/Doc" + "uments/numenomics/main.bbl"),
            ("t3-worktrees", "checkout under ." + "t3/worktrees/numenomics/papers"),
            ("t3-dir", "stored in /." + "t3/userdata/providers"),
            ("t3-task-id", "release checkout t" + "3-53812167"),
            ("t3-task-id", "longer id t" + "3-53812167deadbeef"),
            ("t3-task-id", "sibling t" + "3-53812167-3e60146e7811e91d/apin"),
            ("private-holdouts-repo", "repo apin-private-" + "holdouts"),
            ("numenomics-planning", "see Numenomics/" + "planning issue 12"),
            ("internal-scratch-repo", "notes in posterior-" + "lab"),
            ("antigravity-brain", "antigravity-" + "acp/brain/7fa8249a-d850/scratch"),
            # JSON-escaped and percent-encoded variants
            ("windows-user-path", '{"p": "' + r"C:\\Us" + r"ers\\bob\\paper.typ" + '"}'),
            ("local-home-path", '{"p": "' + r"\/ho" + r"me\/m0" + r"hawk\/data.json" + '"}'),
            ("file-uri", '{"u": "' + r"fi" + r"le:\/\/\/ho" + r"me\/m0" + r"hawk" + '"}'),
            ("local-home-path", "url=https://example.com/?p=%2Fho" + "me%2Fm0" + "hawk"),
            ("file-uri", "fi" + "le%3A%2F%2F%2Fho" + "me%2Fm0" + "hawk"),
        ]
        for expected_rule, sample in cases:
            with self.subTest(rule=expected_rule, sample=sample):
                findings = hygiene.scan_text(f"clean line\n{sample}\n", "docs/note.md")
                rules_hit = {f.rule for f in findings}
                self.assertIn(expected_rule, rules_hit)
                matching = [f for f in findings if f.rule == expected_rule]
                self.assertEqual(matching[0].path, "docs/note.md")
                self.assertEqual(matching[0].line, 2)
                self.assertTrue(
                    matching[0].format().startswith(f"docs/note.md:2:{expected_rule}:")
                )

    def test_clean_content_passes(self) -> None:
        clean = (
            "# Paper notes\n"
            "See [references.bib](references.bib) and [main.typ](../manuscript/main.typ).\n"
            "Public repository: https://github.com/Numenomics/papers\n"
            "Example compile: typst compile manuscript/main.typ /tmp/out.pdf\n"
            "Model family T3-like or t3-short is fine.\n"
        )
        self.assertEqual(hygiene.scan_text(clean, "notes.md"), [])

    def test_utf16_leading_nul_and_binary_leaks_fail_closed(self) -> None:
        leak_str = "see /ho" + "me/m0" + "hawk/secret.txt\n"
        pdf_stream = zlib.compress(("BT (/ho" + "me/m0" + "hawk/draft.typ) Tj ET").encode("utf-8"))
        pdf_compressed_blob = b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + pdf_stream + b"\nendstream\n%%EOF\n"
        payloads: list[tuple[str, str, bytes]] = [
            ("utf16_le_bom.txt", "local-home-path", leak_str.encode("utf-16")),
            ("utf16_le_nobom.txt", "local-home-path", leak_str.encode("utf-16-le")),
            ("utf16_be_bom.txt", "local-home-path", b"\xfe\xff" + leak_str.encode("utf-16-be")),
            ("utf16_be_nobom.txt", "local-home-path", leak_str.encode("utf-16-be")),
            ("leading_nul.txt", "local-home-path", b"\x00" + leak_str.encode("utf-8")),
            ("split_nul.bin", "local-home-path", b"/ho\x00me/m0\x00hawk/file"),
            ("pdf_plaintext.pdf", "local-home-path", b"%PDF-1.7\n\x00\x01\x02/URI (/ho" + b"me/m0" + b"hawk/x.pdf)\n%%EOF\n"),
            ("pdf_compressed.pdf", "local-home-path", pdf_compressed_blob),
        ]
        for filename, expected_rule, blob in payloads:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _init_git_repo(root)
                _commit_file(root, filename, blob)
                proc = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1, msg=f"{filename}: {proc.stdout}{proc.stderr}")
                self.assertIn(f"{filename}:", proc.stderr)
                self.assertIn(f":{expected_rule}:", proc.stderr)

    def test_clean_binary_blob_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            clean_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
            clean_pdf_stream = zlib.compress(b"BT (Public manuscript text) Tj ET")
            clean_pdf = b"%PDF-1.7\n1 0 obj\nstream\n" + clean_pdf_stream + b"\nendstream\n%%EOF\n"
            _commit_file(root, "img/plot.png", clean_png)
            _commit_file(root, "doc/paper.pdf", clean_pdf)
            _commit_file(root, "README.md", "# Clean\n")

            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

    def test_forbidden_tracked_directory_or_filename_fails_closed(self) -> None:
        bad_paths = [
            ("." + "t3/session.json", "t3-dir"),
            ("." + "t3/worktrees/papers/note.md", "t3-worktrees"),
            ("notes/posterior-" + "lab/summary.md", "internal-scratch-repo"),
        ]
        for rel_path, expected_rule in bad_paths:
            with self.subTest(path=rel_path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _init_git_repo(root)
                _commit_file(root, rel_path, "completely clean file contents\n")

                proc = subprocess.run(
                    [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
                self.assertIn(f"{rel_path}:0:{expected_rule}:", proc.stderr)

    def test_leaking_symlink_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            _commit_file(root, "README.md", "# Clean\n")

            bad_link = root / "bad_link.pdf"
            bad_link.symlink_to("/ho" + "me/m0" + "hawk/scratch/Rplots.pdf")
            subprocess.run(["git", "add", "bad_link.pdf"], cwd=root, check=True)

            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("bad_link.pdf:1:local-home-path:", proc.stderr)

    def test_cli_fails_closed_on_non_git_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", tmp],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_replay_missing_default_archive_gives_actionable_error(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "CASCADE_ARCHIVE"}
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "20-quantitative-sbc" / "code" / "replay.py")],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("CASCADE_ARCHIVE", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_live_repository_passes_with_exit_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("0 violations", proc.stdout)


if __name__ == "__main__":
    unittest.main()
