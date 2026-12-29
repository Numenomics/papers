"""Unit and CLI integration tests for scripts/check_public_hygiene.py.

All forbidden test strings are built via split-string concatenation so this
test module contains zero literal forbidden tokens and passes the repo-wide
hygiene gate itself.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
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

    def test_every_forbidden_pattern_fails_closed(self) -> None:
        cases: list[tuple[str, str]] = [
            ("file-uri", "Link [bib](fi" + "le:///ho" + "me/m0" + "hawk/papers/ref.bib)"),
            ("local-home-path", "CMDSTAN = '/ho" + "me/m0" + "hawk/.cmdstan/cmdstan-2.40.0'"),
            ("local-home-path", "Path /Us" + "ers/alice/workspace/notes.md"),
            ("windows-user-path", r"C:\Us" + r"ers\bob\papers\main.typ"),
            ("tilde-documents-path", "Bibliography at ~/Doc" + "uments/numenomics/main.bbl"),
            ("t3-worktrees", "checkout under ." + "t3/worktrees/numenomics/papers"),
            ("t3-dir", "stored in /." + "t3/userdata/providers"),
            ("t3-task-id", "release checkout t" + "3-53812167"),
            ("t3-task-id", "sibling t" + "3-53812167-3e60146e7811e91d/apin"),
            ("private-holdouts-repo", "repo apin-private-" + "holdouts"),
            ("numenomics-planning", "see Numenomics/" + "planning issue 12"),
            ("internal-scratch-repo", "notes in posterior-" + "lab"),
            ("antigravity-brain", "antigravity-" + "acp/brain/7fa8249a-d850/scratch"),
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

    def test_cli_fails_closed_on_temp_repo_with_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            leak = "ref: /ho" + "me/m0" + "hawk/secret.txt\n"
            _commit_file(root, "paper/notes.md", "ok\n" + leak)

            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("paper/notes.md:2:local-home-path:", proc.stderr)

    def test_cli_skips_binary_files_and_catches_leaking_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            # Binary file with NUL header and forbidden bytes should be skipped as binary.
            blob = b"\x89PNG\r\n\x1a\n\x00\x00" + ("/ho" + "me/m0" + "hawk").encode()
            _commit_file(root, "img/plot.png", blob)
            _commit_file(root, "README.md", "# Clean\n")

            proc_clean = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_clean.returncode, 0, msg=proc_clean.stderr)

            # Symlink pointing to a local home path must fail closed.
            bad_link = root / "bad_link.pdf"
            bad_link.symlink_to("/ho" + "me/m0" + "hawk/scratch/Rplots.pdf")
            subprocess.run(["git", "add", "bad_link.pdf"], cwd=root, check=True)

            proc_link = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_link.returncode, 1)
            self.assertIn("bad_link.pdf:1:local-home-path:", proc_link.stderr)

    def test_cli_fails_closed_on_non_git_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "check_public_hygiene.py"), "--root", tmp],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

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
