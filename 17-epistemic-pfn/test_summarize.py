"""Unit and Typst compilation smoke tests for Paper 17 v2 summarization."""

from __future__ import annotations

import copy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import summarize

HERE = Path(__file__).resolve().parent


def _make_row(
    fam: str,
    split: str,
    grade: str,
    method: str,
    k: int,
    *,
    jnll_inf: bool = False,
) -> dict:
    guaranteed = split == "dev"
    cal = {
        "ks": 0.1,
        "w1": 0.03,
        "raw_trajectory_coverage": 0.88,
        "conformal_guarantee": guaranteed,
        (
            "calibrated_trajectory_coverage"
            if guaranteed
            else "transfer_trajectory_coverage"
        ): 0.92,
    }
    particle_only = method == "NumPyHMC"
    latent_dup = fam == "blind_duplicate_latent"
    no_density = particle_only or latent_dup
    return {
        "family": fam,
        "split": split,
        "grade": grade,
        "method": method,
        "k": k,
        "failures": 0,
        "train_seconds": 1.0,
        "warm_ms": 2.0 if method.startswith("Numenomics") else 40.0,
        "marginal_nll": None if no_density else 1.2,
        "joint_nll": None if (no_density or jnll_inf) else 1.1,
        "joint_nll_infinite": jnll_inf,
        "infinite_fields": (
            {"joint_nll": "positive_infinity", "dependence_gain": "negative_infinity"}
            if jnll_inf
            else {}
        ),
        "excess_nll": None if (grade != "A" or no_density or jnll_inf) else 0.0005,
        "dependence_gain": None if (no_density or jnll_inf) else 0.1,
        "marginal_crps": 0.4,
        "energy": 1.0 if method.startswith("Numenomics") else 1.15,
        "shuffle_energy": 1.05,
        "prior_energy": 1.9 if split != "blind" else None,
        "decision_crps": 0.05 if "mmm" in fam or fam in ("pfn_its_v1", "pfn_synth_v1") else None,
        "cov90": 0.9,
        "open_score": 0.5 if grade == "A" else None,
        "calibration": cal if method == "NumenomicsPFN" else {},
        "task_digests": [f"{fam}:{i:03d}" for i in range(k)],
    }


def _fixture_archive() -> dict:
    rows = []
    k10_rows = []
    for fam, (split, grade) in summarize.EXPECTED_SPLITS_GRADES.items():
        for m in summarize.HEADLINE_METHODS:
            if m == "ExactBayesOracle" and grade != "A":
                continue
            rows.append(_make_row(fam, split, grade, m, 25))
        for m in set(summarize.SOTA_TRACK1_METHODS) | set(summarize.DECISION_METHODS):
            if m == "ExactBayesOracle" and grade != "A":
                continue
            if m == "EpICL" and fam == "pfn_glmm_v1":
                continue
            k10_rows.append(
                _make_row(
                    fam,
                    split,
                    grade,
                    m,
                    10,
                    jnll_inf=(m == "PriorLabsTabPFNBalanced" and fam == "pfn_nig_v1"),
                )
            )
    blind_rows = [
        _make_row(
            fam,
            "blind",
            "blind",
            m,
            15,
            jnll_inf=(m == "PriorLabsTabPFNBalanced" and fam == "blind_ar_shift"),
        )
        for fam in summarize.BLIND_LABELS
        for m in summarize.BLIND_METHODS
    ]
    return {
        "schema_version": "pfn_ppd.sota.v1",
        "seed": 42,
        "paired_seed": 42,
        "blind_seed": 2026,
        "train_tasks": 192,
        "blind_train_tasks": 128,
        "draws": 512,
        "k_full": 25,
        "k_paired": 10,
        "k_blind": 15,
        "rows": rows,
        "sota_k10_rows": k10_rows,
        "blind_rows": blind_rows,
    }


class SummarizeTests(unittest.TestCase):
    def test_builds_all_six_tables_infinite_markers_and_regimes(self) -> None:
        tables = summarize.build_tables(_fixture_archive())
        self.assertEqual(len(tables["energy_table"]), 10)
        self.assertEqual(len(tables["sota_track1"]), 10)
        self.assertEqual(len(tables["blind_table"]), 4)
        self.assertEqual(tables["sota_track1"][0]["jnll"]["PriorLabsTabPFNBalanced"], "∞")
        self.assertEqual(tables["sota_track1"][3]["jnll"]["EpICL"], "--")
        self.assertEqual(tables["blind_table"][1]["jnll"]["NumenomicsPFNAuto"], "--")
        self.assertEqual(tables["blind_table"][3]["jnll"]["PriorLabsTabPFNBalanced"], "∞")
        self.assertEqual(tables["energy_table"][0]["speedup"], "20.0x")
        regimes = {row["family"]: row["regime"] for row in tables["calibration"]}
        self.assertEqual(regimes["NIG linear"], "conformal")
        self.assertEqual(regimes["BMA quadratic"], "conformal")
        self.assertEqual(regimes["Grouped pooling"], "conformal")
        self.assertEqual(regimes["Gaussian process"], "transfer")
        self.assertEqual(regimes["Interrupted series"], "transfer")

    def test_rejects_failed_unpaired_digest_mismatch_or_duplicate_rows(self) -> None:
        bad_fail = _fixture_archive()
        bad_fail["rows"][0]["failures"] = 1
        with self.assertRaises(ValueError):
            summarize.build_tables(bad_fail)

        bad_unpaired = _fixture_archive()
        bad_unpaired["sota_k10_rows"][0]["k"] = 25
        with self.assertRaises(ValueError):
            summarize.build_tables(bad_unpaired)

        bad_digest = _fixture_archive()
        bad_digest["sota_k10_rows"][0]["task_digests"][0] = "tampered"
        with self.assertRaises(ValueError):
            summarize.build_tables(bad_digest)

        bad_dup = _fixture_archive()
        bad_dup["blind_rows"].append(copy.deepcopy(bad_dup["blind_rows"][0]))
        with self.assertRaises(ValueError):
            summarize.build_tables(bad_dup)

    @unittest.skipUnless(shutil.which("typst"), "typst binary not installed")
    def test_committed_archive_compiles_pdf_and_html(self) -> None:
        if not summarize.DEFAULT_IN.is_file():
            self.skipTest("benchmark archive absent")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Verify tables.json matches DEFAULT_IN and both Typst targets compile cleanly.
            subprocess.run(
                ["python3", str(HERE / "summarize.py")],
                cwd=HERE,
                check=True,
            )
            subprocess.run(
                [
                    "typst",
                    "compile",
                    "--root",
                    str(HERE.parent),
                    str(HERE / "manuscript" / "main.typ"),
                    str(tmp_dir / "main.pdf"),
                ],
                cwd=HERE,
                check=True,
            )
            subprocess.run(
                [
                    "typst",
                    "compile",
                    "--features",
                    "html",
                    "--format",
                    "html",
                    "--root",
                    str(HERE.parent),
                    str(HERE / "manuscript" / "main.typ"),
                    str(tmp_dir / "main.html"),
                ],
                cwd=HERE,
                check=True,
            )
            self.assertGreater((tmp_dir / "main.pdf").stat().st_size, 10_000)
            self.assertGreater((tmp_dir / "main.html").stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
