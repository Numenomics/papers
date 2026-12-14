"""Unit tests for Paper 17 table summarization and regime classification."""

from __future__ import annotations

import unittest

import summarize


def _fixture_rows() -> list[dict]:
    rows = []
    for fam, split, grade in (
        ("pfn_nig_v1", "dev", "A"),
        ("pfn_bma_v1", "dev", "A"),
        ("pfn_pool_v1", "dev", "A"),
        ("pfn_glmm_v1", "dev", "C"),
        ("pfn_mmm_grid_v1", "dev", "A"),
        ("pfn_mmm_v1", "dev", "C"),
        ("pfn_robust_v1", "dev", "C"),
        ("pfn_gp_v1", "val", "A"),
        ("pfn_its_v1", "holdout", "A"),
        ("pfn_synth_v1", "holdout", "C"),
    ):
        methods = list(summarize.HEADLINE_METHODS)
        if grade == "C":
            methods.remove("ExactBayesOracle")
        for m in methods:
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
            rows.append(
                {
                    "family": fam,
                    "split": split,
                    "grade": grade,
                    "method": m,
                    "k": 25,
                    "failures": 0,
                    "train_seconds": 1.0,
                    "warm_ms": 2.0 if m == "NumenomicsPFN" else 40.0,
                    "marginal_nll": 1.2 if grade == "A" else None,
                    "joint_nll": 1.1 if grade == "A" else None,
                    "excess_nll": 0.05 if grade == "A" else None,
                    "dependence_gain": 0.1 if grade == "A" else None,
                    "marginal_crps": 0.4,
                    "energy": 1.0,
                    "shuffle_energy": 1.05,
                    "prior_energy": 1.9,
                    "decision_crps": 0.05 if "mmm" in fam or fam in ("pfn_its_v1", "pfn_synth_v1") else None,
                    "cov90": 0.9,
                    "open_score": 0.5 if grade == "A" else None,
                    "calibration": cal if m == "NumenomicsPFN" else {},
                }
            )
    return rows


class SummarizeTests(unittest.TestCase):
    def test_builds_all_four_tables_and_separates_conformal_from_transfer(self) -> None:
        tables = summarize.build_tables({"seed": 42, "train_tasks": 256, "draws": 256, "rows": _fixture_rows()})
        self.assertEqual(len(tables["energy_table"]), 10)
        self.assertEqual(tables["energy_table"][3]["energy"]["ExactBayesOracle"], "--")
        self.assertEqual(tables["energy_table"][0]["speedup"], "20.0x")
        regimes = {row["family"]: row["regime"] for row in tables["calibration"]}
        self.assertEqual(regimes["NIG linear"], "conformal")
        self.assertEqual(regimes["Grouped pooling"], "conformal")
        self.assertEqual(regimes["Gaussian process"], "transfer")
        self.assertEqual(regimes["Interrupted series"], "transfer")

    def test_rejects_failed_or_duplicate_rows(self) -> None:
        rows = _fixture_rows()
        rows[0]["failures"] = 1
        with self.assertRaises(ValueError):
            summarize.build_tables({"seed": 42, "train_tasks": 256, "draws": 256, "rows": rows})
        dup = _fixture_rows()
        dup.append(dict(dup[0]))
        with self.assertRaises(ValueError):
            summarize.build_tables({"seed": 42, "train_tasks": 256, "draws": 256, "rows": dup})


if __name__ == "__main__":
    unittest.main()
