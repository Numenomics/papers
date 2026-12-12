"""Tests for populate_bakeoff: schema, paired medians, missing lanes, GPU-T4."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import populate_bakeoff as pb

HERE = Path(__file__).resolve().parent


def bakeoff_doc():
    return {
        "status": "pending Stage A to C Colab run.json",
        "metric": "paired Bias-ESS against the incumbent on identical cells",
        "engines": [
            {"name": name, "cpu-1": "--", "cpu-N": "--", "gpu-T4": "--"}
            for name in pb.ROW_NAMES
        ],
    }


def apin_run(per_case):
    """Build an apin.run.v1 doc; a value of None means a measured cell whose
    bias_ess sub-dict is null (e.g. too few replicates to score)."""
    doc = {"schema": "apin.run.v1", "per_case": {}}
    for case_id, methods in per_case.items():
        doc["per_case"][case_id] = {}
        for method, value in methods.items():
            if value is None:
                doc["per_case"][case_id][method] = {"bias_ess": None, "status": {"ok": 1}}
            else:
                doc["per_case"][case_id][method] = {
                    "bias_ess": {"bias_ess": value, "bias_ess_median": value},
                    "status": {"ok": 2},
                }
    return doc


def cell(doc, row_name, lane):
    for engine in doc["engines"]:
        if engine["name"] == row_name:
            return engine[lane]
    raise AssertionError(f"no row {row_name!r}")


class TestSchemaPreservation(unittest.TestCase):
    def test_rows_match_manuscript_file(self):
        real = json.loads(
            (HERE / "manuscript" / "bakeoff_pending.json").read_text(encoding="utf-8")
        )
        self.assertEqual([e["name"] for e in real["engines"]], list(pb.ROW_NAMES))
        self.assertEqual(len(real["engines"]), 9)

    def test_populate_preserves_schema_and_input(self):
        doc = bakeoff_doc()
        doc["engines"][1]["cpu-N"] = "9.99"  # previously populated lane
        before = copy.deepcopy(doc)
        run = apin_run({"case_a": {"numenomics": 100.0, "nutpie": 50.0}})
        out = pb.populate(doc, {"cpu-1": run})
        self.assertEqual(doc, before)  # input not mutated
        self.assertIsNot(out, doc)
        self.assertEqual(list(out.keys()), ["status", "metric", "engines"])
        self.assertEqual(out["status"], before["status"])
        self.assertEqual(out["metric"], before["metric"])
        self.assertEqual([e["name"] for e in out["engines"]], list(pb.ROW_NAMES))
        for engine in out["engines"]:
            self.assertEqual(list(engine.keys()), ["name", "cpu-1", "cpu-N", "gpu-T4"])
        # Only the supplied lane changed; the old cpu-N cell survives.
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-N"), "9.99")
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "gpu-T4"), "--")

    def test_status_replaced_only_when_given(self):
        doc = bakeoff_doc()
        run = apin_run({"case_a": {"numenomics": 100.0}})
        self.assertEqual(
            pb.populate(doc, {"cpu-1": run})["status"],
            "pending Stage A to C Colab run.json",
        )
        self.assertEqual(
            pb.populate(doc, {"cpu-1": run}, status="populated")["status"], "populated"
        )

    def test_unknown_schema_rejected(self):
        with self.assertRaises(ValueError):
            pb.extract_bias_ess({"schema": "nope.v9", "per_case": {}})

    def test_unrecognized_shape_rejected(self):
        with self.assertRaises(ValueError):
            pb.extract_bias_ess({"hello": "world"})


class TestPairedMedian(unittest.TestCase):
    def test_paired_median_across_cases_and_aliases(self):
        run = apin_run(
            {
                "case_a": {
                    "numenomics": 100.0,
                    "nutpie": 50.0,  # 0.5
                    "cmdstan_diag_e": 200.0,  # 2.0
                    "cmdstan_pathfinder": 25.0,  # 0.25
                    "walnutpie": 0.0,  # failed -> 0
                    "numpyro": None,  # unscorable here, excluded below
                },
                "case_b": {
                    "numenomics": 200.0,
                    "nutpie": 300.0,  # 1.5
                    "cmdstan_nuts_diag_e_cold": 100.0,  # 0.5 (alias, same row)
                    "pathfinder": 200.0,  # 1.0 (alias, same row)
                    "numpyro": 400.0,  # 2.0
                },
                # No incumbent on case_c: cannot pair, must not enter medians.
                "case_c": {"nutpie": 25.0, "blackjax_nuts": 25.0},
            }
        )
        out = pb.populate(bakeoff_doc(), {"cpu-1": run})
        self.assertEqual(cell(out, "numenomics (this engine)", "cpu-1"), "1.00")
        # nutpie ratios [0.5, 1.5] -> median 1.0
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-1"), "1.00")
        # diag_e ratios [2.0, 0.5] -> median 1.25
        self.assertEqual(cell(out, "CmdStan 2.40.0 (diag_e)", "cpu-1"), "1.25")
        # Pathfinder ratios [0.25, 1.0] -> median 0.625
        self.assertEqual(cell(out, "CmdStan 2.40.0 (Pathfinder-8)", "cpu-1"), "0.625")
        self.assertEqual(cell(out, "walnutpie", "cpu-1"), "0.00")
        # numpyro: only case_b scorable -> 2.0
        self.assertEqual(cell(out, "NumPyro 0.22.0", "cpu-1"), "2.00")
        # blackjax_nuts measured only where the incumbent is absent -> "--"
        self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "cpu-1"), "--")
        # Absent entirely -> "--"
        self.assertEqual(cell(out, "CmdStan 2.40.0 (dense_e)", "cpu-1"), "--")
        self.assertEqual(cell(out, "BlackJAX 1.7.1 (Tempered SMC)", "cpu-1"), "--")

    def test_all_method_aliases_map_to_rows(self):
        per_case = {
            "case_a": {
                "numenomics": 100.0,
                "cmdstan_dense_e": 100.0,
                "cmdstan_nuts_dense_e_cold": 100.0,
                "blackjax_nuts": 100.0,
                "blackjax_smc": 100.0,
            }
        }
        cells = pb.compute_column(pb.extract_bias_ess(apin_run(per_case)), lane="cpu-1")
        self.assertEqual(cells["CmdStan 2.40.0 (dense_e)"], "1.00")
        self.assertEqual(cells["BlackJAX 1.7.1 (NUTS)"], "1.00")
        self.assertEqual(cells["BlackJAX 1.7.1 (Tempered SMC)"], "1.00")

    def test_failed_and_unavailable_cells(self):
        run = apin_run(
            {
                "case_a": {"numenomics": 100.0, "nutpie": None, "walnutpie": 0.0},
                "case_b": {"numenomics": 100.0, "nutpie": None},
            }
        )
        # nutpie adapter unavailable on every case -> unmeasured, not failed.
        run["per_case"]["case_a"]["numpyro"] = {
            "n": 2,
            "status": {"unavailable": 2},
            "reliability": None,
        }
        out = pb.populate(bakeoff_doc(), {"cpu-1": run})
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-1"), "0.00")
        self.assertEqual(cell(out, "walnutpie", "cpu-1"), "0.00")
        self.assertEqual(cell(out, "NumPyro 0.22.0", "cpu-1"), "--")

    def test_incumbent_failed_reads_zero_and_absent_reads_missing(self):
        failed = apin_run({"case_a": {"numenomics": 0.0, "nutpie": 0.0}})
        out = pb.populate(bakeoff_doc(), {"cpu-1": failed})
        self.assertEqual(cell(out, "numenomics (this engine)", "cpu-1"), "0.00")

        no_incumbent = apin_run({"case_a": {"nutpie": 100.0}})
        out = pb.populate(bakeoff_doc(), {"cpu-1": no_incumbent})
        self.assertEqual(cell(out, "numenomics (this engine)", "cpu-1"), "--")
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-1"), "--")

    def test_format_ratio_three_significant_digits(self):
        self.assertEqual(pb.format_ratio(0.0), "0.00")
        self.assertEqual(pb.format_ratio(1.0), "1.00")
        self.assertEqual(pb.format_ratio(0.5), "0.500")
        self.assertEqual(pb.format_ratio(0.25), "0.250")
        self.assertEqual(pb.format_ratio(2.0), "2.00")
        self.assertEqual(pb.format_ratio(12.0), "12.0")
        self.assertEqual(pb.format_ratio(1.25), "1.25")
        self.assertEqual(pb.format_ratio(123.4), "123")


class TestGpuT4Ingestion(unittest.TestCase):
    def test_gpu_lane_from_apin_run_v1(self):
        run = apin_run(
            {
                "gpu_a": {"numenomics_gpu_t4": 100.0, "blackjax_nuts_t4": 50.0},
                "gpu_b": {"numenomics_gpu_t4": 200.0, "blackjax_nuts_t4": 300.0},
            }
        )
        out = pb.populate(bakeoff_doc(), {"gpu-T4": run})
        self.assertEqual(cell(out, "numenomics (this engine)", "gpu-T4"), "1.00")
        # ratios [0.5, 1.5] -> median 1.0
        self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "gpu-T4"), "1.00")
        for name in (
            "nutpie 0.16.11 (C-ABI)",
            "CmdStan 2.40.0 (diag_e)",
            "CmdStan 2.40.0 (dense_e)",
            "CmdStan 2.40.0 (Pathfinder-8)",
            "walnutpie",
        ):
            self.assertEqual(cell(out, name, "gpu-T4"), "--", name)
        self.assertEqual(cell(out, "NumPyro 0.22.0", "gpu-T4"), "--")

    def test_gpu_scorecard_bundle(self):
        bundle = {
            "schema_version": "v3.2-colab-gpu-t4",
            "runs": [
                {
                    "id": "snap:posterior:gpu-T4:gpu:numenomics_gpu_t4",
                    "method": "numenomics_gpu_t4",
                    "hardware_profile": "gpu-T4",
                    "metrics": {
                        "cases": [
                            {"case": "gpu_a", "bias_ess": 100.0},
                            {"case": "gpu_b", "bias_ess": {"bias_ess": 200.0}},
                        ]
                    },
                },
                {
                    "id": "snap:posterior:gpu-T4:gpu:blackjax_nuts_t4",
                    "method": "blackjax_nuts_t4",
                    "hardware_profile": "gpu-T4",
                    "metrics": {
                        "cases": [
                            {"case": "gpu_a", "bias_ess": 25.0},  # 0.25
                            {"case": "gpu_b", "bias_ess": 200.0},  # 1.0
                        ]
                    },
                },
                {
                    # No Bias-ESS/ESS value carried: unmeasured, stays "--".
                    "method": "numpyro",
                    "hardware_profile": "gpu-T4",
                    "metrics": {"cases": [{"case": "gpu_a", "mean_err": 0.1}]},
                },
            ],
        }
        out = pb.populate(bakeoff_doc(), {"gpu-T4": bundle})
        self.assertEqual(cell(out, "numenomics (this engine)", "gpu-T4"), "1.00")
        self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "gpu-T4"), "0.625")
        self.assertEqual(cell(out, "NumPyro 0.22.0", "gpu-T4"), "--")
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "gpu-T4"), "--")

    def test_gpu_scorecard_min_ess_fallback_and_hardware_filter(self):
        bundle = {
            "runs": [
                {
                    "method": "numenomics_gpu_t4",
                    "hardware_profile": "gpu-T4",
                    "metrics": {"cases": [{"case": "gpu_a", "min_ess_bulk": 400.0}]},
                },
                {
                    "method": "blackjax_nuts_t4",
                    "hardware_profile": "gpu-T4",
                    "metrics": {"cases": [{"case": "gpu_a", "min_ess_bulk": 100.0}]},
                },
                {
                    # cpu-1 payload must not pool into the gpu-T4 lane.
                    "method": "nutpie",
                    "hardware_profile": "cpu-1",
                    "metrics": {"cases": [{"case": "gpu_a", "bias_ess": 400.0}]},
                },
            ]
        }
        out = pb.populate(bakeoff_doc(), {"gpu-T4": bundle})
        self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "gpu-T4"), "0.250")
        self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "gpu-T4"), "--")


class TestCli(unittest.TestCase):
    def test_cli_populates_all_lanes_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_json = root / "bakeoff_pending.json"
            out_json = root / "out.json"
            in_json.write_text(json.dumps(bakeoff_doc()), encoding="utf-8")
            cpu1 = root / "cpu1.json"
            cpu1.write_text(
                json.dumps(apin_run({"case_a": {"numenomics": 100.0, "nutpie": 50.0}})),
                encoding="utf-8",
            )
            cpu_n = root / "cpuN.json"
            cpu_n.write_text(
                json.dumps(
                    apin_run({"case_a": {"numenomics": 100.0, "nutpie": 200.0}})
                ),
                encoding="utf-8",
            )
            gpu = root / "gpu.json"
            gpu.write_text(
                json.dumps(
                    apin_run(
                        {"gpu_a": {"numenomics_gpu_t4": 100.0, "blackjax_nuts_t4": 25.0}}
                    )
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "populate_bakeoff.py"),
                    "--cpu1", str(cpu1),
                    "--cpuN", str(cpu_n),
                    "--gpuT4", str(gpu),
                    "--in-json", str(in_json),
                    "--out", str(out_json),
                    "--status", "populated from test runs",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(out["status"], "populated from test runs")
            self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-1"), "0.500")
            self.assertEqual(cell(out, "nutpie 0.16.11 (C-ABI)", "cpu-N"), "2.00")
            self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "gpu-T4"), "0.250")
            self.assertEqual(cell(out, "numenomics (this engine)", "gpu-T4"), "1.00")
            self.assertEqual(cell(out, "walnutpie", "gpu-T4"), "--")
            self.assertEqual([e["name"] for e in out["engines"]], list(pb.ROW_NAMES))

    def test_cli_without_lanes_preserves_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_json = root / "bakeoff_pending.json"
            in_json.write_text(json.dumps(bakeoff_doc()), encoding="utf-8")
            rc = pb.main(["--in-json", str(in_json)])
            self.assertEqual(rc, 0)
            out = json.loads(in_json.read_text(encoding="utf-8"))
            self.assertTrue(
                all(v == "--" for e in out["engines"] for k, v in e.items() if k != "name")
            )

    def test_worker_prefix_aliases_warm_cmdstan_and_multifile_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_json = root / "bakeoff_pending.json"
            out_json = root / "out.json"
            in_json.write_text(json.dumps(bakeoff_doc()), encoding="utf-8")
            cpu1 = root / "cpu1.json"
            cpu1.write_text(
                json.dumps(
                    apin_run(
                        {
                            "case_a": {
                                "numenomics:/content/numenomics/target/release/numenomics-worker": 200.0,
                                "cmdstan_nuts_diag_e_warm": 80.0,
                                "cmdstan_nuts_dense_e_warm": 50.0,
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )
            gpu_b = root / "gpu_b.json"
            gpu_c = root / "gpu_c.json"
            gpu_b.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "method": "numenomics_gpu_t4",
                                "hardware_profile": "gpu-T4",
                                "metrics": {"cases": [{"case": "gpu_blr", "bias_ess": 400.0}]},
                            },
                            {
                                "method": "blackjax_nuts_t4",
                                "hardware_profile": "gpu-T4",
                                "metrics": {"cases": [{"case": "gpu_blr", "bias_ess": 200.0}]},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            gpu_c.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "method": "numenomics_gpu_t4",
                                "hardware_profile": "gpu-T4",
                                "metrics": {"cases": [{"case": "gpu_hier", "bias_ess": 300.0}]},
                            },
                            {
                                "method": "blackjax_nuts_t4",
                                "hardware_profile": "gpu-T4",
                                "metrics": {"cases": [{"case": "gpu_hier", "bias_ess": 30.0}]},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc = pb.main(
                [
                    "--cpu1", str(cpu1),
                    "--gpuT4", str(gpu_b), str(gpu_c),
                    "--in-json", str(in_json),
                    "--out", str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            out = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(cell(out, "numenomics (this engine)", "cpu-1"), "1.00")
            self.assertEqual(cell(out, "CmdStan 2.40.0 (diag_e)", "cpu-1"), "0.400")
            self.assertEqual(cell(out, "CmdStan 2.40.0 (dense_e)", "cpu-1"), "0.250")
            # Paired ratios on gpu_blr (0.5) and gpu_hier (0.1) -> median 0.300
            self.assertEqual(cell(out, "BlackJAX 1.7.1 (NUTS)", "gpu-T4"), "0.300")


if __name__ == "__main__":
    unittest.main()
