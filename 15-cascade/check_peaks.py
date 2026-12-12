"""Reproduce the two-block comparison and the diagnostic counts in note 010."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / "planning/research/cascade-next/010"
WORKERS = ("local_tails", "random_ray", "guided")
SEEDS = (147, 369, 583)


def read(path):
    return json.loads(path.read_text())


def block(split):
    folder = RECORD / split
    report = read(folder / "summary.json")
    for filename, key in (
        ("manifest.json", "manifest_sha256"),
        ("records.jsonl", "records_sha256"),
    ):
        assert (
            hashlib.sha256((folder / filename).read_bytes()).hexdigest() == report[key]
        )
    manifest = read(folder / "manifest.json")
    assert manifest["split"] == split and manifest["draws"] == 600
    assert manifest["seeds"] == list(SEEDS) and manifest["hardware"] == "cpu-1"
    assert manifest["limits"] == {"mass": 0.08, "radial": 0.14, "sign": 0.16}
    replay = read(
        RECORD / ("audit.json" if split == "development" else "audit-validation.json")
    )
    assert replay["generation_sha256"] == manifest["reference"]["generation_sha256"]
    assert replay["probes"] == 1024
    rows = [json.loads(s) for s in (folder / "records.jsonl").read_text().splitlines()]

    def index(records, methods):
        expected = {
            (c, s, m) for c in manifest["cases"] for s in SEEDS for m in methods
        }
        found = {(r["case"], r["seed"], r["method"]): r for r in records}
        assert found.keys() == expected and len(found) == len(records)
        return found

    runs = index(rows, manifest["methods"])
    diagnostics = index(replay["records"], WORKERS)
    keys = [(case, seed) for case in manifest["cases"] for seed in SEEDS]
    pairs = [k for k in keys if not k[0].startswith("single_")]
    singles = [k for k in keys if k[0].startswith("single_")]
    assert len(pairs) == 30 and len(singles) == 6

    def passed(r):
        return r["status"] == "ok" and r["accurate"] and r["seconds"] <= 15

    counts = {}
    for method in manifest["methods"]:
        counts[method] = sum(passed(runs[*k, method]) for k in pairs)
    for k in singles:
        parent = runs[*k, WORKERS[0]]
        for m in WORKERS[1:]:
            run = runs[*k, m]
            assert passed(run) and run["draws_sha256"] == parent["draws_sha256"]
            assert run["oracle"]["n_grad"] - parent["oracle"]["n_grad"] == 96
            assert run["oracle"]["n_density"] == parent["oracle"]["n_density"]
    for k in pairs:
        for m in WORKERS:
            r, p = runs[*k, m], diagnostics[*k, m]
            assert r["status"] == "ok" and "error" not in p
            assert passed(r) == (p["accepted"] and p["components"] == 2)
        assert not passed(runs[*k, WORKERS[0]]) or passed(runs[*k, WORKERS[2]])
    return {
        "separated": counts,
        "accepted_single": [
            sum(
                diagnostics[*k, m]["components"] == 1 and diagnostics[*k, m]["accepted"]
                for k in pairs
            )
            for m in WORKERS
        ],
        "controls": len(singles),
    }


if __name__ == "__main__":
    review = read(RECORD / "review-validation.json")
    assert review["validation_checked"] and review["blockers"] == []
    print(json.dumps({s: block(s) for s in ("development", "validation")}, indent=2))
