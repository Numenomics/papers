"""Reproduce the Frontier table and paired gains in the working note."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / "planning/research/cascade-next/007/control/frontier.json"
METHODS = ("guarded", "uncoupled", "ensemble")
CASES = {
    "exact_bimodal_2d": "Bimodal, 2D",
    "exact_multimodal_4d": "Multimodal, 4D",
    "exact_student_t_4d": "Student, 4D",
    "exact_funnel_10d": "Funnel, 10D",
    "ill_cond_gaussian_100d": "Ill-conditioned Gaussian, 100D",
    "student_t_mix_10d": "Student mixture, 10D",
}


def table():
    record = json.loads(RECORD.read_text())
    assert record["suite"] == "frontier" and record["split"] == "public"
    assert record["hardware"] == "cpu-1" and record["kind"] == "local-development"
    expected = {(case, rep) for case in CASES for rep in range(3)}
    passes = {}
    for method in METHODS:
        rows = record["arms"][method]["runs"]
        assert len(rows) == len(expected)
        assert {(r["case"], r["rep"]) for r in rows} == expected
        passes[method] = {
            (r["case"], r["rep"])
            for r in rows
            if r["status"] == "ok" and r["standard"]["b_high"]
        }
    for method in METHODS[:-1]:
        assert passes[method] <= passes["ensemble"]
        assert len(passes["ensemble"] - passes[method]) == 6
    result = [
        [label, *[sum(c == key for c, _ in passes[m]) for m in METHODS]]
        for key, label in CASES.items()
    ]
    return [*result, ["Total", *[len(passes[m]) for m in METHODS]]]


if __name__ == "__main__":
    print(json.dumps(table(), indent=2))
