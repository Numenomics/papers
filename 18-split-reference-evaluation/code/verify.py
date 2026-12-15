"""Recheck the reported outcomes from the archived runs with the standard library."""
import argparse
import csv
import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
EXTERNAL = PAPER.parent / "03-bayes-afl" / "results"
COLAB = PAPER.parents[1] / "apin" / "data" / "colab_runs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def external_panel():
    with (EXTERNAL / "sota_posteriordb.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    expected = {
        "bayes_afl_shrunk": (50, 20, 6),
        "oracle_solvable_redteam": (20, 15, 14),
        "hierarchical_latent_class": (15, 7, 6),
        "stress_redteam": (30, 21, 21),
        "posteriordb": (6, 2, 0),
    }
    assert {r["suite"] for r in rows} == set(expected)
    totals = []
    for suite, counts in expected.items():
        subset = [r for r in rows if r["suite"] == suite]
        silent = sum(int(r["silent_fail"]) for r in subset)
        clean = silent + sum(int(r["strict_pass"]) for r in subset)
        assert (len(subset), clean, silent) == counts, suite
        totals.append((suite, silent, len(subset), clean))
        if suite == "posteriordb":
            assert [sum(int(r[k]) for r in subset)
                    for k in ("flagged_fail", "strict_pass", "flagged_pass")] == [3, 2, 1]
    first = {r["solver"]: r for r in rows if r["target"] == "ce_0"}
    nr = first["numpyro_nuts_diag"]
    assert (nr["rhat"], nr["min_ess"], nr["divergences"]) == ("1.0023", "1353.92", "0")
    assert json.loads(nr["minority_occ"]) == [0] * 4
    bj = first["blackjax_nuts_diag"]
    assert (bj["rhat"], bj["tvd"]) == ("1.5275", "0.0367")
    assert sorted(json.loads(bj["minority_occ"])) == [0, 0, 0, 400]
    return totals


def self_evaluation():
    report = read(EXTERNAL / "bayes_afl_self_redteam.json")
    jet, compiler, inla, coupled = (
        "paper1_jet_sheaf", "paper7_compiler_hmc", "paper8_polished_inla", "paper10_ce_hmc"
    )
    expected = {jet: (30, 20, 9, 8, 1, 1), compiler: (30, 0, 9, 7, 2, 1),
                inla: (30, 0, 19, 12, 7, 4), coupled: (14, 0, 14, 2, 12, 12)}
    fixed = {r["target_id"]: r["results"] for r in report["suite_a"] + report["suite_b"]}
    totals = []
    for method, counts in expected.items():
        common = [r[method] for r in fixed.values()]
        runs = common + [r["result"] for r in report["suite_c"].get(method, [])]
        for r in runs:
            m = r["metrics"]
            assert r["silent_failure"] == (r["diag_clean"] and
                                            (m["e_true"] > .25 or m["mode_tvd"] > .15))
        observed = (len(runs), sum(r["status"] != "ok" for r in runs),
                    sum(r["diag_clean"] for r in runs), sum(r["strict_pass"] for r in runs),
                    sum(r["silent_failure"] for r in runs), sum(r["silent_failure"] for r in common))
        assert observed == counts, (method, observed)
        if method == jet:
            assert sum("KeyError: scatter" in r["status"] for r in runs) == 18
            assert sum("TypeError" in r["status"] for r in runs) == 2
        totals.append((method, observed[4], observed[0], observed[2]))
    target = read(EXTERNAL / "panel_programs.json")["panel"][0]
    assert target["ce_id"] == "ce_0" and round(100 * min(target["blinded"]["base"]["weights"]), 1) == 28.6
    j = fixed["ce_0"][jet]["diagnostics"]
    assert (round(j["pareto_k"], 3), round(j["kish_ess"]), j["n_charts"]) == (.271, 934, 1)
    assert all(not r["results"][compiler]["diagnostics"]["nc_active"] for r in report["suite_b"])
    c = fixed["ce_7"][compiler]
    assert round(c["diagnostics"]["max_rhat"], 4) == 1.0203
    assert round(c["diagnostics"]["min_bulk_ess"]) == 129 and round(c["metrics"]["mode_tvd"], 3) == .216
    h = fixed["ce_0"][coupled]
    assert [h["diagnostics"][k] for k in ("met_rate", "n_replicates", "median_tau")] == [.9375, 32, 4]
    assert [round(h["metrics"][k], 2) for k in ("mean_err", "mode_tvd")] == [43.52, 20.86]
    h = fixed["suiteB_pcgf_bimodal_d4"][coupled]
    assert h["diagnostics"]["met_rate"] == 1 and round(h["metrics"]["e_true"], 2) == 14.93

    return totals


def colab():
    def load(name):
        return read(COLAB / f"sota_bakeoff_{name}.json")

    expected = {
        "val_logistic_tail_bimodal_8d": [220.42, 162.84, 46.89],
        "val_rotated_multidriver_funnel_16d": [1.39, 54.27, 47.84],
        "val_twisted_banana_12d": [119.17, 116.80, 106.24],
        "holdout_crossed_hierarchy_20d": [16.27, 46.99, 113.72],
        "holdout_laplace_multimodal_10d": [203.10, 10.98, 22.24],
        "holdout_skew_anisotropic_64d": [302.95, 227.05, 172.44],
    }
    cases = {}
    for split in ("cpu1_val", "cpu1_holdout"):
        data = load(split)
        assert not data["quarantined_shards"]
        assert data["n_draws"] == 1000 and data["budget"] == {
            "max_evaluations": 200000, "max_seconds": 60., "n_chains": 4, "threads": 1}
        methods = [data["methods"][0], "blackjax_nuts", "cmdstan_diag_e"]
        assert methods[0].startswith("numenomics:")
        for case, results in data["per_case"].items():
            assert all(results[m]["n"] == 2 for m in methods)
            cases[case] = [round(results[m]["bias_ess"]["bias_ess"], 2) for m in methods]
    assert cases == expected
    print("CPU-1 Bias-ESS", cases)
    holdout = load("cpun_holdout")
    calibration = holdout["shards"][0]["calibration"]
    assert round(100 * calibration["drift"], 2) == 5.46 and calibration["limit"] == .05
    assert holdout["quarantined_shards"] == [0] and not holdout["per_case"]
    friends = load("friends_applied")
    worker = friends["methods"][0]
    runs = [r[worker] for r in friends["per_case"].values()]
    assert len(runs) == 7 and sum(r["n"] for r in runs) == 14
    assert sum(r["status"].get("abstain", 0) for r in runs) == 4
    assert all(set(r["rungs"]) <= {"none", "Exploratory", "Intermediate"} for r in runs)
    bnn = friends["per_case"]["friends_breast_cancer_bnn"][worker]
    assert round(100 * bnn["predictive_summary"]["accuracy"], 1) == 96.1
    assert round(bnn["bias_ess"]["bias_ess"], 2) == .70
    digits = friends["per_case"]["friends_digits_bnn"]
    assert [round(digits[m]["median_wall_s"], 1)
            for m in (worker, "numpyro", "blackjax_nuts")] == [58.1, 940.3, 1191.1]
    print("Friends and CPU-8 quarantine verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", action="store_true",
                        help="emit campaign counts as CSV and skip the Colab checks")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("group", "silent", "attempts", "clean"))
    writer.writerows(external_panel() + self_evaluation())
    if not args.counts:
        colab()
