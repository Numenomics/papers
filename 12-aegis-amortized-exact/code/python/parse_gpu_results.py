#!/usr/bin/env python3
"""Extract structured JSON and tidy CSV datasets from Colab GPU Experiment 1 & 2 logs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def extract_json_block(log_path: Path, start_marker: str, end_marker: str) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8")
    i0 = text.find(start_marker)
    i1 = text.find(end_marker)
    if i0 == -1 or i1 == -1 or i1 <= i0:
        raise ValueError(f"Markers {start_marker} .. {end_marker} not found in {log_path}")
    raw = text[i0 + len(start_marker) : i1].strip()
    return _sanitize_json(json.loads(raw))


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str] | None = None) -> None:
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse_all(results_dir: Path) -> None:
    exp1_log = results_dir / "exp1_colab.log"
    exp2_log = results_dir / "exp2_colab.log"

    if exp1_log.exists():
        exp1 = extract_json_block(exp1_log, "===AEGIS_EXP1_JSON_START===", "===AEGIS_EXP1_JSON_END===")
        (results_dir / "exp1_gauntlet.json").write_text(json.dumps(exp1, indent=2), encoding="utf-8")

        write_csv(results_dir / "task1_id_inference.csv", exp1["tasks_1_2"]["task1_records"])

        t2_rows = []
        for r in exp1["tasks_1_2"]["task2a_rows"]:
            t2_rows.append(r)
        for r in exp1["tasks_1_2"]["task2b_rows"]:
            r_pad = dict(r)
            r_pad.setdefault("bf_unretrained_w1", "")
            r_pad.setdefault("aegis_polished_w1", r["aegis_psis_w1"])
            t2_rows.append(r_pad)
        write_csv(
            results_dir / "task2_prior_sensitivity.csv",
            t2_rows,
            fieldnames=[
                "setting", "prior", "is_oos", "n_datasets", "n_accepted", "n_refused", "naive_n_refused",
                "bf_retrain_w1", "bf_unretrained_w1",
                "naive_fixed_w1", "naive_khat", "naive_ess_pct",
                "aegis_psis_w1", "aegis_accepted_w1", "aegis_polished_w1", "aegis_khat", "aegis_ess_pct",
                "aegis_raw_ess_pct", "aegis_reweight_ms", "aegis_e2e_ms",
                "gt_elpd_loo", "aegis_elpd_loo",
            ],
        )
        if "task2b_decisions" in exp1["tasks_1_2"]:
            write_csv(results_dir / "task2b_decisions.csv", exp1["tasks_1_2"]["task2b_decisions"])

        write_csv(results_dir / "task3_local_sbc.csv", exp1["task_3"]["records"])

        sbc = exp1["task_3"]["sbc"]
        sbc_rows = []
        for dim_i, curve in enumerate(sbc["ecdf_curves"]):
            for u, diff in zip(sbc["ecdf_grid"], curve):
                sbc_rows.append({"dim": f"theta_{dim_i+1}", "u": u, "ecdf_diff": diff, "band_95": sbc["band_95"]})
        write_csv(results_dir / "task3_sbc_ecdf.csv", sbc_rows)

        roc3_rows = []
        for det_name, det_d in exp1["task_3"]["detectors"].items():
            for fpr_v, tpr_v in zip(det_d["fpr"], det_d["tpr"]):
                roc3_rows.append({"detector": det_name, "fpr": fpr_v, "tpr": tpr_v, "roc_auc": det_d["roc_auc"]})
        write_csv(results_dir / "task3_roc_curves.csv", roc3_rows)

        t4_rows = []
        t4_eta_rows = []
        for reg in exp1["task_4"]["regimes"]:
            for mkey, mlabel in [
                ("std_cfm", "Custom OT-CFM"),
                ("arcsinh_l2_cfm", "Arcsinh-L2 Summary CFM"),
                ("oracle_eta1", "Exact HMC (eta=1)"),
                ("aegis_l3", "Aegis-ABI Layer 3"),
                ("oracle_gb", "Exact HMC Gen-Bayes"),
            ]:
                md = reg[mkey]
                t4_rows.append({
                    "regime": reg["regime"],
                    "method_key": mkey,
                    "method": mlabel,
                    "n_datasets": reg["n_datasets"],
                    "marg_cov95": md["marg_cov95"],
                    "marg_cov95_se": md.get("marg_cov95_se", ""),
                    "joint_cov95": md["joint_cov95"],
                    "joint_cov95_se": md.get("joint_cov95_se", ""),
                    "emp_joint_cov95": md.get("emp_joint_cov95", ""),
                    "ellipsoid_post_content": md.get("ellipsoid_post_content", ""),
                    "ellipsoid_post_content_insample": md.get("ellipsoid_post_content_insample", ""),
                    "rmse": md["rmse"],
                    "ci_width": md["ci_width"],
                    "w1_aegis_vs_oracle_gb": reg.get("w1_aegis_vs_oracle_gb", ""),
                    "bf_mmd_flagged_pct": reg["bf_mmd_flagged_pct"],
                    "aegis_tempered_pct": reg["aegis_tempered_pct"],
                    "eta_mean": reg["eta_mean"],
                    "eta_median": reg["eta_median"],
                    "eta_q10": reg["eta_q10"],
                    "eta_q90": reg["eta_q90"],
                    "mean_tau_hac": reg["mean_tau_hac"],
                })
            for val in reg["eta_values"]:
                t4_eta_rows.append({"regime": reg["regime"], "eta_star": val})
        write_csv(results_dir / "task4_misspecification.csv", t4_rows)
        write_csv(results_dir / "task4_eta_samples.csv", t4_eta_rows)

        t5_ood_rows = []
        t5_roc_rows = []
        for cond_key, cond_label in [("cond_b_m6", "Unmodeled M6"), ("cond_c_shift", "Scale/Loc Shift")]:
            for det_key, dd in exp1["task_5"][cond_key].items():
                t5_ood_rows.append({
                    "condition": cond_key,
                    "condition_label": cond_label,
                    "detector": det_key,
                    "roc_auc": dd["roc_auc"],
                    "tpr_at_5fpr": dd["tpr_at_5fpr"],
                    "achieved_id_fpr": dd.get("achieved_id_fpr", ""),
                    "flag_rate": dd["flag_rate"],
                    "raw_halluc_95": dd["raw_halluc_95"],
                    "unflagged_halluc_95": dd["unflagged_halluc_95"],
                    "raw_conf_wrong_95": dd.get("raw_conf_wrong_95", ""),
                    "unflagged_conf_wrong_95": dd.get("unflagged_conf_wrong_95", ""),
                })
                for fv, tv in zip(dd["fpr"], dd["tpr"]):
                    t5_roc_rows.append({
                        "condition": cond_key, "condition_label": cond_label,
                        "detector": det_key, "fpr": fv, "tpr": tv, "roc_auc": dd["roc_auc"],
                    })
        write_csv(results_dir / "task5_model_comparison_ood.csv", t5_ood_rows)
        write_csv(results_dir / "task5_roc_curves.csv", t5_roc_rows)

        hd = exp1["task_5"]["holonomy_distributions"]
        hol_rows = []
        for split_k, split_l in [("id", "In-Distribution (M1-M5)"), ("m6", "Unmodeled (M6)"), ("shift", "Scale/Loc Shift")]:
            for v in hd[split_k]:
                hol_rows.append({"split": split_l, "holonomy": v, "thresh_95": hd["thresh_95"]})
        write_csv(results_dir / "task5_holonomy_dist.csv", hol_rows)
        print("[parse] Exported Experiment 1 JSON and CSV tables.", flush=True)

    if exp2_log.exists():
        exp2 = extract_json_block(exp2_log, "===AEGIS_EXP2_JSON_START===", "===AEGIS_EXP2_JSON_END===")
        (results_dir / "exp2_pcpfn.json").write_text(json.dumps(exp2, indent=2), encoding="utf-8")
        write_csv(results_dir / "exp2_pcpfn_edits.csv", exp2["edits"])
        write_csv(results_dir / "exp2_pcpfn_ood.csv", exp2["ood_stress"])
        print("[parse] Exported Experiment 2 JSON and CSV tables.", flush=True)


if __name__ == "__main__":
    res_dir = Path(__file__).resolve().parent.parent.parent / "results"
    parse_all(res_dir)
